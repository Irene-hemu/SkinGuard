"""Durable task worker. Work is reserved before leaving the SQLite transaction."""
import argparse
import json
import logging
import subprocess
import sys
import os
import time
from pathlib import Path
from threading import Event, Thread

from filelock import FileLock, Timeout

from .manual import reserve_override
from .runtime import CROP, SECOND, STABILITY, reserve
from .store import Problem, Store, uid

LOG = logging.getLogger(__name__)
LEASE_SECONDS = 60


def online(store):
    with store.connect() as db:
        try:
            worker = store.get(db, "meta", "worker")
        except Problem:
            return False
        return time.time() - worker["heartbeat"] < LEASE_SECONDS


def demo_tool(case, action):
    # A short observable action boundary lets DEMO exercise pause and recovery.
    time.sleep(.20)
    offset = {SECOND: 0.13, STABILITY: 0.07, CROP: 0.03}[action]
    if case["id"] == "demo-04" and action == SECOND:
        return {"status": "failed", "error_code": "DEMO_SIMULATED_FAILURE"}
    return {"status": "ok", "score": round(min(1, case["p"] + offset), 4),
            "score_type": "synthetic"}


def perform_job(store, job, progress):
    task = job["task"]
    if task in {"audit", "split"}:
        from .data import data_root, prepare
        return prepare(store.root, data_root(), split=(task == "split"), progress=progress)
    if task == "build_corpus":
        from .retrieval import build
        return build(store.root)
    if task == "phase3_index":
        return rebuild_medical_index(store, job["id"])
    if task == "evaluate":
        from .phase2_web import require_versions
        with store.connect() as db:
            require_versions(store.root,store.get(db,"run",job["options"]["run_id"]))
        result = subprocess.run([sys.executable,"-m","skinguard.eval_job",str(store.root),
                                 job["options"]["run_id"]], capture_output=True,text=True,timeout=90)
        if result.returncode:
            raise Problem("EVALUATOR_FAILED","封存评估进程未完成")
        return json.loads(result.stdout)
    from .vision import prepare_vision
    return prepare_vision(task, store.root, progress)


def tick(root, owner=None):
    store = Store(root)
    lock = FileLock(str(store.root / "worker.lock"))
    try:
        with lock.acquire(timeout=0):
            return tick_locked(store, owner or uid())
    except Timeout:
        return False


def tick_locked(store, owner):
    selected = None
    pending_live = None
    phase4_heads = None
    job = None
    with store.connect(write=True) as db:
        store.put(db, "meta", {"id": "worker", "owner": owner, "pid": os.getpid(),
                               "heartbeat": time.time(), "active": True})
        for run in store.list(db, "run"):
            if run["status"] not in {"queued", "running", "stepping", "pausing"}:
                continue
            if run["execution"]:
                abandoned = run.pop("execution")
                case = next(c for c in run["cases"] if c["id"] == abandoned["case_id"])
                case["observations"][abandoned["action"]] = {
                    "status": "failed", "error_code": "INTERRUPTED_EXECUTION", **abandoned,
                }
                run["execution"] = None
                if run.get("phase") == 4:
                    from .phase4_medical import apply_result
                    apply_result(run, case, abandoned, {"status": "failed", "error_code": "INTERRUPTED_EXECUTION"})
                store.event(db, run["id"], "interrupted", execution_id=abandoned["id"])
                if run["status"] in {"stepping", "pausing"}:
                    run["status"] = "paused"
                    run["revision"] += 1
                    store.put(db, "run", run)
                    continue
            run["status"] = "running" if run["status"] == "queued" else run["status"]
            gain = None
            capabilities = None
            phase4_heads = None
            if run["mode"] == "real":
                from .phase2_web import require_versions
                try:
                    require_versions(store.root,run)
                    if run.get("phase") == 4:
                        from .phase4_medical import protocol_version
                        from .phase4_strong import STRONG_POLICY, load_locked_head
                        if run["policy"] == STRONG_POLICY:
                            phase4_heads, expected_protocol = load_locked_head(store.root)
                        else:
                            expected_protocol = protocol_version()
                        if run["phase4_protocol"] != expected_protocol:
                            raise Problem("PHASE4_LOCK_MISMATCH", "第四阶段协议已变化")
                except Problem as exc:
                    run.update(status="blocked_config",error_code=exc.code,revision=run["revision"]+1)
                    store.put(db,"run",run)
                    store.event(db,run["id"],"blocked_config",error_code=exc.code)
                    continue
                from .vision import runtime_capabilities, gain_function
                capabilities = runtime_capabilities(store.root)
                gain = gain_function(store.root) if run["policy"] == "B5" else None
            execution = None
            if run["status"] != "pausing":
                execution = reserve_override(run)
                if execution is None and run.get("phase") == 2:
                    from . import phase2_web
                    tools = phase2_web.capabilities(store.root,run)
                    if run["policy"]=="LLM":
                        from .phase2 import action_candidates
                        allowed = action_candidates(run,tools,shortlist=True)
                        if allowed:
                            run["revision"] += 1
                            store.put(db,"run",run)
                            pending_live = (run,tools,allowed[0])
                            store.event(db,run["id"],"policy_pending",case_id=allowed[0][0]["id"])
                            break
                    else:
                        execution = phase2_web.local_reserve(store.root,run,tools)
                elif execution is None and run.get("phase") == 4:
                    from .phase3_monet import available
                    from .phase4_medical import reserve as phase4_reserve
                    execution = phase4_reserve(run, monet=available(store.root))
                elif execution is None and run.get("phase") == 3:
                    from .phase3_policy import global_candidates, select_candidate
                    from .runtime import COST
                    options = global_candidates(run)
                    choice = select_candidate(options, run["policy"], run["random_seed"], revision=run["revision"])
                    if choice:
                        action = choice["tool_id"]
                        execution = {"id": uid(), "case_id": choice["case_id"], "action": action,
                                     "cost": COST[action]}
                        run["execution"] = execution
                        run["spent"] += execution["cost"]
                        run["attempts"] += 1
                elif execution is None:
                    execution = reserve(run,gain,capabilities)
            run["revision"] += 1
            if execution is None:
                run["status"] = "paused" if run["status"] == "pausing" else "completed"
                store.event(db, run["id"], run["status"], spent=run["spent"])
            else:
                store.event(db, run["id"], "reserved", **execution)
                selected = (run, execution)
            store.put(db, "run", run)
            if selected:
                break
        if not selected and not pending_live:
            for candidate in store.list(db, "job"):
                if candidate["status"] in {"running", "queued"}:
                    job = candidate
                    job.update(status="running", started=time.time())
                    store.put(db, "job", job)
                    break

    stop_heartbeat = Event()

    def maintain_lease():
        while not stop_heartbeat.wait(LEASE_SECONDS / 4):
            with store.connect(write=True) as db:
                state = store.get(db,"meta","worker")
                if state.get("owner") != owner or not state.get("active"):
                    return
                state["heartbeat"] = time.time()
                store.put(db,"meta",state)

    heartbeat = Thread(target=maintain_lease,daemon=True)
    heartbeat.start()
    try:
        if pending_live:
            run,tools,(case,allowed) = pending_live
            selected = complete_live_selection(store,run,tools,case,allowed)
            if selected is None:
                return True
        if selected:
            run, execution = selected
            case = next(c for c in run["cases"] if c["id"] == execution["case_id"])
            try:
                if run["mode"] == "demo":
                    result = demo_tool(case, execution["action"])
                else:
                    if run.get("phase") == 4:
                        from .phase4_medical import execute, overlay_runtime
                        result = execute(overlay_runtime(store.root.resolve()), run, case, execution)
                    elif run.get("phase")==2:
                        from .phase2_web import execute
                        result = execute(store.root,run,case,execution["action"])
                    else:
                        from .vision import real_tool
                        result = real_tool(store.root, case, execution["action"])
                    if execution["action"] == SECOND and result["status"] == "ok":
                        result["delta"] = result["logit"] - case["logit"]
            except Exception as exc:
                LOG.exception("Verification failed for %s", execution["id"])
                result = {"status": "failed", "error_code": getattr(exc, "code", "TOOL_FAILED")}
            with store.connect(write=True) as db:
                latest = store.get(db, "run", run["id"])
                if latest["execution"] == execution:
                    case = next(c for c in latest["cases"] if c["id"] == execution["case_id"])
                    case["observations"][execution["action"]] = {**execution, **result}
                    if len(case["observations"]) >= 2:
                        case["visual_stopped"] = True
                    if run["mode"] == "demo":
                        scores = [obs["score"] for a, obs in case["observations"].items()
                                  if obs["status"] == "ok" and a not in case["excluded"] and "score" in obs]
                        case["risk"] = (case["p"] + sum(scores)) / (1 + len(scores))
                    elif latest.get("phase") == 4:
                        from .phase4_medical import apply_result
                        apply_result(latest, case, execution, result, strong_heads=phase4_heads)
                    elif latest.get("phase") in {2, 3}:
                        from .phase2_web import refresh_risk
                        refresh_risk(store.root,latest,case)
                    else:
                        from .vision import update_risk
                        update_risk(store.root, case)
                    latest["execution"] = None
                    latest["revision"] += 1
                    if latest["status"] in {"pausing", "stepping"}:
                        latest["status"] = "paused"
                    store.put(db, "run", latest)
                    store.event(db, run["id"], "result", **execution, status=result["status"])
            return True
        if job:
            def progress(done, total):
                with store.connect(write=True) as db:
                    job.update(done=done, total=total)
                    store.put(db, "job", job)
                    store.put(db, "meta", {"id": "worker", "owner": owner, "pid": os.getpid(),
                                           "heartbeat": time.time(), "active": True})
            if job["task"] == "phase3_inspect":
                finish_medical_job(store, job)
                return True
            try:
                result = perform_job(store, job, progress)
                job.update(status="completed", result=result)
            except Exception as exc:
                LOG.exception("Job %s failed", job["id"])
                job.update(status="failed", error_code=getattr(exc, "code", "JOB_FAILED"),
                           message=getattr(exc, "detail", "任务失败，详见本机 worker 日志"))
            with store.connect(write=True) as db:
                latest = store.get(db, "job", job["id"])
                if latest["status"] != "canceled":
                    store.put(db, "job", job)
                    store.event(db, job["id"], job["status"], task=job["task"])
            return True
        return False
    finally:
        stop_heartbeat.set()
        heartbeat.join()
        with store.connect(write=True) as db:
            state = store.get(db,"meta","worker")
            if state.get("owner") == owner:
                store.put(db, "meta", {"id": "worker", "owner": owner, "pid": os.getpid(),
                                       "heartbeat": time.time(), "active": False})



def rebuild_medical_index(store, job_id):
    from .data import load_json
    from .phase3_medrag import DEFAULT_ROOT, PROJECT, MedRAG

    manifest = load_json(PROJECT / "phase3/medrag/manifest.json")
    command = [
        sys.executable, str(PROJECT / "scripts/phase3_medrag.py"),
        "--root", str(DEFAULT_ROOT), "build",
        "--expected-archive-sha256", manifest["archive_sha256"],
        "--expected-toc-sha256", manifest["toc_sha256"],
    ]
    with FileLock(str(DEFAULT_ROOT / "build.lock")), subprocess.Popen(
        command, cwd=PROJECT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ) as process:
        while process.poll() is None:
            with store.connect() as db:
                canceled = store.get(db, "job", job_id)["status"] == "canceled"
            if canceled:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                return {"canceled": True}
            time.sleep(.25)
        if process.returncode:
            raise Problem("MEDRAG_BUILD_FAILED", "医学索引构建失败，请检查本地语料快照及磁盘")
    return MedRAG().manifest()


def finish_medical_job(store, job):
    from .phase2_web import require_versions
    from .phase3_medical import assign_observations, inspect_case

    options = job["options"]
    with store.connect() as db:
        run = store.get(db, "run", options["run_id"])
    case = next(row for row in run["cases"] if row["id"] == options["case_id"])
    outcome = None
    if run["status"] == "inspecting":
        try:
            require_versions(store.root, run)
            outcome = inspect_case(store.root, case, options["concept_id"], synthetic=run["mode"] == "demo")
        except Exception as exc:
            LOG.exception("Local Phase 3 inspection failed")
            job.update(error_code=getattr(exc, "code", "PHASE3_INSPECTION_FAILED"))
    with store.connect(write=True) as db:
        latest = store.get(db, "run", run["id"])
        if latest["status"] == "inspecting" and latest["phase3_job"] == job["id"]:
            if outcome:
                case = next(row for row in latest["cases"] if row["id"] == options["case_id"])
                assign_observations(latest, case, outcome, job["id"])
                job.update(status="completed", result={"tool_status": {
                    item["tool_id"]: item["status"] for item in outcome["observations"]},
                    "remote_requests": 0, "logical_visual_cost": 2})
            else:
                job["status"] = "failed"
            latest.update(status="paused", revision=latest["revision"] + 1)
            store.put(db, "run", latest)
        else:
            job["status"] = "canceled"
        store.put(db, "job", job)
        store.event(db, run["id"], "medical_inspection", status=job["status"])


def complete_live_selection(store,run,tools,case,allowed):
    from .phase2 import reserve_action
    from .phase2_web import live_policy
    try:
        action,receipt = live_policy(store.root).choose(case,run,allowed)
    except Problem as exc:
        action = None
        receipt = {"status":"blocked","code":exc.code,"request_sent":False}
    except Exception as exc:
        action = None
        receipt = {"status":"fallback","code":type(exc).__name__,"request_sent":False}
    with store.connect(write=True) as db:
        latest = store.get(db,"run",run["id"])
        latest["llm_receipts"].append(receipt)
        eligible = latest["revision"]==run["revision"] and latest["status"] in {"running","stepping"}
        store.event(db,run["id"],"policy_result",case_id=case["id"],action=action,
                    status=receipt["status"],code=receipt.get("code"),
                    receipt_id=receipt.get("receipt_id"),model=receipt.get("model_actual"),applied=eligible)
        if not eligible:
            store.put(db,"run",latest)
            return None
        if receipt["status"] != "ok":
            action = allowed[0]
        item = next(c for c in latest["cases"] if c["id"] == case["id"])
        item["policy_receipt"] = {"status":receipt["status"],"action":action,
                                  "model":receipt.get("model_actual"),"code":receipt.get("code")}
        latest["revision"] += 1
        if action is None:
            item["phase2_stopped"] = True
            if latest["status"] == "stepping":
                latest["status"] = "paused"
            store.put(db,"run",latest)
            return None
        execution = reserve_action(latest,tools,selected=(case["id"],action))
        store.put(db,"run",latest)
        if execution:
            store.event(db,run["id"],"reserved",**execution)
        return (latest,execution) if execution else None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--root", default=".runtime")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    owner = uid()
    while True:
        did_work = tick(args.root, owner)
        if args.once:
            break
        if not did_work:
            time.sleep(0.5)


if __name__ == "__main__":
    main()
