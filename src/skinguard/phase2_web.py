"""Shared Phase 2 settings and runtime dispatch for the existing workbench."""
import os
from pathlib import Path

from .data import digest,load_json
from .phase2 import LEGACY,action_candidates,initial_run,observed_score,reserve_action,stack_path
from .runtime import SECOND,STABILITY,reserve,tie
from .store import Problem
from .vision import real_cases,real_tool
from .versions import generation,require_generation

PROJECT = Path(__file__).resolve().parents[2]
PHASE2_LEDGER = "phase2-pad"


def settings(root):
    authorized = PROJECT/"phase2/authorized_lock.json"
    default = authorized if authorized.is_file() else PROJECT/"phase2/experiment_lock.json"
    path = Path(os.environ.get("SKINGUARD_PHASE2_LOCK",default))
    lock = load_json(path) if path.is_file() else {}
    permissions = lock.get("h2",{})
    ddi = lock.get("ddi",{})
    gate_path = PROJECT/"gates/phase2/G11/gate_report.json"
    provider = load_json(gate_path) if gate_path.exists() else {}
    details = {
        "scope":"research_only_exploratory","lock_sha256":digest(path.read_bytes()) if lock else None,
        "pad":(root/"models/predictions.json").is_file(),"ddi_authorized":bool(ddi.get("enabled")),
        "ddi_ready":bool(ddi.get("enabled")) and (
            root/"ddi/predictions.json").is_file(),
        "pad_cloud_authorized":bool(permissions.get("authorized_numeric_pad")),
        "provider_status":provider.get("status","pending"),
        "tools":["predict_second_model","stability_probe"],
        "request_cap":permissions.get("approved_request_cap",0),
    }
    return lock,details


def live_policy(root):
    lock, config = settings(root)
    if not config["pad_cloud_authorized"] or not config["request_cap"]:
        raise Problem("LIVE_LLM_DISABLED","该实验锁未启用校内 API 病例数值摘要")
    from .phase2_provider import CANONICAL_LEDGER_ROOT, LivePolicy
    return LivePolicy(CANONICAL_LEDGER_ROOT,PHASE2_LEDGER+"-ui",profile_index=lock["h2"]["profile_index"],
                      request_cap=lock["h2"]["ui_limit"],global_request_cap=config["request_cap"],
                      global_token_cap=lock["h2"]["global_token_cap"],authorized=True)


def build_run(root,body):
    lock, status = settings(root)
    if body.dataset == "ddi":
        if not status["ddi_authorized"]:
            raise Problem("DDI_NOT_AUTHORIZED","DDI 本地研究授权待确认")
        if body.policy == "LLM":
            raise Problem("DDI_CLOUD_DISABLED","DDI 仅支持本地策略")
        from .phase2_ddi import real_cases as external
        cases = external(root,authorized=True)
    elif body.dataset == "pad":
        if body.policy == "LLM":
            live_policy(root)
        cases = real_cases(root,body.split)
    else:
        raise Problem("DATASET_INVALID","数据集未注册",400)
    if body.policy=="C4" and not stack_path(root).is_file():
        raise Problem("STACK_UNAVAILABLE","第二阶段 stacking 须先完成开发拟合")
    case_run = initial_run(root,cases,body.policy,body.ratio,body.multiplier)
    case_run.update(dataset=body.dataset, split=body.split, generation=generation(root),
                    phase2_lock=status["lock_sha256"])
    return case_run


def require_versions(root,run):
    require_generation(root,run)
    if run.get("phase") == 2 and run.get("phase2_lock") != settings(root)[1]["lock_sha256"]:
        raise Problem("PHASE2_LOCK_MISMATCH","第二阶段配置已变更，请创建新批次")


def capabilities(root,run):
    if run.get("dataset") == "ddi" or run["policy"] in {"Random","Boundary","High-risk","Fixed-first"}:
        return (SECOND,)
    if run["policy"] == "C7":
        return (STABILITY,)
    from .vision import runtime_capabilities
    return tuple(a for a in runtime_capabilities(root) if a in {SECOND,STABILITY})


def local_reserve(root,run,tools):
    if run["policy"] in LEGACY:
        from .risk import gain_function
        previous = run["policy"]
        run["policy"] = LEGACY[previous]
        try:
            return reserve(run,gain_function(root) if run["policy"]=="B5" else None,tools)
        finally:
            run["policy"] = previous
    return reserve_action(run,tools)


def execute(root,run,case,action):
    if run.get("dataset") == "ddi":
        from .phase2_ddi import real_tool as local_ddi_tool
        return local_ddi_tool(root,case,action)
    return real_tool(root,case,action)


def refresh_risk(root,run,case):
    stack = None
    if run["policy"] == "C4":
        from .vision import load_artifact
        stack = load_artifact(stack_path(root))
    case["risk"] = observed_score(root,case,run["policy"],stack)
    case["risk_model"] = "phase2:" + run["policy"]


def candidate_summary(run, tools):
    items = action_candidates(run,tools,shortlist=True)
    ranked = sorted((case for case in run["cases"] if case["base"]==0),
                    key=lambda case:(-case["risk"],tie(case["id"])))
    rank = {case["id"]:i+1 for i,case in enumerate(ranked)}
    boundary = ranked[run["k"]-1]["risk"] if run["k"] and run["k"]<=len(ranked) else None
    return {"boundary":boundary,"negative":len(ranked),"phase":run.get("phase"),
            "remaining":run["budget"]-run["spent"],"candidates":[
                {"case_id":c["id"],"risk":c["risk"],"rank":rank[c["id"]],"actions":actions} for c,actions in items]}
