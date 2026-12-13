"""Matched PAD feedback experiment. Default is local controls, --replay never dispatches."""
import argparse
from collections import Counter
from pathlib import Path
import time

from filelock import FileLock

from phase4_value import profiles, replay, interval
from phase5_probe import ROOT, PRIVATE, OUT, pool
from skinguard.data import load_json, digest, write_json
from skinguard.phase4_development import Acquisition, evaluate
from skinguard.phase4_remote import read_campaign_budget
from skinguard.phase4_value import order, numeric_observation
from skinguard.phase4_window import TOOLS
from skinguard.phase5_feedback import window, rule, PANELS
from skinguard.phase5_gpt import GPTStream, validate
from skinguard.phase3_medrag import MedRAG
from skinguard.store import encode
from skinguard.runtime import SECOND


def run(arm,dev,profile,acquire,lock,binding,planner,live):
    session = Acquisition({c:r["p"] for c,r in dev.items()},dict.fromkeys(TOOLS,1),lock["b"],acquire)
    scores = {c:profile.predict(r,[{}])[0] for c,r in dev.items()}
    windows,cache = [],{}
    started = time.perf_counter()
    path = PRIVATE / binding / f"{arm}.json"
    trace = {"binding":binding,"windows":windows,"status":"incomplete"}
    try:
        while session.spent < lock["b"]:
            view,options,evidence = window(dev,scores,session,lock["k"],lock["b"]-session.spent,
                                           arm.endswith("_retrieval"),cache)
            if not view["count"] or len(windows) >= 7:
                raise ValueError("Invalid window")
            if arm.startswith("GPT"):
                plan = planner.decide(arm,len(windows),view,binding,live)
            else:
                plan = rule(view)
            validate(encode(plan),view)
            chosen = [list(options[a]) for a in plan["actions"]]
            before = set(order(scores)[:lock["k"]])
            for c,t in chosen:
                session.acquire(c,t)
                scores[c] = profile.predict(dev[c],[session.visible(c)[1]])[0]
            windows.append({"view":view,"plan":plan,"evidence":evidence,"chosen":chosen,
                            "replaced":len(set(order(scores)[:lock["k"]])-before)})
            if plan["stop"]:
                break
        trace.update(status="complete",queue=order(scores)[:lock["k"]])
    except RuntimeError as error:
        trace["failure"] = str(error)
    trace.update(spent=session.spent,queries=sum(len(PANELS[p]) for p in cache))
    if path.exists():
        previous = load_json(path)
        if previous["status"] == "complete" and previous != trace:
            raise ValueError("Completed trace drift")
        if previous["windows"] != windows[:len(previous["windows"])]:
            raise ValueError("Prefix drift")
    if not path.exists() or load_json(path) != trace:
        write_json(path,trace)
        path.chmod(0o600)
    print(arm,trace["status"],trace.get("failure",""),session.spent,round(time.perf_counter()-started,2),flush=True)
    return trace


def main(args):
    lock = load_json(OUT / "lock.json")
    bank = ROOT / "phase4/bank_full.json"
    if digest(bank.read_bytes()) != lock["bank"] or load_json(OUT / "probe.json")["keep"]:
        raise ValueError("Invalid tool set")
    raw = load_json(bank)
    train,dev = pool("riskfit"),pool("policy_validation")
    if len(dev) != lock["n"] or train.keys() & dev.keys() or train.keys() | dev.keys() != raw.keys():
        raise ValueError("Changed development pool")
    files = [OUT/"lock.json",OUT/"system.txt",Path(__file__),Path("src/skinguard/phase5_feedback.py"),
             ROOT/"models/predictions.json",ROOT/"data/truth/riskfit.json",MedRAG().path]
    binding = digest(encode([digest(p.read_bytes()) for p in files]).encode())
    labels = {r["id"]:r["y"] for r in load_json(ROOT/"data/truth/riskfit.json") if r["id"] in train}

    def acquire(c,t):
        return numeric_observation(t,raw[c][t])

    training = {c:{t:acquire(c,t) for t in TOOLS} for c in train}
    models = profiles()
    for name in ("R1","R3"):
        models[name].fit(train,training,labels)
    traces = {}
    for name,allocator in (("R1","boundary"),("C2","fixed")):
        result = replay(dev,acquire,{SECOND:1},models[name],allocator,(SECOND,),lock["k"],lock["b"])
        traces[name] = {"queue":result["queue"],"spent":result["spent"],"status":"complete"}
    for arm in lock["arms"][2:]:
        traces[arm] = run(arm,dev,models["R3"],acquire,lock,binding,None,False)
    remote = args.live or args.replay
    report = {"binding":binding,"physical_forwards":0,"arms":{}}
    if remote:
        if load_json(OUT/"controls.json")["binding"] != binding:
            raise ValueError("Preflight drift")
        path = PRIVATE/"opened.json"
        if not path.exists():
            if not args.live or read_campaign_budget(ROOT/"phase2_llm.sqlite")["charged"] != 92:
                raise ValueError("Unregistered campaign state")
            write_json(path,{"opened":time.time(),"binding":binding})
        start = load_json(path)
        if start["binding"] != binding:
            raise ValueError("Changed live binding")
        planner = GPTStream(lock,start["opened"])
        for arm in lock["arms"][:2]:
            trace = run(arm,dev,models["R3"],acquire,lock,binding,planner,args.live)
            traces[arm] = trace
            if trace["status"] != "complete":
                break
        report["receipts"] = [{k:r.get(k) for k in ("code","http_status","model_actual","elapsed_ms",
                               "stream_complete","total_tokens","reserved_tokens","events_seen","cost")}
                              for r in planner.receipts()]
        report["ledger"] = read_campaign_budget(ROOT/"phase2_llm.sqlite")
    rows = [r for r in load_json(ROOT/"data/truth/policy_validation.json") if r["id"] in dev]
    truth = {r["id"]:r["y"] for r in rows}
    if truth.keys() != dev.keys():
        raise ValueError("Incomplete truth")
    for arm,trace in traces.items():
        info = {"status":trace["status"],"spent":trace["spent"]}
        if "windows" in trace:
            windows = trace["windows"]
            tools = Counter(t for w in windows for c,t in w["chosen"])
            info.update(windows=len(windows),tools=dict(tools),queries=trace["queries"],
                        matched=sum(len(w["evidence"]) for w in windows),
                        selected_matches=sum(a in w["evidence"] for w in windows for a in w["plan"]["actions"]),
                        distinct_cases=len({c for w in windows for c,t in w["chosen"]}),
                        trace=digest((PRIVATE/binding/f"{arm}.json").read_bytes()))
        if trace["status"] == "complete":
            info.update(evaluate(truth,trace["queue"],k=lock["k"]))
        else:
            info["failure"] = trace["failure"]
        report["arms"][arm] = info
        print(arm,info.get("captured_fn"),info.get("matched"),info.get("selected_matches"))
    report["paired"] = {}
    for name,refs in (("rule_retrieval",["rule_masked"]),("GPT_retrieval",["GPT_masked","rule_retrieval","R1","C2"])):
        for ref in refs:
            if any("queue" not in traces.get(a,{}) for a in (name,ref)):
                continue
            a,b = traces[name]["queue"],traces[ref]["queue"]
            report["paired"][name+"-"+ref] = interval(a,b,rows) | {
                "delta":report["arms"][name]["capture"]-report["arms"][ref]["capture"],
                "new":sum(truth[c] for c in set(a)-set(b)),"lost":sum(truth[c] for c in set(b)-set(a))}
    target = OUT/("results.json" if remote else "controls.json")
    if args.replay:
        if load_json(target) != report:
            raise ValueError("Receipt replay drift")
        print("Verified exact replay")
    else:
        write_json(target,report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live",action="store_true")
    mode.add_argument("--replay",action="store_true")
    with FileLock(str(PRIVATE/"experiment.lock"),timeout=0):
        main(parser.parse_args())
