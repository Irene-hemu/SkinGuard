"""CLI actions for development selection, experiment lock, and blind evaluation."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean

from .data import digest, load_json, write_json
from .evaluation import evaluate, paired_interval
from .risk import artifact, gain_function, score_case
from .runtime import SECOND, STABILITY, make_run, reserve
from .store import Problem, encode
from .vision import real_cases, real_tool


def run_policy(root, split, strategy, ratio, multiplier, *, tools=(SECOND,STABILITY), seed=0):
    cases = real_cases(root, split, formal=True)
    if strategy not in {"B0","B1"}:
        for c in cases:
            if c["base"] == 0:
                c["risk"],c["risk_model"] = score_case(root,c,empty=True)
    run = make_run("real",cases,ratio,multiplier,strategy,split=split,random_seed=seed)
    if strategy == "REF":
        run["budget"] = len(run["negative"]) * 4
    lookup = {c["id"]:c for c in cases}
    gain = gain_function(root) if strategy == "B5" else None
    while execution := reserve(run,gain,tools):
        case = lookup[execution["case_id"]]
        try:
            obs = real_tool(root,case,execution["action"])
        except Exception as exc:
            obs = {"status":"failed","error_code":getattr(exc,"code",type(exc).__name__)}
        case["observations"][execution["action"]] = {**execution,**obs}
        case["risk"],case["risk_model"] = score_case(root,case)
        run["execution"] = None
    run["status"],run["sealed"] = "completed",True
    run["seal_hash"] = digest(encode(run).encode())
    return run


def recipes():
    return [(policy, k, b, None) for policy in ("B0","B1","B2","B3","B4","B5")
            for k in (.1,.2,.3) for b in (0.,.5,1.,2.)] + [
        ("REF",.2,1.,None),("B5",.2,1.,SECOND),("B5",.2,1.,STABILITY),
    ]


def file_hash(path):
    return digest(path.read_bytes()) if path.is_file() else None


def fingerprints(root):
    base = root / "models"
    tracked = [base / f for f in ("base.joblib","second.joblib","risk.joblib","predictions.json","encoder_checks.json")]
    tracked.extend([root / "data" / "split_manifest.json",root / "data" / "runtime.json",
                    root / "data" / "truth" / "internal_test.json", root / "corpus.json"])
    checks = {p.name:file_hash(p) for p in tracked}
    for module in ("data.py","vision.py","risk.py","runtime.py","experiment.py","evaluation.py"):
        p = Path(__file__).with_name(module)
        checks[p.name] = file_hash(p)
    for p in sorted(Path("configs").glob("*")):
        if not p.is_file():
            continue
        checks["configs/" + p.name] = file_hash(p)
    return checks


def lock(root, out):
    if (out / "experiment_lock.json").exists():
        raise Problem("ALREADY_LOCKED", "正式实验已锁定")
    truth = load_json(root / "data" / "truth" / "policy_validation.json")
    reports = {}
    for policy in ("B1","B2","B3","B4","B5"):
        reports[policy] = evaluate(run_policy(root,"policy_validation",policy,.2,1.),truth)
    candidates = ["B3","B5"] if artifact(root) and artifact(root)["gains"] else ["B3"]
    comparator = max(candidates,key=lambda p: (reports[p]["captured_fn"],-reports[p]["spent"],p))
    selection = {
        "schema_version":2,"dataset":"PAD-UFES-20 v1","main":{"B":1.0,"K":.2},
        "seed":20261210,"primary_endpoint":"capture","conditional_bootstrap":2000,
        "h1":"B5" if "B5" in candidates else None,"h2_comparator":comparator,
        "h2_status":"blocked_real_llm_disabled","fingerprints":fingerprints(root),
        "test":"internal_test","recipes":recipes(),"random_ranking_seeds":list(range(20)),
        "policy_validation_fn":reports["B1"]["initial_fn"],
        "policy_selection_status":"exploratory_small_events" if reports["B1"]["initial_fn"] < 20 else "ready",
        "historical_exposure":"unknown","pretraining_overlap":"unknown","retrieval_report_round":False,
        "optional_ddi":"disabled","h1_min_delta_vs_b1":.05,"h1_requires_positive_ci_vs_b2":True,
    }
    write_json(out / "development_metrics.json",reports)
    write_json(out / "experiment_lock.json",selection)
    return selection


def classify_h1(candidate, baseline, empty, ci):
    if candidate["capture"] is None or baseline["capture"] is None or empty["capture"] is None:
        return "不确定"
    observed = candidate["capture"] - baseline["capture"]
    incremental = candidate["capture"] - empty["capture"]
    if observed < .05 or incremental <= 0:
        return "未支持"
    lower = [ci[p]["capture_delta_ci95"] for p in ("B1","B2")]
    return "达成" if all(v and v[0] > 0 for v in lower) else "不确定"


def recipe_record(path, lock_hash, recipe, create):
    """Use only routes with an exact match to the registered lock and recipe."""
    if not path.exists():
        run = create()
        run.pop("seal_hash")
        run["experiment_lock_sha256"] = lock_hash
        run["recipe"] = recipe
        run["seal_hash"] = digest(encode(run).encode())
        write_json(path,run)
    run = load_json(path)
    expected = run.pop("seal_hash",None)
    if (run.get("experiment_lock_sha256") != lock_hash or run.get("recipe") != recipe
        or expected != digest(encode(run).encode()) or not run.get("sealed")):
        raise Problem("SEALED_RUN_MISMATCH","封存轨迹与锁定配方或校验和不一致")
    run["seal_hash"] = expected
    return run


def formal(root,out):
    lock_path = out / "experiment_lock.json"
    configuration = load_json(lock_path)
    if (out / "primary_results.json").exists():
        raise Problem("ALREADY_UNBLINDED","正式测试已评估")
    if configuration.get("schema_version") != 2 or configuration["fingerprints"] != fingerprints(root):
        raise Problem("EXPERIMENT_LOCK_MISMATCH","正式运行配置已改变")
    lock_hash = file_hash(lock_path)
    output = root / "sealed" / lock_hash
    verified = {}
    random_runs = {}
    # Verify every sealed trajectory while evaluation labels are still unopened.
    for policy,k,b,omit in configuration["recipes"]:
        tools = tuple(t for t in (SECOND,STABILITY) if t != omit)
        name = f"{policy}-{k}-{b}" + (f"-no-{omit}" if omit else "")
        verified[name] = recipe_record(output / f"{name}.json",lock_hash,[policy,k,b,omit],
                                       lambda:run_policy(root,"internal_test",policy,k,b,tools=tools))
        print("sealed",name,flush=True)
    for seed in configuration["random_ranking_seeds"]:
        path = output / f"random-{seed}.json"
        random_runs[seed] = recipe_record(path,lock_hash,["B0",.2,1.,seed],
                                        lambda:run_policy(root,"internal_test","B0",.2,1.,seed=seed))
    if file_hash(root / "data" / "truth" / "internal_test.json") != configuration["fingerprints"]["internal_test.json"]:
        raise Problem("TEST_TRUTH_HASH_MISMATCH","测试真值版本发生变化")
    truth = load_json(root / "data" / "truth" / "internal_test.json")
    records = []
    primary = {}
    main_runs = {}
    for policy,k,b,omit in configuration["recipes"]:
        name = f"{policy}-{k}-{b}" + (f"-no-{omit}" if omit else "")
        run = verified[name]
        result = evaluate(run,truth)
        result["ablation"] = omit or ""
        records.append(result)
        if k == .2 and b == 1. and not omit:
            primary[policy] = result
            main_runs[policy] = run
    random_captures = [evaluate(run,truth)["capture"] for run in random_runs.values()]
    random_valid = [v for v in random_captures if v is not None]
    intervals = {}
    h1 = configuration["h1"]
    if h1:
        for baseline in ("B1","B2"):
            intervals[baseline] = paired_interval(main_runs[h1],main_runs[baseline],truth)
    interpretation = {"H1":classify_h1(primary[h1],primary["B1"],primary["B2"],intervals) if h1 else "blocked",
                      "H2":"blocked_real_llm_disabled",
                      "fairness":"描述性分析，参考肤色分组事件数不足",
                      "random_20_seed_mean":mean(random_valid) if random_valid else None}
    fields = [key for key in records[0] if key != "groups"]
    with (out / "budget_metrics.csv").open("w",encoding="utf-8",newline="") as handle:
        writer = csv.DictWriter(handle,fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    write_json(out / "primary_results.json", {"primary":primary,"paired":intervals,"interpretation":interpretation})
    return interpretation


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["lock","formal"])
    parser.add_argument("--root",default=".runtime")
    parser.add_argument("--out",default="results")
    args=parser.parse_args()
    command={"lock":lock,"formal":formal}[args.action]
    print(json.dumps(command(Path(args.root),Path(args.out)),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
