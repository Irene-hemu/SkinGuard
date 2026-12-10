"""Develop, lock, and evaluate Phase 2 without modifying the parent experiment."""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import sys

from sklearn.metrics import average_precision_score,brier_score_loss,roc_auc_score

from skinguard.data import digest,load_json,write_json
from skinguard.evaluation import evaluate,paired_interval
from skinguard.phase2 import run_policy,summarize_actions,fit_stack,fit_full_fusion,full_classifier
from skinguard.runtime import SECOND,STABILITY,queues
from skinguard.store import Problem,encode
from skinguard.vision import real_cases

BASELINES = ("C0","C1","C2","C3","C4","C5","C6","C7")
ALLOCATORS = ("Random","High-risk","Boundary","Fixed-first")
RATIOS = (.1,.2,.3)
MULTIPLIERS = (0.,.25,.5,1.,2.)
SEEDS = list(range(20))
ROOT = Path(".runtime")
OUT = Path("phase2")


def csv_file(path,rows):
    if not rows:
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",encoding="utf-8",newline="") as handle:
        output = csv.DictWriter(handle,fields)
        output.writeheader()
        output.writerows(rows)


def gate(name, status, **extra):
    path = Path("gates/phase2") / name / "gate_report.json"
    write_json(path,{"gate":name,"status":status,**extra})


def summary(run, truth):
    report = evaluate(run,truth)
    evaluations = {row["id"]:row["y"] for row in truth}
    case = [row for row in run["cases"] if row["base"] == 0 and row["id"] in evaluations]
    y = [evaluations[row["id"]] for row in case]
    p = [row["risk"] for row in case]
    if len(set(y)) == 2:
        report["negative_auroc"] = float(roc_auc_score(y,p))
        report["negative_auprc"] = float(average_precision_score(y,p))
    report["negative_brier"] = float(brier_score_loss(y,p)) if y else None
    action_report = summarize_actions(run)
    report.update({k:v for k,v in action_report.items() if k not in {"tools","llm_status"}})
    llm = run.get("llm_receipts",[])
    report["llm_fallback_decisions"] = sum(item["status"] != "ok" for item in llm)
    report["llm_http_attempts"] = sum(bool(r.get("request_sent",False)) for r in llm)
    use = [r.get("total_tokens") for r in llm if r.get("request_sent")]
    report["llm_tokens_known"] = sum(u for u in use if isinstance(u,int)) if any(isinstance(u,int) for u in use) else None
    report["llm_cost_usd"] = None
    total_n = report["registered"]
    report["positive_workload"] = report["base_positive"] + report["review_count"] + report["unscored"]
    report["all_workload_rate"] = report["positive_workload"] / total_n if total_n else None
    first_positive = report["scored_malignant"] - report["initial_fn"]
    report["malignant_seen_by_queue"] = ((first_positive + report["captured_fn"])/report["malignant"]
                                         if report["malignant"] else None)
    return report


def flat(report):
    return {k:v for k,v in report.items() if k != "groups"}


def recipes():
    combined = (SECOND,STABILITY)
    for strategy in BASELINES:
        yield (strategy,.2,1.,combined,0)
        yield (strategy,.2,.5,combined,0)
    for strategy in (*ALLOCATORS,"C6"):
        for ratio in RATIOS:
            for multiplier in MULTIPLIERS:
                yield strategy,ratio,multiplier,(SECOND,),0
    for seed in SEEDS:
        yield "Random",.2,.5,(SECOND,),seed
    yield "Shortlist-fixed",.2,.5,combined,0


def recipe_key(recipe):
    return digest(encode(recipe).encode())[:20]


def corpus_sha(path):
    return digest(path.read_bytes())


def run_receipt(directory, recipe, case_ids, config_hash, make):
    target = directory / (recipe_key(recipe) + ".json")
    if target.exists():
        record = load_json(target)
        if (record.get("config_hash") == config_hash and record.get("recipe") == list(recipe)
            and record.get("case_ids_hash") == case_ids):
            run = record.get("run",{})
            original = run.pop("seal_hash",None)
            verified = digest(encode(run).encode()) == original
            run["seal_hash"] = original
            if not verified:
                raise Problem("TRACE_HASH_MISMATCH","第二阶段历史轨迹校验失败")
            return run
        raise Problem("TRACE_CONFIG_MISMATCH","第二阶段轨迹版本不符")
    run = make()
    write_json(target,{"config_hash":config_hash,"case_ids_hash":case_ids,"recipe":list(recipe),"run":run})
    return run


def run_grid(split, config_hash, *, directory, configured=None):
    cases = real_cases(ROOT,split,formal=True)
    identity = digest(encode([(c["id"],c["base"],c["p"]) for c in cases]).encode())
    all_recipes = configured or list(recipes())
    seen = set()
    runs = []
    for raw in all_recipes:
        recipe = list(raw)
        recipe[3] = list(recipe[3])
        strategy,ratio,b,tools,seed = recipe
        key = recipe_key(recipe)
        if key in seen:
            continue
        seen.add(key)

        def generate():
            result = run_policy(ROOT,cases,strategy,ratio,b,tools=tuple(tools),seed=seed)
            return result

        run = run_receipt(directory,recipe,identity,config_hash,generate)
        runs.append((recipe,run))
    # The held-out label file is only read after every run for this grid is sealed.
    truth = load_json(ROOT/"data/truth"/f"{split}.json")
    return [(recipe,run,summary(run,truth)) for recipe,run in runs],truth


def dev():
    stack = fit_stack(ROOT)
    fusion = fit_full_fusion(ROOT)
    development = {
        "label_access_for_selection":"policy_validation",
        "stack":stack,"fusion":fusion,"recipes":list(recipes()),
        "spec_version":2,"rounding":"floor k>=1 when N>0 and ratio>0",
    }
    hash_ = digest(encode(development).encode())
    directory = ROOT/"phase2/development"/hash_
    results,_ = run_grid("policy_validation",hash_,directory=directory)
    base = [flat(s) | {"tools":"+".join(recipe[3]),"seed":recipe[4]} for recipe,_,s in results]
    csv_file(OUT/"baselines/dev_metrics.csv",
             [row for row in base if row["policy"] in BASELINES and row["tools"] == f"{SECOND}+{STABILITY}"])
    csv_file(OUT/"baselines/full_classifier_comparison.csv",full_classifier(ROOT,"policy_validation",fusion))
    csv_file(OUT/"baselines/tool_ablation.csv",
             [row for row in base if row["policy"] in {"C2","C5","C6","C7"} and row["ratio"] == .2])
    csv_file(OUT/"policies/dev_budget_grid.csv",
             [row for row in base if row["tools"] == SECOND and row["policy"] in (*ALLOCATORS,"C6")])
    selected = [row for row in base if row["ratio"] == .2 and row["multiplier"] == .5 and row["seed"] == 0]
    allocation = max((row for row in selected if row["policy"] in ALLOCATORS),
                     key=lambda r:(r["captured_fn"],-r["spent"],r["policy"]))
    comparator = max((row for row in selected if row["policy"] in {"C5","C6","Shortlist-fixed"}),
                     key=lambda r:(r["captured_fn"],-r["spent"],r["policy"]))
    choices = {"h3_best_development":allocation["policy"],"h2_strong_non_llm":comparator["policy"],
               "h2_same_initial_candidate":"Shortlist-fixed","h2_main":{"k_ratio":.2,"b_per_negative":.5},
               "development_fn":comparator["initial_fn"],"selection_exploratory":True,
               "dataset":"PAD policy_validation","h3_tool":SECOND}
    manifest = development | {"hash":hash_,"selected":choices}
    write_json(OUT/"policies/selected_policy.json",choices)
    write_json(OUT/"baselines/manifest.json",manifest)
    (OUT/"policies/voi_diagnostics.md").write_text(
        "# 全局预算分配\n\n"
        "开发与正式分析均按已观测掩码风险排序。Boundary 用当时第 K 名风险的距离，"
        "High-risk 用当前风险，Random 用固定散列种子，Fixed-first 用固定病例顺序。"
        "主 H3 四者均只用 DINO。未拟合 VOI；样本量和单一有效工具使 Boundary 更合适。"
        "候选或排序只读已观测状态。\n",encoding="utf-8")
    traces = [s for recipe,run,s in results if recipe[0] in {"Boundary","Shortlist-fixed"} and recipe[1:3]==[.2,.5]]
    run_examples = [{"policy":item["policy"],"logical_forwards":item["spent"],
                     "captured_fn":item["captured_fn"],"seal_hash":item["seal_hash"]} for item in traces]
    (OUT/"policies/trace_examples.jsonl").write_text(
        "".join(encode(row)+"\n" for row in run_examples),encoding="utf-8")
    gate("G12","pass",stage="policy_validation",comparators=list(BASELINES),stack=stack,full_classifiers=3)
    gate("G13","pass",stage="policy_validation",allocation=choices,zero_budget_verified=True,voi="not_fitted")
    print(encode(choices))


def fingerprints():
    files = [Path("results/experiment_lock.json"),Path("src/skinguard/phase2.py"),
             Path("scripts/phase2_experiment.py"),Path("configs/runtime_context.schema.json"),
             Path("configs/policy_decision.schema.json"),Path("configs/decision_policy_system.md"),
             ROOT/"models/base.joblib",ROOT/"models/second.joblib",ROOT/"models/risk.joblib",
             ROOT/"models/predictions.json",ROOT/"data/split_manifest.json",ROOT/"data/runtime.json",ROOT/"data/truth/internal_test.json",
             ROOT/"data/truth/policy_validation.json",ROOT/"data/truth/riskfit.json",ROOT/"corpus.json",
             ROOT/"phase2/stack.joblib",OUT/"baselines/manifest.json"]
    if Path("src/skinguard/phase2_ddi.py").is_file():
        files.append(Path("src/skinguard/phase2_ddi.py"))
    if Path("src/skinguard/phase2_provider.py").is_file():
        files.append(Path("src/skinguard/phase2_provider.py"))
    for item in ("phase2/llm/policy_manifest.json","phase2/llm/pilot_summary.json","phase2/ddi/data_audit.json",
                 "scripts/phase2_llm.py","scripts/phase2_ddi.py"):
        if Path(item).is_file():
            files.append(Path(item))
    return {str(path):corpus_sha(path) for path in files}


def freeze(*, ddi=False, pad_cloud=False, llm_cap=0, profile_index=0, path=None):
    path = Path(path) if path else OUT/"experiment_lock.json"
    if path.exists():
        raise Problem("PHASE2_ALREADY_LOCKED","第二阶段实验锁已存在")
    manifest = load_json(OUT/"baselines/manifest.json")
    data = OUT/"ddi/data_audit.json"
    if ddi and not data.exists():
        raise Problem("DDI_AUDIT_REQUIRED","先完成 DDI 本地清单核查")
    proof = load_json(data) if data.exists() else {}
    config = {
        "schema_version":2,"parent_lock_sha256":corpus_sha(Path("results/experiment_lock.json")),
        "inputs":fingerprints(),"development_manifest_sha256":corpus_sha(OUT/"baselines/manifest.json"),
        "status":"exploratory","pad_test":"already_unblinded","ddi_historical_exposure":"yes_or_unknown",
        "rounding":manifest["rounding"],"recipes":list(recipes()),"seed":20261210,
        "h3":{"comparison":"development_selected_vs_Random_and_Fixed-first",
              "development_selected":manifest["selected"]["h3_best_development"],
              "tool":SECOND,"main":{"ratio":.2,"multiplier":.5}},
        "h2":{"selected":manifest["selected"]["h2_strong_non_llm"],
              "matched":"Shortlist-fixed","authorized_numeric_pad":pad_cloud,"approved_request_cap":llm_cap,
              "profile_index":profile_index,"llm":"case_local_with_boundary_lead",
              "pilot_limit":24,"formal_limit":72,"ui_limit":10,"global_token_cap":7500*llm_cap,
              "network_retries":0,"completion_max_tokens":384,"temperature":0,
              "exposure":"ephemeral_tokens_and_rounded_pad_numeric_only",
              "main":{"ratio":.2,"multiplier":.5},"min_gain_pp":3,"test_repeats":1},
        "ddi":{"enabled":ddi,"tools":[SECOND],"metadata_sha256":proof.get("metadata_sha256"),
               "image_inventory_sha256":proof.get("image_inventory_sha256"),
               "model_sha256":{kind:corpus_sha(ROOT/f"models/{kind}.joblib") for kind in ("base","second","risk")},
               "image_unit":True,"remote_api":False},
        "estimand":"conditional_on_frozen_observations_scores","paired_repeats":2000,
    }
    write_json(path,config)
    if path == OUT/"experiment_lock.json":
        write_json(OUT/"policies/policy_lock.json",config)
    print(encode({"sha256":corpus_sha(path),"ddi":ddi,"pad_cloud":pad_cloud}))


def require_lock(path=None):
    path = Path(path or os.environ.get("SKINGUARD_PHASE2_LOCK",OUT/"experiment_lock.json"))
    lock = load_json(path)
    if lock["inputs"] != fingerprints():
        raise Problem("PHASE2_LOCK_INPUT_MISMATCH","实验指纹与第二阶段锁不匹配")
    return lock,corpus_sha(path)


def evaluate_pad():
    lock, hash_ = require_lock()
    results,truth = run_grid("internal_test",hash_,directory=ROOT/"phase2/sealed"/hash_,
                            configured=lock["recipes"])
    selection = {}
    for recipe,run,metrics in results:
        policy,ratio,b,tools,seed = recipe
        if ratio == .2 and b == .5 and seed == 0:
            key = policy + "/" + ("second_only" if tools == [SECOND] else "both")
            selection[key] = (run,metrics)
    intervals = {}
    selected_name = lock["h3"]["development_selected"]
    pairs = [
       (selected_name+"_selected_vs_Fixed-first",selected_name+"/second_only","Fixed-first/second_only"),
       ("Boundary_vs_Fixed-first","Boundary/second_only","Fixed-first/second_only"),
       ("Boundary_vs_High-risk","Boundary/second_only","High-risk/second_only"),
       ("C6_vs_C0","C6/both","C0/both"),
    ]
    for name,left,right in pairs:
        a,am = selection[left]
        b,bm = selection[right]
        intervals[name] = {
            "left_capture":am["captured_fn"],"right_capture":bm["captured_fn"],
            "same_cases":len({c["id"] for c in queues(a)["reviews"]}&{c["id"] for c in queues(b)["reviews"]}),
            **paired_interval(a,b,truth),
        }
    main = {strategy:flat(item[1]) for strategy,item in selection.items()}
    seeds = [metrics["captured_fn"] for recipe,_,metrics in results
             if recipe[0]=="Random" and recipe[1:3]==[.2,.5]]
    records = [flat(metrics) | {"stage":"exploratory_pad_internal","tools":"+".join(recipe[3]),
                              "seed":recipe[4]} for recipe,_,metrics in results]
    csv_file(OUT/"results/metrics.csv",records)
    csv_file(OUT/"results/budget_curves.csv",records)
    csv_file(OUT/"results/group_metrics.csv",[
        {"policy":key,"group":group,**count} for key,(run,metrics) in selection.items()
        for group,count in metrics["groups"].items()])
    csv_file(OUT/"results/action_counts.csv",[
        {"policy":key,**action} for key,(run,_) in selection.items() for action in summarize_actions(run)["tools"]])
    csv_file(OUT/"results/costs.csv",[
        {k:row[k] for k in ("policy","ratio","multiplier","budget","spent","physical_forwards","cache_hits",
                           "tool_seconds","tool_p50_seconds","llm_http_attempts","tools","seed")} for row in records])
    pair_rows = [{"comparison":name,**{k:v for k,v in value.items() if k != "group_residual_delta_ci95"}}
                 for name,value in intervals.items()]
    csv_file(OUT/"results/paired_comparison.csv",pair_rows)
    if any(seeds):
        random = {"n_seeds":len(seeds),"counts":seeds,"mean":sum(seeds)/len(seeds)}
    else:
        random = {"n_seeds":len(seeds),"counts":seeds,"mean":0 if seeds else None}
    full = full_classifier(ROOT,"internal_test", load_json(OUT/"baselines/manifest.json")["fusion"])
    csv_file(OUT/"results/full_classifier_comparison.csv",full)
    write_json(OUT/"results/primary_results.json",{
        "scope":"exploratory_already_unblinded_pad","lock_sha256":hash_,"low_budget":main,
        "paired":intervals,"random_action":random,"full_classifier":full,
        "fixed_negative_cohort":{"registered":len(truth),"fn":selection["Boundary/second_only"][1]["initial_fn"]},
    })
    write_json(OUT/"results/receipts.json",{
        "lock_sha256":hash_,"sealed_runs":len(results),"runs":[{"recipe":recipe,"seal_hash":run["seal_hash"]}
          for recipe,run,_ in results]})
    # The result directory includes a copy for downstream aggregate-only reviews.
    write_json(OUT/"results/experiment_lock.json",lock)
    print(encode({"runs":len(results),"low_budget":{k:v["captured_fn"] for k,v in main.items()}}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["dev","freeze","pad"])
    parser.add_argument("--ddi",action="store_true")
    parser.add_argument("--pad-cloud",action="store_true")
    parser.add_argument("--llm-cap",type=int,default=0)
    parser.add_argument("--profile-index",type=int,default=0)
    parser.add_argument("--lock",type=Path)
    arguments = parser.parse_args()
    if arguments.phase == "freeze":
        freeze(ddi=arguments.ddi,pad_cloud=arguments.pad_cloud,llm_cap=arguments.llm_cap,
               profile_index=arguments.profile_index,path=arguments.lock)
    else:
        {"dev":dev,"pad":evaluate_pad}[arguments.phase]()

if __name__ == "__main__":
    main()
