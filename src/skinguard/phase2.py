"""Phase 2 comparators and global allocation, separate from the Phase 1 replay."""
from collections import Counter
from copy import deepcopy
from math import floor, isfinite
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import expit

from .data import digest, load_json
from .risk import gain_function, score_case
from .runtime import COST, SECOND, STABILITY, make_run, reserve, tie
from .store import Problem, encode, uid
from .vision import fitted, get_embeddings, real_cases, real_tool, save_joblib


STRATEGIES = {"B0","B1","B2","B3","B5","C0","C1","C2","C3","C4","C5","C6","C7",
              "Random","High-risk","Boundary","Fixed-first","Shortlist-fixed","LLM"}
DIRECT = {"C2","C3","C4"}
NO_TOOLS = {"B0","B1","B2","C0","C1"}
LEGACY = {"B3":"B3","B5":"B5","C5":"B3","C6":"B5"}
ACTION_LIMIT = 2000
SHORTLIST_SIZE = 8


def limits(n, ratio, multiplier):
    if n < 0 or not all(isfinite(x) for x in (ratio,multiplier)) or not (0 <= ratio <= 1 and 0 <= multiplier <= 2):
        raise ValueError("invalid phase 2 budget")
    k = min(n,max(1,floor(n*ratio))) if ratio > 0 and n else 0
    return k,floor(n*multiplier)


def stack_path(root):
    return root / "phase2" / "stack.joblib"


def fit_stack(root):
    from .vision import raw_logits
    labels = {row["id"]:row["y"] for row in load_json(root / "data/truth/riskfit.json")}
    cases = [row for row in real_cases(root,"riskfit") if row["base"] == 0 and row["id"] in labels]
    vectors = get_embeddings(root,"second")["values"]
    model = fitted(root,"second")
    rows = [row for row in cases if row["id"] in vectors]
    second = raw_logits(model,np.stack([vectors[row["id"]] for row in rows]))
    y = [labels[row["id"]] for row in rows]
    if len(set(y)) != 2:
        raise Problem("STACK_INSUFFICIENT", "固定初始阴性风险拟合集缺少一个类别")
    values = [[row["p"],float(expit(logit/model["temperature"]))] for row,logit in zip(rows,second)]
    stack = make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000)).fit(values,y)
    file = stack_path(root)
    file.parent.mkdir(parents=True,exist_ok=True)
    save_joblib(file,stack)
    return {"cases":len(rows),"malignant":sum(y),"path_name":file.name,"sha256":digest(file.read_bytes()),
            "inputs":["frozen_base_p","observed_calibrated_second_p"],"partition":"riskfit_initial_negative",
            "unobserved_fallback":"frozen_base"}


def observed_score(root, case, strategy, model=None):
    if case["base"] != 0 or strategy in {"B0","B1","C0"} or root is None and strategy not in DIRECT:
        return case["p"]
    if strategy in DIRECT:
        entry = case["observations"].get(SECOND,{})
        if entry.get("status") != "ok" or SECOND in case["excluded"]:
            return case["p"]
        p2 = entry["score"]
        if strategy == "C2":
            return p2
        if strategy == "C3":
            return (case["p"] + p2) / 2.
        if model is not None:
            return float(model.predict_proba([[case["p"],p2]])[0,1])
        return case["p"]
    return score_case(root,case,empty=strategy in NO_TOOLS)[0]


def initial_run(root, cases, strategy, ratio, multiplier, *, seed=0):
    if strategy not in STRATEGIES:
        raise Problem("PHASE2_POLICY_INVALID","未知第二阶段策略",400)
    cases = deepcopy(cases)
    for case in cases:
        if case["base"] == 0:
            case["risk"] = observed_score(root,case,strategy)
            case["risk_model"] = "phase2:" + strategy
    run = make_run("real",cases,ratio,multiplier,strategy,random_seed=seed)
    run["phase"] = 2
    run["k"],run["budget"] = limits(len(run["negative"]),ratio,multiplier)
    run["llm_receipts"] = []
    return run


def action_candidates(run, tools, *, shortlist=False):
    """Only state already observed may enter a budget allocation key."""
    if run["k"] == 0 or run["attempts"] >= ACTION_LIMIT:
        return []
    eligible = [case for case in run["cases"] if case["base"] == 0]
    if not eligible:
        return []
    state = run["policy"]
    if state in NO_TOOLS:
        return []
    if state in DIRECT or state == "Random":
        tools = tuple(a for a in tools if a == SECOND)
    if state == "C7":
        tools = tuple(a for a in tools if a == STABILITY)
    k = min(run["k"],len(eligible))
    ordered = sorted(eligible,key=lambda case:(-case["risk"],tie(case["id"])))
    boundary = ordered[k-1]["risk"]
    remaining = run["budget"] - run["spent"]
    size = {case["id"]:i for i,case in enumerate(ordered)}

    def priority(case):
        if state == "Random":
            return (tie(f'{run["random_seed"]}:{case["id"]}'),)
        if state == "High-risk":
            return (-case["risk"],tie(case["id"]))
        if state in {"Boundary","Shortlist-fixed","LLM"}:
            return (abs(case["risk"]-boundary),size[case["id"]],tie(case["id"]))
        return (tie(case["id"]),)

    found = []
    for case in sorted(eligible,key=priority):
        if len(case["observations"]) >= 2 or case.get("phase2_stopped"):
            continue
        allowed = [action for action in tools if action not in case["observations"] and COST[action] <= remaining]
        if allowed:
            found.append((case,allowed))
        if shortlist and len(found) == SHORTLIST_SIZE:
            break
    return found


def reserve_action(run, tools, *, selected=None):
    if run["execution"]:
        return run["execution"]
    candidates = action_candidates(run,tools,shortlist=run["policy"] in {"Shortlist-fixed","LLM"})
    if not candidates:
        return None
    case,options = candidates[0]
    case_id = case["id"]
    action = options[0]
    if selected is not None:
        case_id,action = selected
        if not any(c["id"] == case_id and action in allowed for c,allowed in candidates):
            raise Problem("PHASE2_ACTION_INVALID","选择超出当前候选、工具或预算")
    run["attempts"] += 1
    run["spent"] += COST[action]
    execution = {"id":uid(),"case_id":case_id,"action":action,"cost":COST[action]}
    run["execution"] = execution
    return execution


def choose_live(run, tools, live):
    # The shortlist frontend/backend does the same candidate generation. The
    # case-local API selects the action for the leading candidate, or stops it.
    for case,allowed in action_candidates(run,tools,shortlist=True):
        action, receipt = live.choose(case,run,allowed)
        run["llm_receipts"].append(receipt)
        if receipt["status"] == "ok":
            if action is None:
                case["phase2_stopped"] = True
                continue
            return case["id"],action
        return case["id"],allowed[0]
    return None


def run_policy(root,cases,strategy,ratio,multiplier, *, tool=None, tools=(SECOND,STABILITY),live=None,seed=0):
    from .vision import load_artifact
    run = initial_run(root,cases,strategy,ratio,multiplier,seed=seed)
    tool = tool or real_tool
    stack = load_artifact(stack_path(root)) if strategy == "C4" else None
    gain = gain_function(root) if LEGACY.get(strategy) == "B5" else None
    rows = {case["id"]:case for case in run["cases"]}
    while run["spent"] < run["budget"]:
        if strategy in LEGACY:
            run["policy"] = LEGACY[strategy]
            execution = reserve(run,gain,tools)
            run["policy"] = strategy
        elif strategy == "LLM":
            if live is None:
                raise Problem("REAL_LLM_REQUIRED","Phase 2 真实策略需要校内服务")
            selected = choose_live(run,tools,live)
            if selected is None:
                if action_candidates(run,tools,shortlist=True):
                    continue
                break
            execution = reserve_action(run,tools,selected=selected)
        else:
            execution = reserve_action(run,tools)
        if execution is None:
            break
        case = rows[execution["case_id"]]
        try:
            outcome = tool(root,case,execution["action"])
        except Exception as exc:
            outcome = {"status":"failed","error_code":getattr(exc,"code",type(exc).__name__)}
        case["observations"][execution["action"]] = execution | outcome
        case["risk"] = observed_score(root,case,strategy,stack)
        run["execution"] = None
        run["revision"] += 1
    run["status"],run["sealed"] = "completed",True
    run["seal_hash"] = digest(encode(run).encode())
    return run


def summarize_actions(run):
    counts = Counter()
    for case in run["cases"]:
        for action,receipt in case["observations"].items():
            counts[(action,receipt["status"])] += 1
    requests = run.get("llm_receipts",[])
    return {
        "case_coverage":sum(bool(c["observations"]) for c in run["cases"]),
        "tools":[{"action":a,"status":s,"count":n} for (a,s),n in sorted(counts.items())],
        "llm_decisions":len(requests),
        "llm_actual_requests":sum(item.get("request_sent",False) for item in requests),
        "llm_status":dict(Counter(item["status"] for item in requests)),
    }


def fit_full_fusion(root):
    """Calibrate a separate full-image classifier; its FN pool is distinct."""
    from .vision import matrix,raw_logits,calibration_point
    x1,y,_ = matrix(root,"base","base_calibration")
    x2,y2,_ = matrix(root,"second","base_calibration")
    if not np.array_equal(y,y2):
        raise Problem("CALIBRATION_ALIGNMENT","分类头校准病例未对齐")
    heads = {kind:fitted(root,kind) for kind in ("base","second")}
    joint = sum(expit(raw_logits(heads[kind],x)/heads[kind]["temperature"])
                for kind,x in (("base",x1),("second",x2))) / 2
    p = np.clip(joint,.000001,.999999)
    stats = calibration_point(np.log(p/(1-p)),y)
    return stats


def full_classifier(root, split, fusion):
    from sklearn.metrics import average_precision_score,roc_auc_score
    from .vision import raw_logits
    truth = {r["id"]:r["y"] for r in load_json(root/"data/truth"/f"{split}.json")}
    rows = [r for r in real_cases(root,split,formal=True) if r["id"] in truth]
    heads = {kind:fitted(root,kind) for kind in ("base","second")}
    cache = {kind:get_embeddings(root,kind)["values"] for kind in heads}
    ids = [r["id"] for r in rows if all(r["id"] in values for values in cache.values())]
    y = np.array([truth[case] for case in ids])
    probs = {}
    for kind, head in heads.items():
        logits = raw_logits(head,np.stack([cache[kind][id_] for id_ in ids]))
        probs[kind] = expit(logits/head["temperature"])
    p = np.clip((probs["base"]+probs["second"])/2,.000001,.999999)
    probs["fusion"] = expit(np.log(p/(1-p))/fusion["temperature"])
    reports = []
    for kind,p in probs.items():
        threshold = fusion["threshold"] if kind=="fusion" else heads[kind]["threshold"]
        positive = p >= threshold
        tp = int(np.count_nonzero(positive & (y==1)))
        fp = int(np.count_nonzero(positive & (y==0)))
        tn = int(np.count_nonzero(~positive & (y==0)))
        fn = int(np.count_nonzero(~positive & (y==1)))
        reports.append({"split":split,"classifier":kind,"registered":len(rows),"predicted":len(ids),
                        "threshold":threshold,"tp":tp,"fp":fp,"tn":tn,"fn":fn,
                        "sensitivity":tp/(tp+fn) if tp+fn else None,
                        "specificity":tn/(tn+fp) if tn+fp else None,
                        "auroc":float(roc_auc_score(y,p)) if len(set(y))==2 else None,
                        "auprc":float(average_precision_score(y,p)) if len(set(y))==2 else None,
                        "workload":tp+fp,"logical_forwards":len(ids)*(2 if kind=="fusion" else 1)})
    return reports
