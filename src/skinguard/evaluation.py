"""Sealed outputs are evaluated against labels in the offline worker only."""
from collections import defaultdict
from math import ceil

import numpy as np

from .data import load_json
from .runtime import queues, tie
from .store import Problem


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(cases, reviews, labels):
    evaluated = [c for c in cases if c["base"] is not None]
    negatives = [c for c in evaluated if c["base"] == 0]
    unscored = [c for c in cases if c["base"] is None]
    fns = {c["id"] for c in negatives if labels[c["id"]]}
    captures = len(fns & reviews)
    missed = len(fns) - captures
    y_all = sum(labels[c["id"]] for c in cases)
    y_scored = sum(labels[c["id"]] for c in evaluated)
    y_unscored = y_all - y_scored
    return {
        "registered": len(cases), "evaluable": len(evaluated), "negative": len(negatives),
        "unscored": len(unscored), "complete_inference": not unscored,
        "malignant": y_all, "scored_malignant": y_scored, "unscored_malignant": y_unscored,
        "base_positive": len(evaluated) - len(negatives), "initial_fn": len(fns),
        "captured_fn": captures, "residual_fn": missed, "review_count": len(reviews),
        "capture": ratio(captures,len(fns)), "review_yield": ratio(captures,len(reviews)),
        "residual_scored": ratio(missed,y_scored), "residual_all": ratio(missed,y_all),
        "unscored_malignant_rate": ratio(y_unscored,y_all),
        "review_rate": ratio(len(reviews),len(negatives)),
        "remaining_negative_coverage": ratio(len(negatives)-len(reviews),len(negatives)),
        "unreviewed_malignancy": ratio(missed,len(negatives)-len(reviews)),
        "total_routed_workload": len(unscored) + len(evaluated)-len(negatives) + len(reviews),
    }


def evaluate(run, truth):
    if not run["sealed"] or run["human_modified"]:
        raise Problem("EVALUATION_NOT_ALLOWED", "需要封存的自动运行")
    cases = run["cases"]
    labels = {r["id"]: r["y"] for r in truth}
    complete = all(c["id"] in labels for c in cases)
    eligible = [c for c in cases if c["id"] in labels]
    reviews = {c["id"] for c in queues(run)["reviews"]}
    report = metrics(eligible, reviews & labels.keys(), labels)
    report.update(mode=run["mode"], policy=run["policy"], split=run.get("split"),
                  ratio=run["ratio"], multiplier=run["multiplier"], budget=run["budget"],
                  spent=run["spent"], attempts=run["attempts"], seal_hash=run["seal_hash"],
                  registered_total=len(cases), evaluation_status="complete" if complete else "partial")
    report["groups"] = {}
    grouped = defaultdict(set)
    for row in truth:
        grouped[row["group"]].add(row["id"])
    for group, ids in sorted(grouped.items()):
        section = metrics([c for c in eligible if c["id"] in ids], reviews & ids, labels)
        section["small_events"] = min(section["malignant"], section["initial_fn"]) < 20
        report["groups"][group] = section
    observations = [obs for c in cases for obs in c["observations"].values()]
    report["tool_failures"] = sum(obs["status"] != "ok" for obs in observations)
    report["physical_forwards"] = sum(obs.get("physical_forwards",0) for obs in observations)
    report["cache_hits"] = sum(obs.get("cache_hit",False) for obs in observations)
    durations = [obs["seconds"] for obs in observations if "seconds" in obs]
    report["tool_seconds"] = sum(durations)
    report["tool_p50_seconds"], report["tool_p95_seconds"] = (
        np.percentile(durations,[50,95]).tolist() if durations else (None,None))
    report["llm_requests"] = 0
    report["llm_tokens"] = 0
    report["llm_usd"] = None
    return report


def evaluate_job(store, run_id):
    with store.connect() as db:
        run = store.get(db, "run", run_id)
    if not run["sealed"] or run["human_modified"]:
        raise Problem("EVALUATION_NOT_ALLOWED", "需要封存自动运行")
    if run["mode"] == "demo":
        truth = [{"id": c["id"], "y": int(int(c["id"].split("-")[-1]) % 3 == 0), "group": "synthetic"} for c in run["cases"]]
    else:
        if run["split"] not in {"riskfit","policy_validation"}:
            raise Problem("INVALID_SPLIT", "正式评估只能通过预注册流程执行")
        truth = load_json(store.root / "data" / "truth" / f'{run["split"]}.json')
    return evaluate(run,truth)


def paired_interval(run_a, run_b, truth, repeats=2000):
    """Resample connected patient clusters and reselect on frozen scores."""
    a = {c["id"]:c for c in run_a["cases"]}
    b = {c["id"]:c for c in run_b["cases"]}
    clusters = defaultdict(list)
    for row in truth:
        if row["id"] in a:
            clusters[row["cluster"]].append(row)
    units = list(clusters.values())
    rng = np.random.default_rng(20261210)
    deltas = []
    by_group = defaultdict(list)
    for _ in range(repeats):
        replicate = [row | {"replicate": i}
                     for i, unit_index in enumerate(rng.integers(0,len(units),len(units)))
                     for row in units[unit_index]]
        negative = [r for r in replicate if a[r["id"]]["base"] == 0]
        fn_count = sum(r["y"] for r in negative)
        if not fn_count:
            continue
        k = ceil(len(negative) * run_a["ratio"])
        ranked = []
        for state in (a,b):
            ranked.append(sorted(negative,key=lambda r: (-state[r["id"]]["risk"],
                                                         tie(r["id"]),r["replicate"]))[:k])
        deltas.append((sum(r["y"] for r in ranked[0])-sum(r["y"] for r in ranked[1]))/fn_count)
        for group in {r["group"] for r in replicate}:
            malignant = sum(r["y"] and r["group"] == group and a[r["id"]]["base"] is not None for r in replicate)
            if malignant:
                by_group[group].append((sum(r["y"] and r["group"] == group for r in ranked[1]) -
                                        sum(r["y"] and r["group"] == group for r in ranked[0])) / malignant)

    def interval(values):
        return np.percentile(values,[2.5,97.5]).tolist() if len(values) >= 1000 else None
    return {"valid":len(deltas), "undefined":repeats-len(deltas), "capture_delta_ci95":interval(deltas),
            "group_residual_delta_ci95":{group:interval(values) for group,values in by_group.items()},
            "scope":"conditional_on_frozen_observations_scores"}
