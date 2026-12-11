"""Evaluate prelocked strategies on sealed group-excluded development trajectories."""
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from phase4_nested import LOCK_NAME, inputs
from phase4_value import csv_rows, interval, profiles, replay
from skinguard.data import digest, load_json, write_json
from skinguard.evaluation import metrics
from skinguard.phase3_monet import MONET
from skinguard.phase4_development import evaluate, main_budget, verify_roles
from skinguard.phase4_value import EmpiricalOpportunity, order
from skinguard.runtime import SECOND


SPECS = {
    "R0": ("R0", "fixed", ()),
    "C2": ("C2", "fixed", (SECOND,)),
    "equal_weight": ("equal_weight", "fixed", (SECOND,)),
    "R1_fixed": ("R1", "fixed", (SECOND,)),
    "R1_boundary": ("R1", "boundary", (SECOND,)),
    "R1_voi": ("R1", "voi", (SECOND,)),
    "R2_boundary": ("R2", "boundary", (MONET,)),
    "R3_high_risk": ("R3", "high_risk", (SECOND, MONET)),
    "R3_voi": ("R3", "voi", (SECOND, MONET)),
}


def run_nested(root=Path(".runtime"), out=Path("phase4")):
    start = perf_counter()
    private = root / "phase4"
    lock_path = out / LOCK_NAME
    lock = load_json(lock_path)
    lock_hash = digest(lock_path.read_bytes())
    state = load_json(out / "state.json")
    if state["nested_lock_hash"] != lock_hash or lock["deployable_policies"] != list(SPECS):
        raise ValueError("Policy specification differs from the registered experiment")
    model_source = private / "nested_predictions.json"
    monet_source = private / "nested_monet.json"
    prep = load_json(out / "dev_splits/nested_manifest.json")
    receipt = load_json(out / "tool_value/nested_bank.json")
    if (prep["lock_sha256"] != lock_hash or receipt["lock_sha256"] != lock_hash
            or prep["predictions_sha256"] != digest(model_source.read_bytes())
            or receipt["bank_sha256"] != digest(monet_source.read_bytes())):
        raise ValueError("Model predictions or observation bank differ from their locked receipts")
    predictions = load_json(model_source)["folds"]
    monet = load_json(monet_source)
    cohort = inputs(root, lock)
    trajectories, cases_by_fold = {}, {}
    all_held_rows = []
    for fold, data in sorted(predictions.items()):
        verify_roles({role: [cohort[c] for c in data[role]] for role in ("risk_oof", "outer_hold")})
        all_held_rows.extend(cohort[c] for c in data["outer_hold"])
        training = {c: row for c, row in data["risk_oof"].items() if row["base"] == 0}
        all_held = data["outer_hold"]
        test = {c: {k: row[k] for k in ("id", "p", "logit", "base")}
                for c, row in all_held.items() if row["base"] == 0}
        train_labels = {c: cohort[c]["y"] for c in training}
        train_bank = {c: {SECOND: tuple(row["second"]), MONET: monet[c]} for c, row in training.items()}
        models = {name: profile.fit(training, train_bank, train_labels) for name, profile in profiles().items()
                  if name in {spec[0] for spec in SPECS.values()}}
        k, b = main_budget(len(test))
        trajectories[fold] = {}
        cases_by_fold[fold] = all_held

        def acquire(case, tool):
            if tool == SECOND:
                return tuple(all_held[case]["second"])
            if tool == MONET:
                return monet[case]
            raise ValueError("Unexpected tool")

        for name, (profile, allocator, tools) in SPECS.items():
            opportunities = EmpiricalOpportunity(training, train_bank, models[profile]) if allocator == "voi" else None
            result = replay(test, acquire, lock["costs"], models[profile], allocator,
                            tools, k, b if tools else 0, opportunity=opportunities)
            trajectories[fold][name] = result
        print(f"Nested fold {fold} sealed: N={len(test)}, K={k}, B={b}", flush=True)

    if len(all_held_rows) != len(cohort) or len({r["id"] for r in all_held_rows}) != len(cohort):
        raise ValueError("An outer evaluation group did not score exactly once")
    trajectory_file = private / "nested_trajectories.json"
    write_json(trajectory_file, trajectories)
    trajectory_file.chmod(0o600)
    # Join labels for evaluation only after each outer trajectory is materialized.
    result_dir = out / "results"
    result_dir.mkdir(exist_ok=True)
    fold_rows, audit, workflow = [], [], []
    merged = {name: [] for name in SPECS}
    negatives = []
    for fold, runs in trajectories.items():
        cohort_rows = cases_by_fold[fold]
        neg = {c: cohort[c]["y"] for c, row in cohort_rows.items() if row["base"] == 0}
        negatives.extend(cohort[c] for c in neg)
        k, b = main_budget(len(neg))
        for name, run in runs.items():
            queue = run["queue"]
            merged[name].extend(queue)
            counts = Counter(tool for _, tool, _ in run["trace"])
            costs = sum(lock["costs"][tool] * n for tool, n in counts.items())
            if costs != run["spent"] or costs > b:
                raise ValueError("Budget accounting does not match the actual action trace")
            fold_rows.append({"policy": name, "fold": fold, "budget": b,
                              "logical_forwards": costs, "dino": counts[SECOND], "monet": counts[MONET],
                              "failures": sum(not ok for _, _, ok in run["trace"]),
                              **evaluate(neg, queue, k=k)})
        total_k = len(cohort_rows) - len(neg) + k
        full_scores = {
            "full_EfficientNet": {c: row["p"] for c, row in cohort_rows.items()},
            "full_DINO": {c: row["second"][0] for c, row in cohort_rows.items()},
            "full_equal_mean": {c: (row["p"] + row["second"][0])/2 for c, row in cohort_rows.items()},
        }
        total_y = sum(cohort[c]["y"] for c in cohort_rows)
        for name, scores in full_scores.items():
            cost = len(scores) * (2 if name == "full_equal_mean" else 1)
            found = sum(cohort[c]["y"] for c in order(scores)[:total_k])
            workflow.append({"fold": fold, "policy": name, "cases": len(cohort_rows), "routed": total_k,
                             "malignant": total_y, "covered": found, "coverage": found/total_y,
                             "logical_visual_forwards": cost,
                             "exceeds_workflow_cap": cost > len(cohort_rows) + b})
        for name, run in runs.items():
            routed = set(run["queue"]) | {c for c, row in cohort_rows.items() if row["base"] == 1}
            found = sum(cohort[c]["y"] for c in routed)
            workflow.append({"fold": fold, "policy": name, "cases": len(cohort_rows), "routed": len(routed),
                             "malignant": total_y, "covered": found, "coverage": found/total_y,
                             "logical_visual_forwards": len(cohort_rows) + run["spent"],
                             "exceeds_workflow_cap": False})
    full_cases = [row for fold in cases_by_fold.values() for row in fold.values()]
    for name, queue in merged.items():
        for group in ("I–II", "III–IV", "V–VI", "unknown"):
            case_group = [row for row in full_cases if cohort[row["id"]]["group"] == group]
            truth = {row["id"]: cohort[row["id"]]["y"] for row in case_group}
            audit.append({"policy": name, "group": group, **metrics(case_group, set(queue) & truth.keys(), truth)})
    cohort_truth = {r["id"]: r["y"] for r in negatives}
    sums = []
    for name, queue in merged.items():
        run_rows = [row for row in fold_rows if row["policy"] == name]
        spent = sum(row["logical_forwards"] for row in run_rows)
        sums.append({"policy": name, "budget": sum(row["budget"] for row in run_rows),
                     "logical_forwards": spent, "dino": sum(row["dino"] for row in run_rows),
                     "monet": sum(row["monet"] for row in run_rows),
                     "failures": sum(row["failures"] for row in run_rows),
                     **evaluate(cohort_truth, queue, k=sum(row["k"] for row in run_rows))})
    csv_rows(result_dir / "nested_by_fold.csv", fold_rows)
    csv_rows(result_dir / "main_comparison.csv", sums)
    csv_rows(result_dir / "group_audit.csv", audit)
    csv_rows(result_dir / "full_workflow_comparison.csv", workflow)
    paired = {}
    for name, queue in merged.items():
        for ref in ("C2", "R1_boundary", "R3_high_risk"):
            if name != ref:
                captured = {c for c in queue if cohort_truth[c]}
                ref_captured = {c for c in merged[ref] if cohort_truth[c]}
                paired[f"{name} vs {ref}"] = {
                    "new_fn": len(captured - ref_captured), "lost_fn": len(ref_captured - captured),
                    **interval(queue, merged[ref], negatives),
                }
    write_json(result_dir / "nested_evidence.json",
               {"lock_sha256": lock_hash, "trace_sha256": digest(trajectory_file.read_bytes()),
                "bank": receipt, "paired": paired, "wall_seconds": perf_counter()-start,
                "scope": "exploratory nested development; no scientific H5 or independent evaluation"})
    print(sums, flush=True)


if __name__ == "__main__":
    run_nested()
