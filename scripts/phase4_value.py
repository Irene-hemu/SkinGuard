"""Run the pre-registered, budget-matched Phase 4 development screen."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from skinguard.data import digest, load_json, write_json
from skinguard.evaluation import metrics
from skinguard.phase3_monet import MONET
from skinguard.phase4_development import Acquisition, evaluate, main_budget
from skinguard.phase4_value import EmpiricalOpportunity, RiskProfile, numeric_observation, order
from skinguard.runtime import SECOND, STABILITY, tie
from skinguard.vision import real_cases


def csv_rows(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def profiles():
    return {
        "R0": RiskProfile("base"),
        "R0c": RiskProfile("logistic"),
        "R1": RiskProfile("logistic", (SECOND,)),
        "R2": RiskProfile("logistic", (MONET,)),
        "R3": RiskProfile("logistic", (SECOND, MONET)),
        "R4": RiskProfile("logistic", (SECOND,), quality=True),
        "R5": RiskProfile("logistic", (SECOND, STABILITY)),
        "C2": RiskProfile("direct", (SECOND,)),
        "equal_weight": RiskProfile("mean", (SECOND,)),
    }


def replay(cases, acquire, costs, profile, allocator, tools, k, budget, *, seed=0, opportunity=None, eligible=None):
    session = Acquisition({case: row["p"] for case, row in cases.items()}, costs, budget, acquire)
    scores = {case: profile.predict(row, [{}])[0] for case, row in cases.items()}
    trace = []
    while k and session.spent < budget:
        ranked = order(scores)
        rank = {case: i for i, case in enumerate(ranked)}
        boundary = scores[ranked[k - 1]]
        best = None
        for case in cases:
            _, seen = session.visible(case)
            for pos, tool in enumerate(tools):
                if tool in seen or session.spent + costs[tool] > budget:
                    continue
                if eligible is not None and not eligible(case, tool):
                    continue
                if allocator == "fixed":
                    key = (tie(case), pos)
                elif allocator == "random":
                    key = (tie(f"{seed}:{case}"), pos)
                elif allocator == "high_risk":
                    key = (-scores[case], tie(case), pos)
                elif allocator == "boundary":
                    key = (abs(scores[case] - boundary), rank[case], pos)
                elif allocator == "voi":
                    if k == len(ranked):
                        continue
                    other = scores[ranked[k - int(rank[case] >= k)]]
                    value = opportunity.value(cases[case], seen, tool, scores[case], other, costs[tool])
                    if value <= 1e-12:
                        continue
                    key = (-value, tie(case), pos)
                else:
                    raise ValueError("Unknown allocator")
                if best is None or key < best[0]:
                    best = (key, case, tool)
        if best is None:
            break
        _, case, tool = best
        observation = session.acquire(case, tool)
        _, seen = session.visible(case)
        scores[case] = profile.predict(cases[case], [seen])[0]
        trace.append((case, tool, observation is not None))
    return {"queue": order(scores)[:k], "scores": scores, "spent": session.spent, "trace": trace}


def cal_stats(truth, scores):
    if len(set(truth)) < 2:
        return {"auroc": None, "auprc": None, "brier": None, "log_loss": None}
    return {"auroc": roc_auc_score(truth, scores), "auprc": average_precision_score(truth, scores),
            "brier": brier_score_loss(truth, scores), "log_loss": log_loss(truth, scores)}


def interval(queue, reference, rows, repeats=2200):
    clusters = defaultdict(list)
    a, b = set(queue), set(reference)
    for row in rows:
        if row["y"]:
            clusters[row["cluster"]].append(int(row["id"] in a) - int(row["id"] in b))
    # Resample all components, including zero-event ones. Preserve frozen inclusion.
    blocks = [clusters[key] for key in sorted({row["cluster"] for row in rows})]
    counts = np.array([len(block) for block in blocks])
    differences = np.array([sum(block) for block in blocks])
    ids = np.random.default_rng(20261210).integers(0, len(blocks), size=(repeats, len(blocks)))
    denominators = counts[ids].sum(axis=1)
    valid = denominators > 0
    values = differences[ids[valid]].sum(axis=1) / denominators[valid]
    return {"delta_ci95": np.percentile(values, [2.5, 97.5]).tolist() if len(values) else None,
            "replicates": int(valid.sum()), "method": "component bootstrap, fixed realized review membership"}


def main(root, out):
    state = load_json(out / "state.json")
    lock_path = out / "experiment_lock.json"
    lock = load_json(lock_path)
    lock_hash = digest(lock_path.read_bytes())
    if state["lock_hash"] != lock_hash or state["active_gate"] != "P4-2":
        raise ValueError("Unregistered development run")
    private = root / "phase4"
    split = load_json(private / "split_manifest.json")
    if digest((private / "split_manifest.json").read_bytes()) != lock["development_split_sha256"]:
        raise ValueError("Wrong split manifest")
    receipt = load_json(out / "tool_value/bank_full.json")
    if receipt["lock_sha256"] != lock_hash or receipt["bank_sha256"] != digest((private / "bank_full.json").read_bytes()):
        raise ValueError("Tool bank does not match the current locked receipt")
    raw = load_json(private / "bank_full.json")
    bank = {case: {tool: numeric_observation(tool, obs) for tool, obs in row.items()} for case, row in raw.items()}
    train = {row["id"]: row for row in real_cases(root, "riskfit") if row["base"] == 0}
    registered = real_cases(root, "policy_validation")
    dev = {row["id"]: row for row in registered if row["base"] == 0}
    if set(bank) != train.keys() | dev.keys() or train.keys() & dev.keys():
        raise ValueError("Bank must cover exactly the two development negative pools")
    train_bank = {case: bank[case] for case in train}
    train_labels = {row["id"]: row["y"] for row in load_json(root / "data/truth/riskfit.json")
                    if row["id"] in train}
    folds = split["risk_fold_by_id"]
    cost = lock["tool_costs"]
    oof_data = {}
    stats = []
    for name in lock["screen_heads"]:
        oof_data[name] = {}
        for fold in sorted(set(folds.values())):
            fit_cases = {case: train[case] for case in train if folds[case] != fold}
            fitted = profiles()[name].fit(fit_cases, {case: train_bank[case] for case in fit_cases},
                                          {case: train_labels[case] for case in fit_cases})
            valid = [case for case in train if folds[case] == fold]
            scores = {case: fitted.predict(train[case], [bank[case]])[0] for case in valid}
            oof_data[name].update(scores)
            fold_k, _ = main_budget(len(valid))
            labels = {case: train_labels[case] for case in valid}
            stats.append({"role": "riskfit_oof", "head": name, "fold": fold,
                          **evaluate(labels, order(scores)[:fold_k], k=fold_k),
                          **cal_stats([labels[c] for c in valid], [scores[c] for c in valid])})

    fitted = {name: profile.fit(train, train_bank, train_labels) for name, profile in profiles().items()}
    k, b = main_budget(len(dev))
    results = {}

    def execute(name, profile, allocator, tools, budget=b, seed=0):
        opportunities = EmpiricalOpportunity(train, train_bank, fitted[profile]) if allocator == "voi" else None
        result = replay(dev, lambda c,t: bank[c][t], cost, fitted[profile], allocator,
                        tools, k, budget, seed=seed, opportunity=opportunities)
        results[name] = result | {"profile": profile, "allocator": allocator, "cap": budget}

    execute("R0", "R0", "fixed", (), 0)
    execute("R0c", "R0c", "fixed", (), 0)
    execute("C2", "C2", "fixed", (SECOND,))
    execute("equal_weight", "equal_weight", "fixed", (SECOND,))
    for name in ("R1", "R2", "R3", "R4", "R5"):
        tools = fitted[name].tools
        execute(f"{name}_full_information", name, "fixed", tools, sum(cost[t] for t in tools)*len(dev))
        execute(f"{name}_fixed", name, "fixed", tools)
    for allocator in ("high_risk", "boundary", "voi"):
        execute(f"R1_{allocator}", "R1", allocator, (SECOND,))
        execute(f"R3_{allocator}", "R3", allocator, (SECOND, MONET))
    for seed in lock["random_seeds"]:
        execute(f"R1_random_{seed}", "R1", "random", (SECOND,), seed=seed)
    trajectories = private / "development_trajectories.json"
    write_json(trajectories, results)
    trajectories.chmod(0o600)
    # Ground-truth join occurs after all action traces and queues are sealed.
    truth_all = load_json(root / "data/truth/policy_validation.json")
    truth = {row["id"]: row["y"] for row in truth_all if row["id"] in dev}
    captured = {name: {case for case in result["queue"] if truth[case]} for name, result in results.items()}
    comparison = []
    groups = []
    for name, result in results.items():
        queue = result["queue"]
        actions = Counter(tool for _, tool, _ in result["trace"])
        comparison.append({"policy": name, "profile": result["profile"], "allocation": result["allocator"],
                           "budget_cap": result["cap"], "logical_forwards": result["spent"],
                           "actions_dino": actions[SECOND], "actions_monet": actions[MONET], "actions_stability": actions[STABILITY],
                           "tool_failures": sum(not ok for _, _, ok in result["trace"]),
                           **evaluate(truth, queue, k=k), "new_fn_vs_C2": len(captured[name]-captured["C2"]),
                           "lost_fn_vs_C2": len(captured["C2"]-captured[name]),
                           "queue_overlap_vs_C2": len(set(queue) & set(results["C2"]["queue"]))})
        if name.endswith("_full_information") or name in {"R0", "R0c"}:
            label_order = [truth[c] for c in dev]
            stats.append({"role": "policy_validation", "head": result["profile"], "fold": "",
                          **evaluate(truth, queue, k=k),
                          **cal_stats(label_order, [result["scores"][c] for c in dev])})
        if "_random_" not in name and not name.endswith("_full_information"):
            for group in ("I–II", "III–IV", "V–VI", "unknown"):
                group_labels = {row["id"]: row["y"] for row in truth_all if row["group"] == group}
                cases = [case for case in registered if case["id"] in group_labels]
                groups.append({"policy": name, "group": group,
                               **metrics(cases, set(queue) & group_labels.keys(), group_labels)})
    directory = out / "tool_value"
    csv_rows(directory / "tool_value.csv", stats)
    csv_rows(directory / "development_main_comparison.csv", comparison)
    csv_rows(directory / "development_group_audit.csv", groups)
    ranked = sorted((row for row in comparison if row["budget_cap"] <= b and "_random_" not in row["policy"]),
                    key=lambda row: (-row["captured_fn"], row["logical_forwards"], row["policy"]))
    paired = {name: interval(results[name]["queue"], results["C2"]["queue"],
                             [row for row in truth_all if row["id"] in dev])
              for name in ("R1_boundary", "R1_voi", "R2_fixed", "R3_voi", "R5_fixed", ranked[0]["policy"])}
    random = [row["captured_fn"] for row in comparison if "_random_" in row["policy"]]
    summary = {"lock_sha256": lock_hash, "trajectory_sha256": digest(trajectories.read_bytes()),
               "primary_budget": b, "strongest_development_replay": ranked[0], "top_five": ranked[:5],
               "paired_vs_c2": paired, "random_20_seed_summary": {"mean": np.mean(random), "range": [min(random), max(random)]},
               "truth_aware_trivial_upper_bound": min(k, sum(truth.values())),
               "complementarity_full_information": {
                   name: {"new_fn_vs_full_R1": len(captured[name]-captured["R1_full_information"]),
                          "lost_fn_vs_full_R1": len(captured["R1_full_information"]-captured[name])}
                   for name in ("R2_full_information", "R3_full_information", "R4_full_information", "R5_full_information")}}
    write_json(directory / "tool_complementarity.json", summary)
    print(ranked[:5], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(".runtime"))
    parser.add_argument("--out", type=Path, default=Path("phase4"))
    args = parser.parse_args()
    main(args.root, args.out)
