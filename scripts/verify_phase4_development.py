"""Recount Phase 4 development results from private traces and PAD development truth."""
import csv
from collections import Counter
from pathlib import Path

from skinguard.data import digest, load_json
from skinguard.phase4_development import DEV_ROLES, main_budget, verify_roles

ROOT = Path(".runtime")
OUT = Path("phase4")


def main():
    lock = load_json(OUT / "experiment_lock.json")
    lock_sha = digest((OUT / "experiment_lock.json").read_bytes())
    private = ROOT / "phase4"
    split = private / "split_manifest.json"
    assert digest(split.read_bytes()) == lock["development_split_sha256"]
    assignments = load_json(split)
    roles = {name: load_json(ROOT / f"data/truth/{name}.json") for name in DEV_ROLES}
    verify_roles(roles)
    assert assignments["role_by_id"] == {r["id"]: role for role, rows in roles.items() for r in rows}
    folds = assignments["risk_fold_by_id"]
    risk_groups = {str(f): [r for r in roles["riskfit"] if folds[r["id"]] == f] for f in set(folds.values())}
    verify_roles(risk_groups)
    bank_path = private / "bank_full.json"
    receipt = load_json(OUT / "tool_value/bank_full.json")
    assert receipt["lock_sha256"] == lock_sha and receipt["bank_sha256"] == digest(bank_path.read_bytes())
    bank = load_json(bank_path)
    assert len(bank) == receipt["cases"] == 204
    for tool, count in receipt["cost"].items():
        assert sum(row[tool]["status"] == "ok" for row in bank.values()) == count["ok"]
        assert sum(row[tool].get("physical_forwards", 0) for row in bank.values()) == count["physical_forwards"]
    trace_path = private / "development_trajectories.json"
    summary = load_json(OUT / "tool_value/tool_complementarity.json")
    assert digest(trace_path.read_bytes()) == summary["trajectory_sha256"]
    traces = load_json(trace_path)
    predictions = load_json(ROOT / "models/predictions.json")["cases"]
    neg = {row["id"] for row in predictions if row["split"] == "policy_validation" and row["base"] == 0}
    truth = {r["id"]: r["y"] for r in roles["policy_validation"] if r["id"] in neg}
    assert neg == truth.keys()
    with (OUT / "tool_value/development_main_comparison.csv").open() as handle:
        table = {row["policy"]: row for row in csv.DictReader(handle)}
    assert table.keys() == traces.keys()
    k, b = main_budget(len(neg))
    for name, run in traces.items():
        queue, trace, scores = run["queue"], run["trace"], run["scores"]
        assert len(set(queue)) == len(queue) == k
        assert set(queue) <= neg and set(scores) == neg
        assert min(scores[c] for c in queue) >= max(scores[c] for c in neg.difference(queue))
        assert len({(c, tool) for c, tool, _ in trace}) == len(trace)
        assert all(c in neg and (bank[c][tool]["status"] == "ok") == ok for c, tool, ok in trace)
        cost = Counter(tool for _, tool, _ in trace)
        assert sum(cost[tool] * lock["tool_costs"][tool] for tool in cost) == run["spent"] <= run["cap"]
        if not name.endswith("_information"):
            assert run["cap"] <= b
        got = sum(truth[c] for c in queue)
        assert got == int(table[name]["captured_fn"])
        assert sum(truth.values()) - got == int(table[name]["residual_fn"])
        assert int(table[name]["logical_forwards"]) == run["spent"]
    print({"traces": len(traces), "case_n": len(neg), "fn": sum(truth.values()), "k": k, "b": b,
           "lock": lock_sha, "strongest": summary["strongest_development_replay"]["policy"]})


if __name__ == "__main__":
    main()
