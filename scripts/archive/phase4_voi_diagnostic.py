"""Paired test of recentering posterior samples in the existing offline VOI proxy."""
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from phase4_value import interval, profiles, replay
from skinguard.data import digest, load_json, write_json
from skinguard.phase3_monet import MONET
from skinguard.phase4_development import evaluate, main_budget
from skinguard.phase4_value import EmpiricalOpportunity, numeric_observation
from skinguard.runtime import SECOND
from skinguard.vision import real_cases


class CenteredOpportunity(EmpiricalOpportunity):
    def value(self, case, seen, tool, current, other_boundary, cost):
        output = self.after(case, seen, tool)
        if output is None:
            return -np.inf
        global_values, local_values = output
        weight = len(local_values) + 12
        expected_score = (local_values.sum() + 12 * global_values.mean()) / weight
        correction = current - expected_score
        local = np.maximum(np.clip(local_values + correction, 0, 1) - other_boundary, 0).sum()
        global_ = np.maximum(np.clip(global_values + correction, 0, 1) - other_boundary, 0).mean()
        return ((local + 12 * global_) / weight - max(0., current - other_boundary)) / cost


def main():
    start = perf_counter()
    root = Path(".runtime")
    out = Path("phase4")
    lock_file = out / "policies/voi_recenter_lock.json"
    lock = load_json(lock_file)
    path = root / "phase4/bank_full.json"
    assert digest(path.read_bytes()) == load_json(out / "tool_value/bank_full.json")["bank_sha256"]
    raw = load_json(path)
    train = {row["id"]: row for row in real_cases(root, "riskfit") if row["base"] == 0}
    dev = {row["id"]: row for row in real_cases(root, "policy_validation") if row["base"] == 0}
    assert not (train.keys() & dev.keys())
    train_labels = {row["id"]: row["y"] for row in load_json(root / "data/truth/riskfit.json")
                    if row["id"] in train}
    train_bank = {i: {t: numeric_observation(t, raw[i][t]) for t in (SECOND, MONET)} for i in train}
    profile = profiles()["R3"].fit(train, train_bank, train_labels)
    k, b = main_budget(len(dev))
    assert (k, b) == (lock["k"], lock["b"])
    opportunity = CenteredOpportunity(train, train_bank, profile)
    result = replay(dev, lambda c,t: numeric_observation(t, raw[c][t]), {SECOND: 1, MONET: 1}, profile,
                    "voi", (SECOND, MONET), k, b, opportunity=opportunity)
    private = root / "phase4/voi_recenter_trajectory.json"
    write_json(private, result)
    private.chmod(0o600)
    base = root / "phase4/development_trajectories.json"
    assert digest(base.read_bytes()) == load_json(out / "tool_value/tool_complementarity.json")["trajectory_sha256"]
    previous = load_json(base)
    labels = [row for row in load_json(root / "data/truth/policy_validation.json") if row["id"] in dev]
    truth = {row["id"]: row["y"] for row in labels}
    comparisons = {}
    score = evaluate(truth, result["queue"], k=k)
    for name in ("R3_voi", "R1_boundary", "C2"):
        baseline = evaluate(truth, previous[name]["queue"], k=k)
        comparisons[name] = {"captured_fn": baseline["captured_fn"],
                             "delta_pp": 100 * (score["capture"] - baseline["capture"]),
                             **interval(result["queue"], previous[name]["queue"], labels)}
    keep = (score["captured_fn"] >= comparisons["R3_voi"]["captured_fn"]
            and score["captured_fn"] >= comparisons["R1_boundary"]["captured_fn"])
    report = {"lock_sha256": digest(lock_file.read_bytes()), "trace_sha256": digest(private.read_bytes()),
              "metric": score, "spent": result["spent"], "tools": Counter(t for _, t, _ in result["trace"]),
              "comparisons": comparisons, "retain": keep, "wall_seconds": perf_counter()-start,
              "real_api_requests": 0, "expanded_outer_rerun": False}
    write_json(out / "tool_value/voi_recenter.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
