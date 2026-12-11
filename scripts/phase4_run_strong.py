"""Run the frozen DINO Boundary comparator with real tooling and no holdout labels."""
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from phase4_value import profiles, replay
from skinguard.data import digest, load_json, write_json
from skinguard.phase4_development import main_budget
from skinguard.phase4_medical import overlay_runtime
from skinguard.phase4_value import numeric_observation
from skinguard.runtime import SECOND
from skinguard.vision import real_cases, real_tool


def main():
    root, out = Path(".runtime"), Path("phase4")
    start = perf_counter()
    reference = load_json(out / "results/nested_evidence.json")
    lock_file = out / "policies/nested_development_lock.json"
    if digest(lock_file.read_bytes()) != reference["lock_sha256"]:
        raise ValueError("Nested comparator evidence does not match its lock")
    cases = {role: {row["id"]: row for row in real_cases(root, role) if row["base"] == 0}
             for role in ("riskfit", "policy_validation")}
    train, development = cases["riskfit"], cases["policy_validation"]
    if set(train) & set(development):
        raise ValueError("Comparator fit and execution share cases")
    truth = {row["id"]: row["y"] for row in load_json(root / "data/truth/riskfit.json")
             if row["id"] in train}
    bank_path = root / "phase4/bank_full.json"
    if digest(bank_path.read_bytes()) != load_json(out / "tool_value/bank_full.json")["bank_sha256"]:
        raise ValueError("Comparator training cache has changed")
    raw = load_json(bank_path)
    training = {case: {SECOND: numeric_observation(SECOND, raw[case][SECOND])} for case in train}
    profile = profiles()["R1"].fit(train, training, truth)
    runtime = overlay_runtime(root.resolve())
    expenses = Counter()

    def acquire(case, tool):
        observed = real_tool(runtime, development[case], tool)
        expenses["physical_forwards"] += observed.get("physical_forwards", 0)
        expenses["cache_hits"] += int(observed.get("cache_hit", False))
        expenses["seconds"] += observed.get("seconds", 0.)
        return numeric_observation(tool, observed)

    k, b = main_budget(len(development))
    result = replay(development, acquire, {SECOND: 1}, profile, "boundary", (SECOND,), k, b)
    path = root / "phase4/real_strong_comparator.json"
    write_json(path, result)
    path.chmod(0o600)
    if len(result["queue"]) != k or result["spent"] != b or any(not ok for _, _, ok in result["trace"]):
        raise ValueError("Real comparator did not deliver the fixed-budget endpoint")
    print({"mode": "real_local_independent_comparator", "policy": "R1_boundary", "n": len(development),
           "k": k, "b": b, "spent": result["spent"], **expenses, "wall_seconds": perf_counter()-start,
           "api_requests": 0, "trace_checksum": digest(path.read_bytes())})


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
