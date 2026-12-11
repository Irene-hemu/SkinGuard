"""Independently recompute the locked PAD development pilot controls."""

from pathlib import Path

from skinguard.data import digest, load_json
from skinguard.runtime import SECOND, tie


def main():
    root, out = Path(".runtime"), Path("phase4")
    lock_file = out / "policies/remote_pilot_capacity_lock.json"
    lock = load_json(lock_file)
    private_file = root / "phase4/remote_capacity_pilot_comparators.json"
    private = load_json(private_file)
    public = load_json(out / "llm/remote_capacity_pilot.json")
    assert private["lock_sha256"] == public["lock_sha256"] == digest(lock_file.read_bytes())
    assert public["trace_sha256"] == digest(private_file.read_bytes())
    parent = out / "experiment_lock.json"
    assert lock["parent_experiment_sha256"] == digest(parent.read_bytes())
    prediction = load_json(root / "models/predictions.json")
    assert prediction["head_hash"] == digest((root / "models/base.joblib").read_bytes())
    initial = [r["id"] for r in prediction["cases"] if r["split"] == "policy_validation" and r["base"] == 0]
    panel = sorted(initial, key=tie)[:lock["n"]]
    assert private["case_ids"] == panel and len(set(panel)) == lock["n"]
    truth = {r["id"]:r["y"] for r in load_json(root / "data/truth/policy_validation.json") if r["id"] in panel}
    assert truth.keys() == set(panel)
    assert set(private["traces"]) == set(public["endpoints"]) == {"C2", "Strong"}
    for name, arm in private["traces"].items():
        queue, steps = arm["queue"], arm["trace"]
        assert set(queue) <= set(panel) and len(queue) == len(set(queue)) == lock["k"]
        acquired = [c for c, t, ok in steps if c in panel and t == SECOND and ok]
        assert len(steps) == len(acquired) == len(set(acquired)) == arm["spent"] == lock["b"]
        assert public["endpoints"][name]["logical_spent"] == lock["b"]
        positive = sum(truth.values())
        got = sum(truth[c] for c in queue)
        end = public["endpoints"][name]
        assert end["initial_fn"] == positive and end["captured_fn"] == got
        assert end["residual_fn"] == positive-got
        assert end["capture"] == (got/positive if positive else None)
    assert public["fn_capture_estimable"] == bool(sum(truth.values()))
    envelope = public["envelope"]
    assert envelope["charged_ceiling"] == 2 * (lock["b"]+1) + lock["remote_envelope"]["shared_retries_max"]
    assert public["remote_attempts"] == 0
    print({"n": lock["n"], "k": lock["k"], "b": lock["b"], "initial_fn": sum(truth.values()),
           "matched_control_traces": len(private["traces"]), "phase4_remote_attempts": public["remote_attempts"]})


if __name__ == "__main__":
    main()
