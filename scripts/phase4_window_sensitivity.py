"""Measure endpoint sensitivity to the planner with twenty registered random controls."""
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean

from phase4_e1 import run
from phase4_value import profiles
from skinguard.data import digest, load_json, write_json
from skinguard.phase4_value import numeric_observation
from skinguard.phase4_window import TOOLS
from skinguard.vision import real_cases


class RandomControl:
    def __init__(self, seed):
        self.rng = Random(seed)

    def decide(self, view, index, binding):
        legal = [str(row["slot"])+tool for row in view["slots"] for tool in row["tools"]]
        return {"actions": self.rng.sample(legal, view["count"]), "stop": False, "reason": "random_control"}


def equivalent_rows(view):
    groups = {}
    for row in view["slots"]:
        key = (row["base"], row["risk"], row.get("dino"), tuple(row["tools"]))
        groups.setdefault(key, []).append(row["slot"])
    return list(groups.values())


class WithinTieControl(RandomControl):
    def __init__(self, seed):
        super().__init__(seed)
        self.permutation = Random(f"within-tie-{seed}")

    def decide(self, view, index, binding):
        plan = super().decide(view, index, binding)
        lookup = {}
        for group in equivalent_rows(view):
            shuffled = self.permutation.sample(group, len(group))
            lookup.update(zip(group, shuffled))
        plan["actions"] = [str(lookup[int(a[0])])+a[1] for a in plan["actions"]]
        return plan


def main():
    root, out = Path(".runtime"), Path("phase4")
    spec = out / "policies/window_sensitivity.json"
    binding = load_json(spec)["parent_binding"]
    lock = load_json(out / "policies/e1_window.json")
    seeds = load_json(out / "experiment_lock.json")["random_seeds"]
    reference = root / "phase4/e1_controls.json"
    receipt = load_json(out / "llm/e1_controls.json")
    if receipt["binding"] != binding or receipt["trace"] != digest(reference.read_bytes()):
        raise ValueError("Reference mismatch")
    bank = root / "phase4/bank_full.json"
    if digest(bank.read_bytes()) != load_json(out / "policies/window_diagnostic.json")["bank_sha256"]:
        raise ValueError("Wrong development bank")
    raw = load_json(bank)
    fit, dev = [{r["id"]: r for r in real_cases(root, split) if r["base"] == 0}
                for split in ("riskfit", "policy_validation")]
    labels = {r["id"]: r["y"] for r in load_json(root / "data/truth/riskfit.json") if r["id"] in fit}

    def acquire(case, tool):
        return numeric_observation(tool, raw[case][tool])

    training = {c: {t: acquire(c, t) for t in TOOLS} for c in fit}
    profile = profiles()["R3"].fit(fit, training, labels)
    baseline = run(dev, profile, acquire, lock, binding)
    if baseline["queue"] != load_json(reference)["traces"]["E0"]["queue"]:
        raise ValueError("E0 drift")
    private = root / "phase4/window_sensitivity.json"
    traces = [run(dev, profile, acquire, lock, binding, RandomControl(seed)) for seed in seeds]
    if any(t["spent"] != lock["b"] or len(set(t["queue"])) != lock["k"] for t in traces):
        raise ValueError("Unmatched budgets")
    write_json(private, traces)
    private.chmod(0o600)
    alias_spec = out / "policies/alias_diagnostic.json"
    if load_json(alias_spec)["parent_binding"] != binding:
        raise ValueError("Wrong matched controls")
    paired = [run(dev, profile, acquire, lock, binding, WithinTieControl(seed)) for seed in seeds]
    alias_path = root / "phase4/alias_diagnostic.json"
    write_json(alias_path, paired)
    alias_path.chmod(0o600)
    truth = {r["id"]: r["y"] for r in load_json(root / "data/truth/policy_validation.json") if r["id"] in dev}
    if truth.keys() != dev.keys():
        raise ValueError("Missing truth")
    fn = {c for c in truth if truth[c]}
    ref = set(baseline["queue"])
    queues = [set(t["queue"]) for t in load_json(private)]
    counts = [len(q & fn) for q in queues]
    summary = {"lock": digest(spec.read_bytes()), "trace": digest(private.read_bytes()),
               "seeds": len(seeds), "initial_fn": len(fn), "e0": len(ref & fn),
               "captured_histogram": dict(Counter(counts)), "mean_captured": mean(counts),
               "mean_new_fn": mean(len((q-ref) & fn) for q in queues),
               "mean_lost_fn": mean(len((ref-q) & fn) for q in queues),
               "mean_queue_replacements": mean(len(q-ref) for q in queues),
               "same_fn_set": sum(q & fn == ref & fn for q in queues),
               "logical_forwards": sum(t["spent"] for t in traces), "physical_forwards": 0,
               "remote_calls": 0}
    write_json(out / "llm/window_sensitivity.json", summary)
    print(summary)
    other = [set(t["queue"]) for t in load_json(alias_path)]
    gaps = [len(b & fn)-len(a & fn) for a, b in zip(queues, other, strict=True)]
    groups = [equivalent_rows(w["view"]) for w in baseline["windows"]]
    audit = {"lock": digest(alias_spec.read_bytes()), "trace": digest(alias_path.read_bytes()),
             "seeds": len(seeds), "e0_distinct_rows": [len(g) for g in groups],
             "e0_slots_in_ties": sum(len(v) for g in groups for v in g if len(v)>1),
             "e0_slots": sum(len(v) for g in groups for v in g),
             "capture_count_change_histogram": dict(Counter(gaps)),
             "changed_queue": sum(a != b for a,b in zip(queues, other, strict=True)),
             "changed_fn_set": sum(a & fn != b & fn for a,b in zip(queues, other, strict=True)),
             "additional_logical_forwards": sum(t["spent"] for t in paired),
             "physical_forwards": 0, "remote_calls": 0}
    write_json(out / "llm/alias_diagnostic.json", audit)
    print(audit)


if __name__ == "__main__":
    main()
