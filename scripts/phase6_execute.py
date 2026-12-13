"""Run locked policies on public cases. Write private trajectories before evaluation."""
import os
import platform
import resource
from time import perf_counter

from phase6_fallback import monotone
from phase6_history import ROOT, PRIVATE, REPORT, LOCK_NAME
from phase6_prepare import fingerprint, inputs
from phase6_register import main as verify
from phase6_select import prepare, check_states
from skinguard.data import digest, load_json, write_json
from skinguard.phase4_development import main_budget
from skinguard.phase6_heads import D, M, Head
from skinguard.phase6_policy import run

RANDOM = {4, 9, 14, 22}
CURVE = {0, 3, 4, 6, 11, 17, 19}
HA = {3, 6, 11, 14, 19}
HB = {3, 6, 11, 17, 19}


def execute(f, cases, training, models, eligible, fetch, choice, lock, out):
    k, budget = main_budget(len(cases))
    heads = {n: Head(n, p) for n,p in models.items()}
    index = []

    def record(track, policy, name, percent=50, seed=None, fixed=None):
        cap = len(cases)*percent//100
        if policy in (24, 25, 26):
            cap = len(cases)*(2 if policy == 26 else 1)
        result = run(policy, heads[name], cases, eligible, fetch, k, cap,
                     (seed or 0)+1000*int(f), training, fixed)
        tag = f"{track}-{policy:02}-{name}-{percent}-{seed}.json"
        path = out / tag
        if path.exists():
            raise ValueError("Refusing to overwrite trajectory")
        write_json(path, result)
        index.append(dict(fold=f, track=track, policy=policy, name=name, percent=percent, seed=seed,
                          file=tag, sha=digest(path.read_bytes())))
        return result

    for policy in range(24):
        for seed in lock["seeds"] if policy in RANDOM else [None]:
            old = record("B", policy, "old", seed=seed)
            if policy in HB:
                for name in heads:
                    if name != "old":
                        record("B", policy, name, seed=seed)
            elif choice != "old":
                record("B", policy, choice, seed=seed)
            if policy in HA:
                for name in heads:
                    fixed = record("A", policy, name, seed=seed, fixed=old["rounds"])
                    assert [s["actions"] for s in fixed["rounds"]] == [s["actions"] for s in old["rounds"]]
                    if name == "old":
                        assert fixed["scores"] == old["scores"]
            if policy in CURVE:
                for percent in (0, 25, 75, 100):
                    record("curve", policy, choice, percent, seed)
    for policy in (24, 25, 26):
        for name in heads:
            record("full", policy, name, 100)
    for head in heads.values():
        check_states(head, cases, fetch)
    write_json(out / "index.json", index)
    return len(index)


def main():
    start = perf_counter()
    verify()
    lock = load_json(REPORT / "protocol_lock.json")
    selection = load_json(REPORT / "selection_lock.json")
    assert selection["protocol"] == digest((REPORT / "protocol_lock.json").read_bytes())
    assert selection["initial"] == fingerprint(load_json(REPORT / "selection.json"))
    assert selection["iteration"] == digest((REPORT / "iteration_01.md").read_bytes())
    folder = PRIVATE / os.getenv("P6_RUN", "run1")
    folder.mkdir(exist_ok=False, mode=0o700)
    cohort = inputs(ROOT, load_json(PRIVATE / "protocol" / LOCK_NAME))
    folds = load_json(ROOT / "phase4/nested_predictions.json")["folds"]
    bank = load_json(PRIVATE / "bank.json")
    eligible = load_json(PRIVATE / "eligible.json")
    receipt = dict(selection=fingerprint(selection), folds={}, cpu=platform.machine(),
                   cores=len(os.sched_getaffinity(0)), api=0, tokens=0, physical_forwards=0)
    for f, data in folds.items():
        out = folder / f
        out.mkdir()
        choice = selection["folds"][f]["choice"]
        labels = {c:cohort[c]["y"] for c,r in data["risk_oof"].items() if not r["base"]}
        cases, training, params = prepare(data, bank, labels)
        proof = monotone(params, cases)
        write_json(out / "heads.json", params)
        write_json(out / "public.json", cases)
        def fetch(c, t):
            if t == D:
                return data["outer_hold"][c]["second"]
            if t == M:
                return bank[c]
            raise ValueError("Unknown tool")
        n = execute(f, cases, training, params, eligible, fetch, choice, lock, out)
        receipt["folds"][f] = dict(n=n, choice=choice, monotone=proof, training=fingerprint([*training, labels]),
                                   hashes={p:digest((out/p).read_bytes()) for p in
                                           ("index.json", "heads.json", "public.json")})
        print(f, choice, n, perf_counter()-start, flush=True)
    receipt.update(seconds=perf_counter()-start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_json(folder / "seal.json", receipt)
    write_json(REPORT / (folder.name + "_seal.json"), receipt)


if __name__ == "__main__":
    main()
