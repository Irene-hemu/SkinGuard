"""Iteration 1. Check monotonicity and eligibility of the original calibration."""
from phase6_history import PRIVATE, REPORT, ROOT, LOCK_NAME
from phase6_prepare import fingerprint, inputs
from phase6_select import TRACKS, select
from skinguard.data import load_json, write_json, digest
from skinguard.phase4_value import order
from skinguard.phase6_heads import Head


def monotone(params, cases):
    old = Head("old", params["old"])
    raw = {c:r["p"] for c,r in cases.items()}
    calibrated = {c:old.score(r, {}) for c,r in cases.items()}
    if params["old"][""]["beta"][0] <= 0 or order(raw) != order(calibrated):
        raise ValueError("Recalibration changes pool order")
    return dict(n=len(cases), ranking=fingerprint(order(raw)), slope=params["old"][""]["beta"][0],
                raw=fingerprint(raw), calibrated=fingerprint(calibrated))


def main():
    initial = load_json(REPORT / "selection.json")
    cohort = inputs(ROOT, load_json(PRIVATE / "protocol" / LOCK_NAME))
    plans = load_json(PRIVATE / "inner.json")
    results = {}
    for f, first in initial.items():
        paths, valid, proofs = [], {}, []
        for i in range(4):
            key = f"{f}-{i}"
            path = PRIVATE / "selection" / (key + ".json")
            paths.append(path)
            saved = load_json(path)
            data = plans[key]
            valid.update({c: cohort[c] for c in data["outer_hold"]})
            cases = {c:r for c,r in data["outer_hold"].items() if not r["base"]}
            proof = monotone(saved["params"], cases)
            assert saved["params"]["ref"] == {k:v for k,v in saved["params"]["old"].items() if k}
            for track in TRACKS[:2]:
                for name in ("ref", "old"):
                    a = saved["results"][name][track]
                    assert [s["actions"] for s in a["rounds"]] == [
                        s["actions"] for s in saved["results"]["old"]["B"+track[1:]]["rounds"]]
            proofs.append(proof)
        assert select(paths, valid) == first
        old = first["summary"]["old"]
        ref = first["summary"]["ref"]
        deltas = {t:{k:old["tracks"][t][k]-ref["tracks"][t][k] for k in ("hits","ap","brier")}
                  for t in TRACKS}
        choice = first["selected"]
        if choice is None and old["excluded"] == ["diagnostic"] and not any(
                old["tracks"][t]["alarms"] for t in TRACKS):
            choice = "old"
        results[f] = dict(choice=choice, monotonicity=proofs, old_minus_ref=deltas)
        print(f, choice, deltas)
    lock = dict(folds=results, initial=fingerprint(initial),
                iteration=digest((REPORT / "iteration_01.md").read_bytes()),
                protocol=digest((REPORT / "protocol_lock.json").read_bytes()))
    path = REPORT / "selection_lock.json"
    if path.exists() and load_json(path) != lock:
        raise ValueError("Selection lock changed")
    write_json(path, lock)


if __name__ == "__main__":
    main()
