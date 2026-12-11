"""Recount the locked expanded development outcomes from private sealed queues."""
import csv
import json
from collections import Counter
from pathlib import Path

from skinguard.data import digest, load_json
from skinguard.phase4_development import DEV_ROLES, main_budget, verify_roles


def main():
    root = Path(".runtime")
    public = Path("phase4")
    private = root / "phase4"
    lock_path = public / "policies/nested_development_lock.json"
    lock = load_json(lock_path)
    lock_sha = digest(lock_path.read_bytes())
    proof = load_json(public / "dev_splits/nested_manifest.json")
    evidence = load_json(public / "results/nested_evidence.json")
    assert proof["lock_sha256"] == evidence["lock_sha256"] == lock_sha
    paths = [private / f"nested_{name}.json" for name in ("predictions", "monet", "trajectories")]
    for path, expected in zip(paths, [proof["predictions_sha256"], evidence["bank"]["bank_sha256"],
                                     evidence["trace_sha256"]], strict=True):
        assert digest(path.read_bytes()) == expected
    prediction = load_json(paths[0])["folds"]
    raw_observations = load_json(paths[1])
    traces = load_json(paths[2])
    labels = {r["id"]: r for role in DEV_ROLES for r in load_json(root / "data/truth" / f"{role}.json")}
    assert len(labels) == lock["expected_n"]
    assert set(prediction) == set(traces) == set(map(str, range(lock["outer_folds"])))
    verify_roles({f: [labels[id_] for id_ in fold["outer_hold"]] for f, fold in prediction.items()})
    seen = set()
    total_fn, total_k, total_b = 0, 0, 0
    captures, consumption, attempts = Counter(), Counter(), Counter()
    for f, fold in prediction.items():
        hold = fold["outer_hold"]
        train = fold["risk_oof"]
        assert len(hold) + len(train) == len(labels)
        verify_roles({"outer": [labels[c] for c in hold], "inner": [labels[c] for c in train]})
        inner = fold["inner_fold_by_id"]
        assert inner.keys() == train.keys()
        verify_roles({str(i): [labels[c] for c, p in inner.items() if p == i] for i in set(inner.values())})
        seen.update(hold)
        neg = {case for case, row in hold.items() if row["base"] == 0}
        fn = {case for case in neg if labels[case]["y"]}
        k, b = main_budget(len(neg))
        total_fn += len(fn)
        total_k += k
        total_b += b
        assert set(traces[f]) == set(lock["deployable_policies"])
        for name, run in traces[f].items():
            queue = run["queue"]
            assert len(queue) == len(set(queue)) == k and set(queue) <= neg and set(run["scores"]) == neg
            if k:
                assert min(run["scores"][c] for c in queue) >= max(run["scores"][c] for c in neg.difference(queue))
            trace = run["trace"]
            assert len({(c, tool) for c, tool, _ in trace}) == len(trace)
            assert all(c in neg and tool in lock["costs"] for c, tool, _ in trace)
            assert all(ok == (raw_observations[c] is not None) for c, tool, ok in trace if tool == "run_monet")
            spend = sum(lock["costs"][tool] for _, tool, _ in trace)
            assert spend == run["spent"] <= b
            captures[name] += len(fn & set(queue))
            consumption[name] += spend
            attempts[name] += 1
    assert set(labels) == seen
    with (public / "results/main_comparison.csv").open() as f:
        report = {row["policy"]: row for row in csv.DictReader(f)}
    for name, observed in captures.items():
        row = report[name]
        assert int(row["captured_fn"]) == observed and int(row["initial_fn"]) == total_fn
        assert int(row["logical_forwards"]) == consumption[name]
        assert int(row["k"]) == total_k and int(row["budget"]) == total_b
    print(json.dumps({"status": "verified", "development_cases": len(seen), "initial_fn": total_fn,
                      "k": total_k, "b": total_b, "trajectories": sum(attempts.values()),
                      "captures": dict(captures), "lock_sha256": lock_sha}))


if __name__ == "__main__":
    main()
