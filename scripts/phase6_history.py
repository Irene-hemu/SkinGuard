"""Replay only expanded PAD development, preserving legacy files."""
import shutil
from pathlib import Path

from phase4_nested_compare import run_nested, LOCK_NAME
from skinguard.data import digest, load_json, resolve_report, write_json
from skinguard.phase4_development import DEV_ROLES

ROOT = Path(".runtime")
PRIVATE = ROOT / "phase6_p0"
REPORT = resolve_report(Path("reports/phase6_p0"), Path("phase6/P0"))


def replay_nested():
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    out = PRIVATE / "protocol"
    hashes = {}
    for name in (LOCK_NAME, "state.json", "dev_splits/nested_manifest.json", "tool_value/nested_bank.json"):
        source = Path("phase4") / name
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out / name)
        hashes[name] = digest(source.read_bytes())
    for name in (["phase4/nested_predictions.json", "phase4/nested_monet.json"]
                 + [f"data/truth/{role}.json" for role in DEV_ROLES]):
        (PRIVATE / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, PRIVATE / name)
        hashes[name] = digest((ROOT / name).read_bytes())
    expected = load_json(Path("phase4/results/nested_evidence.json"))["trace_sha256"]
    if digest((ROOT / "phase4/nested_trajectories.json").read_bytes()) != expected:
        raise ValueError("Legacy trace changed")
    lock = {"inputs": hashes, "expected": expected, "float_atol": 1e-10,
            "random_seeds": list(range(20261213, 20261233))}
    path = REPORT / "history_lock.json"
    if path.exists() and load_json(path) != lock:
        raise ValueError("History lock mismatch")
    write_json(path, lock)
    run_nested(PRIVATE, out)
    print("Trace SHA256", digest((PRIVATE / "phase4/nested_trajectories.json").read_bytes()), expected)


def replay_windows():
    from phase4_diverse_transfer import replay_window
    from phase4_value import profiles, csv_rows
    from phase5_mechanism import PANELS, retrieve, run_fold, SECOND, MONET, order, main_budget

    source = PRIVATE / "phase4"
    folds = load_json(source / "nested_predictions.json")["folds"]
    vectors = load_json(source / "nested_monet.json")
    cohort = {r["id"]: r for role in DEV_ROLES
              for r in load_json(PRIVATE / f"data/truth/{role}.json")}
    schema = ROOT / "phase4/bank_full.json"
    assert digest(schema.read_bytes()) == load_json(Path("phase5/lock.json"))["bank"]
    columns = [r["concept_id"] for r in next(iter(load_json(schema).values()))[MONET]["concepts"]]
    features = {e["feature"] for panel in PANELS for e in retrieve(panel)}
    sets = {"matched": [i for i, c in enumerate(columns) if c in features],
            "remaining": [i for i, c in enumerate(columns) if c not in features],
            "all": list(range(len(columns))), "empty": [], "threshold": []}
    parent = load_json(Path("phase4/policies/diverse_window.json"))
    runs = load_json(source / "nested_trajectories.json")
    for fold, data in folds.items():
        held = data["outer_hold"]
        train = {c: r for c, r in data["risk_oof"].items() if not r["base"]}
        bank = {c: {SECOND: r["second"], MONET: vectors[c]} for c, r in train.items()}
        labels = {c: cohort[c]["y"] for c in train}
        model = profiles()["R3"].fit(train, bank, labels)
        test = {c: {key: r[key] for key in ("p", "logit")} for c, r in held.items() if not r["base"]}

        def acquire(c, tool):
            return held[c]["second"] if tool == SECOND else vectors[c]

        extra = run_fold(train, bank, labels, data["inner_fold_by_id"], test, acquire, sets)
        for size in (6, 12):
            extra[f"pool{size}"] = replay_window(held, vectors, model, parent | {"pool": size})
        for run in extra.values():
            seen = {c: {} for c in test}
            for c, tool, ok in run["trace"]:
                if ok:
                    seen[c][tool] = acquire(c, tool)
            run["scores"] = {c: model.predict(r, [seen[c]])[0] for c, r in test.items()}
        runs[fold].update(extra)
    path = PRIVATE / "history.json"
    write_json(path, runs)
    runs = load_json(path)
    for private, public in [("phase4/diverse_transfer", "phase4/results/diverse_transfer"),
                            ("phase5/mechanism", "phase5/mechanism")]:
        old = ROOT / (private + ".json")
        assert digest(old.read_bytes()) == load_json(Path(public + ".json"))["trace"]
        original = load_json(old)
        for f, group in original.get("expanded", original).items():
            for name, run in group.items():
                for key in ("queue", "trace"):
                    assert runs[f][name][key] == run[key], (f, name, key)
    rows, captured = [], {}
    for f, group in runs.items():
        truth = {c: cohort[c]["y"] for c, r in folds[f]["outer_hold"].items() if not r["base"]}
        k, b = main_budget(len(truth))
        captured[f] = {}
        for name, run in group.items():
            queue, trace = run["queue"], run["trace"]
            assert order(run["scores"])[:k] == queue
            hits = [c for c in queue if truth[c]]
            captured[f][name] = hits
            rows.append(dict(fold=f, policy=name, n=len(truth), fn=sum(truth.values()), k=k, b=b,
                             hits=len(hits), actions=len(trace), failures=sum(not a[2] for a in trace),
                             d=sum(a[1] == SECOND for a in trace), m=sum(a[1] == MONET for a in trace)))
    write_json(PRIVATE / "captures.json", captured)
    csv_rows(REPORT / "P0_HISTORICAL_REPLAY.csv", rows)
    print({name: sum(len(v[name]) for v in captured.values()) for name in runs["0"]})


if __name__ == "__main__":
    replay_nested()
    replay_windows()
