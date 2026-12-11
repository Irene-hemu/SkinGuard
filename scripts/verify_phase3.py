"""Independently check Phase 3 local seals, study budgets and the live audit totals."""

from collections import Counter
from pathlib import Path
import json
import sqlite3

from skinguard.data import digest, load_json
from skinguard.runtime import COST, queues
from skinguard.store import encode


ROOT = Path(".runtime")
OUT = Path("phase3")


def seal_review(run):
    hash_ = run["seal_hash"]
    assert run["sealed"] and hash_ == digest(encode({k: v for k, v in run.items() if k != "seal_hash"}).encode())
    assert run["spent"] <= run["budget"]
    attempted = [action for case in run["cases"] for action in case["observations"]]
    assert run["spent"] == sum(COST[action] for action in attempted)


def main():
    lock_file = OUT / "experiment_lock.json"
    lock_hash = digest(lock_file.read_bytes())
    lock = load_json(lock_file)
    for name, expected in lock["input_sha256"].items():
        assert digest(Path(name).read_bytes()) == expected, name
    grid = load_json(OUT / "results/h3_local.json")
    arms = [row for part in grid["h3"].values() for row in part] + grid["references"] + [grid["h2_matched"]]
    rows = {row["seal_hash"]: row for row in arms}
    directory = ROOT / "phase3/sealed/internal_test" / lock_hash
    traces = list(directory.glob("*.json"))
    records = [load_json(path) for path in traces]
    assert len(rows) == len(records) == 197
    assert all(record["config_hash"] == lock_hash for record in records)
    expected = {record["run"]["seal_hash"] for record in records}
    assert set(rows) == expected
    for record in records:
        seal_review(record["run"])
    truth = {row["id"]: row["y"] for row in load_json(ROOT / "data/truth/internal_test.json")}
    for record in records:
        run = record["run"]
        row = rows[run["seal_hash"]]
        assert run["k"] == row["k"] and run["spent"] == row["spent"]
        assert sum(truth[case["id"]] for case in queues(run)["reviews"]) == row["captured_fn"]
        assert sum(truth[case["id"]] for case in run["cases"] if case["base"] == 0) == row["initial_fn"] == 15
    h2_lock = OUT / "llm/stream_lock.json"
    remote = load_json(h2_lock)
    assert remote["parent_local_lock"] == lock_hash
    for name, expected in remote["input_sha256"].items():
        assert digest(Path(name).read_bytes()) == expected, name
    h2 = load_json(OUT / "results/h2_stream.json")
    assert h2["phase3_lock_sha256"] == digest(h2_lock.read_bytes())
    db_path = ROOT / "phase2_llm.sqlite"
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        total = db.execute("SELECT COUNT(*) FROM phase2_calls").fetchone()[0]
        receipts = [json.loads(row[0]) for row in db.execute(
            "SELECT receipt FROM phase2_calls WHERE scope=?", (remote["namespace"],))]
    assert len(receipts) == h2["counts"]["requests_reserved_and_attempted"] <= remote["max_attempts"]
    assert sum(r["status"] == "ok" for r in receipts) == h2["counts"]["valid_actual_responses"]
    assert total <= remote["global_cap"]
    assert h2["no_fallback"]
    h2_run = load_json(ROOT / "phase3/live_h2" / h2["phase3_lock_sha256"] / "checkpoint.json")
    if h2["status"] == "completed":
        seal_review(h2_run)
    else:
        assert not h2_run["sealed"] and "live" not in h2
    h5 = load_json(OUT / "results/h5_development.json")
    assert h5["arms"]["RAG"]["logical_visual_cost"] == h5["arms"]["no_RAG"]["logical_visual_cost"]
    assert h5["private_trace_sha256"] == digest(
        (ROOT / "phase3/medical_development/paired_examples.json").read_bytes())
    print(encode({"local_test_trajectories": len(records), "requests_charged": total,
                  "h2_codes": dict(Counter(r["code"] for r in receipts)),
                  "h2_actions": sum(bool(r.get("action")) and r["action"] != "stop" for r in receipts
                                    if r["status"] == "ok"),
                  "local_pair_cases": h5["local_cases"]}))


if __name__ == "__main__":
    main()
