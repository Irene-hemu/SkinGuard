"""Read-only reconciliation of the public E1 receipt with the single private ledger."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from skinguard.data import digest, load_json
from skinguard.phase4_remote import read_campaign_budget
from skinguard.phase4_window import validate_plan
from skinguard.store import encode


def verify():
    root = Path(".runtime")
    ledger = root / "phase2_llm.sqlite"
    lock = load_json(Path("phase4/policies/e1_window.json"))
    public = load_json(Path("phase4/llm/e1_live.json"))
    control = load_json(Path("phase4/llm/e1_controls.json"))
    trace = root / "phase4/e1_live.json"
    assert public["trace"] == digest(trace.read_bytes())
    private = load_json(trace)
    assert public["binding"] == control["binding"] == private["binding"]
    for name in ("R1", "C2", "E0"):
        assert control[name] == public[name]
    with closing(sqlite3.connect(ledger.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT fingerprint,receipt FROM phase2_calls WHERE scope=? ORDER BY rowid",
                          (lock["scope"],)).fetchall()
    assert len(rows) == public["requests"] == len(public["receipts"]) <= 9
    budget = read_campaign_budget(ledger)
    assert budget["charged"] <= budget["request_cap"] == 110
    completed = []
    ordinal = 0
    for (fingerprint, raw), summary in zip(rows, public["receipts"], strict=True):
        receipt = json.loads(raw)
        assert receipt["stream"] and receipt["request_sent"]
        assert receipt["model_requested"] == lock["model"]
        assert all(receipt.get(k) == v for k,v in summary.items())
        if receipt["code"] == "VALIDATED":
            assert receipt["stream_complete"] and receipt["status"] == "ok" and receipt["events_seen"]
            completed.append((fingerprint, ordinal, receipt["action"]))
            ordinal = 0
        else:
            assert receipt["action"] is None
            ordinal += 1
    if public["status"] == "complete":
        run = private["traces"]["E1"]
        assert run["windows"] and len(completed) == len(run["windows"])
        for i, ((fingerprint, attempt, plan), window) in enumerate(zip(completed, run["windows"], strict=True)):
            assert fingerprint == digest(encode([public["binding"], i, encode(window["view"]), attempt]).encode())
            assert validate_plan(encode(plan), window["view"]) == window["decision"]
            assert len(plan["actions"]) == len(window["chosen"])
        actions = [tuple(action) for w in run["windows"] for action in w["chosen"]]
        assert len(set(actions)) == len(actions) == run["spent"] <= lock["b"]
        assert run["spent"] == lock["b"] or run["windows"][-1]["decision"]["stop"]
        assert len(set(run["queue"])) == lock["k"]
        truth = {r["id"]: r["y"] for r in load_json(root / "data/truth/policy_validation.json")}
        assert sum(truth[c] for c in run["queue"]) == public["E1"]["captured_fn"]
    else:
        assert public["status"] == "incomplete" and public["failure"]
        assert "E1" not in public and "E1" not in private["traces"]
    print({"state": public["status"], "attempts": len(rows), "complete_decisions": len(completed),
           "ledger": budget, "scope_tokens_reserved": sum(r["reserved_tokens"] for r in public["receipts"])})


if __name__ == "__main__":
    verify()
