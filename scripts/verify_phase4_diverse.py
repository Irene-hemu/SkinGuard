"""Reproduce the delayed plan trajectory from charged SSE receipts without network access."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phase4_diverse import experiment
from skinguard.data import digest, load_json, write_json
from skinguard.phase4_remote import read_campaign_budget
from skinguard.phase4_window import validate_plan
from skinguard.store import encode


class Interrupted(Exception):
    pass


class RecordedPlanner:
    def __init__(self, records):
        self.records = records
        self.used = 0
        self.plans = []
        self.feedback_confirmed = 0

    def decide(self, view, index, binding):
        for attempt in range(2):
            if self.used == len(self.records):
                raise Interrupted
            fingerprint, receipt = self.records[self.used]
            self.used += 1
            assert fingerprint == digest(encode([binding,index,encode(view),attempt]).encode())
            self.feedback_confirmed = index
            if receipt["code"] == "VALIDATED":
                assert receipt["status"] == "ok" and receipt["stream_complete"] and receipt["events_seen"]
                decision = validate_plan(encode(receipt["action"]), view)
                self.plans.append(decision["actions"])
                return decision
            assert receipt["action"] is None
        raise Interrupted


def main(prefix):
    root, out = Path(".runtime"), Path("phase4")
    lock = load_json(out / "policies/diverse_window.json")
    report = None if prefix else load_json(out / "llm/diverse_live.json")
    ledger = root / "phase2_llm.sqlite"
    start = load_json(root / "phase4/e1_start.json")["opened"]
    with closing(sqlite3.connect(ledger.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        records = [(fingerprint,json.loads(raw)) for fingerprint,raw in db.execute(
            "SELECT fingerprint,receipt FROM phase2_calls WHERE scope=? ORDER BY rowid", (lock["scope"],))]
        times = dict(db.execute("SELECT receipt_id,started FROM phase3_transport_starts"))
    assert len(records) <= 7
    if report:
        assert report["runner_sha256"] == digest(Path("scripts/phase4_diverse_live.py").read_bytes())
        assert report["binding"] == load_json(out / "llm/diverse_control.json")["binding"]
        assert len(records) == report["requests"] == len(report["receipts"])
    elapsed, previous = [], None
    for index, (_,row) in enumerate(records):
        if report:
            assert all(row.get(k) == v for k,v in report["receipts"][index].items())
        assert row["stream"] and row["request_sent"] and row["model_requested"] == "deepseek-pro"
        offset = times[row["receipt_id"]]-start
        assert 900 <= offset <= 1800
        if previous:
            assert offset >= elapsed[-1]+10
            assert times[row["receipt_id"]] >= previous["next_allowed_at"]
            if previous["code"] != "VALIDATED":
                assert offset >= 1500
        previous = row
        elapsed.append(offset)
    planner = RecordedPlanner(records)
    try:
        with TemporaryDirectory() as directory:
            def compare_trace(path, replay):
                assert path == root / "phase4/diverse_live.json"
                candidate = Path(directory) / "replay.json"
                write_json(candidate, replay)
                assert candidate.read_bytes() == path.read_bytes()

            with patch("phase4_diverse.write_json", compare_trace):
                endpoint = experiment(planner)
    except Interrupted:
        if report:
            assert report["status"] == "incomplete" and "endpoint" not in report
    else:
        assert report and report["status"] == "complete" and endpoint == report["endpoint"]
        planner.feedback_confirmed = len(planner.plans)
    assert planner.used == len(records)
    verified = planner.plans[:planner.feedback_confirmed]
    summary = {"status": report["status"] if report else "prefix", "charged": len(records),
               "start_offsets": elapsed, "ledger": read_campaign_budget(ledger),
               "validated_plans": len(planner.plans), "feedback_confirmed_plans": len(verified),
               "logical_checks_confirmed": sum(map(len, verified)),
               "tools": dict(Counter(a[-1] for actions in verified for a in actions)),
               "cases_per_window": [len({a[0] for a in actions}) for actions in verified],
               "reserved_tokens": sum(row["reserved_tokens"] for _,row in records)}
    if report:
        write_json(out / "llm/diverse_verification.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--prefix", action="store_true")
    main(parser.parse_args().prefix)
