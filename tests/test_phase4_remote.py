"""Controlled-clock checks; no network requests or project ledger writes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from skinguard.phase4_remote import RemoteWindow, read_campaign_budget
from skinguard.phase2_provider import RequestLedger


class RemoteWindowTests(unittest.TestCase):
    def setUp(self):
        self.window = RemoteWindow(opened_at=100, wait_seconds=1800, attempt_seconds=60,
                                   max_attempts=3, max_rate_limit_retries=1)
        self.available = dict(now=200, next_allowed_at=0, remaining=3, hard_block=None)

    def test_disconnect_defers_and_preserves_ordinal_when_resumed(self):
        history = [{"code": "API_TRANSPORT_OUTCOME_UNKNOWN", "receipt_id": "r1"}]
        wait = self.window.next(history, **(self.available | {"next_allowed_at": 225}))
        self.assertEqual((wait.status, wait.ordinal, wait.resume_at), ("wait", 1, 225))
        resumed = self.window.next(history, **(self.available | {"now": 225}))
        self.assertEqual((resumed.status, resumed.ordinal), ("send", 1))

    def test_validated_receipt_at_deadline_is_recovered_without_sending(self):
        history = [{"code": "VALIDATED", "receipt_id": "r1", "status": "ok",
                    "stream_complete": True}]
        result = self.window.next(history, **(self.available | {"now": 1900, "remaining": 0}))
        self.assertEqual((result.status, result.ordinal), ("commit", 0))

    def test_retry_after_at_end_does_not_start_request_without_timeout_room(self):
        history = [{"code": "API_RATE_LIMIT", "receipt_id": "r1", "retry_after_at": 1850}]
        result = self.window.next(history, **self.available)
        self.assertEqual((result.status, result.reason), ("paused", "WINDOW_TOO_SHORT"))

    def test_second_rate_limit_stops_and_new_endpoint_is_not_implicitly_available(self):
        history = [{"code": "API_RATE_LIMIT", "receipt_id": rid} for rid in ("r1", "r2")]
        result = self.window.next(history, **self.available)
        self.assertEqual((result.status, result.reason), ("paused", "RATE_RETRIES_EXHAUSTED"))

    def test_uncertain_reservation_remains_charged_and_never_commits(self):
        result = self.window.next([{"code": "OUTCOME_UNKNOWN", "receipt_id": "r1"}],
                                  **(self.available | {"remaining": 0}))
        self.assertEqual((result.status, result.reason), ("blocked", "CAMPAIGN_BUDGET"))

    def test_incomplete_json_cannot_commit_or_trigger_fallback(self):
        history = [{"code": "VALIDATED", "receipt_id": "r1", "status": "ok",
                    "stream_complete": False}]
        result = self.window.next(history, **self.available)
        self.assertEqual((result.status, result.reason), ("blocked", "UNVERIFIED_RECEIPT"))

    def test_read_only_campaign_budget_includes_reserved_attempts(self):
        with TemporaryDirectory() as root:
            ledger = RequestLedger(Path(root))
            ledger.reserve("prior", "opaque", {"reserved_tokens": 7}, 1, 20, (110, 200))
            self.assertEqual(read_campaign_budget(ledger.path), {"request_cap": 110, "charged": 1,
                                                                 "remaining": 109, "tokens_reserved": 7,
                                                                 "token_cap": 200})


if __name__ == "__main__":
    unittest.main()
