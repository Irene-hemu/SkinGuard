"""Pure-remote recovery scheduling and read-only campaign preflight."""

from contextlib import closing
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import sqlite3


TRANSIENT = frozenset({
    "API_RATE_LIMIT", "API_TRANSPORT_OUTCOME_UNKNOWN", "API_STREAM_IDLE_TIMEOUT_USAGE_UNKNOWN",
    "API_TOTAL_TIMEOUT_USAGE_UNKNOWN", "OUTCOME_UNKNOWN",
})


def read_campaign_budget(path):
    """Count reservations, including provider outcomes whose usage is unknown."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        row = conn.execute("""
            SELECT request_cap, token_cap, COUNT(c.fingerprint),
                   COALESCE(SUM(c.reserved_tokens), 0)
            FROM phase2_global_limits AS limits
            LEFT JOIN phase2_calls AS c ON 1=1
            WHERE limits.id=1 GROUP BY limits.id
        """).fetchone()
    if row is None or row[0] is None:
        raise ValueError("Campaign request cap is missing")
    cap, token_cap, charged, tokens = row
    return {"request_cap": cap, "charged": charged, "remaining": max(0, cap-charged),
            "tokens_reserved": tokens, "token_cap": token_cap}


@dataclass(frozen=True)
class RemoteStep:
    status: str
    reason: str
    ordinal: int
    resume_at: float | None = None


@dataclass(frozen=True)
class RemoteWindow:
    """Calculate the next transition from a fixed start and charged ledger receipts.

    The caller retains the same lock, decision ID and reservation namespace and
    atomically rechecks the shared limiter and campaign caps before dispatch.
    """
    opened_at: float
    wait_seconds: float
    attempt_seconds: float
    max_attempts: int
    max_rate_limit_retries: int

    def __post_init__(self):
        if (not all(isfinite(t) for t in (self.opened_at, self.wait_seconds, self.attempt_seconds))
                or not 0 < self.attempt_seconds <= self.wait_seconds <= 1800
                or type(self.max_attempts) is not int or self.max_attempts < 1
                or type(self.max_rate_limit_retries) is not int
                or not 0 <= self.max_rate_limit_retries < self.max_attempts):
            raise ValueError("Invalid locked remote window")

    def next(self, receipts, *, now, next_allowed_at, remaining, hard_block):
        ordinal = len(receipts)
        ids = [r.get("receipt_id") for r in receipts]
        if len(set(ids)) != ordinal or any(not rid for rid in ids):
            raise ValueError("Charged receipts must have distinct reservation IDs")
        if not isfinite(now) or now < self.opened_at or not isfinite(next_allowed_at):
            raise ValueError("Invalid remote scheduler clock")
        for i, prior in enumerate(receipts):
            code = prior["code"]
            if code == "VALIDATED":
                if i != ordinal-1 or prior.get("status") != "ok" or prior.get("stream_complete") is not True:
                    return RemoteStep("blocked", "UNVERIFIED_RECEIPT", i)
                return RemoteStep("commit", code, i)
            if code not in TRANSIENT:
                return RemoteStep("blocked", code, i)
        if hard_block:
            return RemoteStep("blocked", hard_block, ordinal)
        if remaining is None or remaining <= 0:
            return RemoteStep("blocked", "CAMPAIGN_BUDGET", ordinal)
        if ordinal >= self.max_attempts:
            return RemoteStep("paused", "ATTEMPTS_EXHAUSTED", ordinal)
        limits = sum(r["code"] == "API_RATE_LIMIT" for r in receipts)
        if limits > self.max_rate_limit_retries:
            return RemoteStep("paused", "RATE_RETRIES_EXHAUSTED", ordinal)
        retry_at = max((r.get("retry_after_at") or 0 for r in receipts), default=0)
        ready = max(now, next_allowed_at, retry_at)
        if ready + self.attempt_seconds > self.opened_at + self.wait_seconds:
            return RemoteStep("paused", "WINDOW_TOO_SHORT", ordinal)
        if ready > now:
            return RemoteStep("wait", "REMOTE_COOLDOWN", ordinal, ready)
        return RemoteStep("send", "READY", ordinal)
