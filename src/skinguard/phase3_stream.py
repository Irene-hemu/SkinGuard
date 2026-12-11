"""Strict chat SSE decoding and shared transport pacing on the existing request ledger."""

import asyncio
import json
import math
import secrets
import time
from contextlib import closing
from email.utils import parsedate_to_datetime

import httpx
from filelock import FileLock


HARD_BLOCKS = {"API_HARD_QUOTA", "API_AUTH_ERROR"}
HARD_QUOTA_CODES = {"insufficient_quota", "billing_hard_limit_reached", "quota_exhausted",
                    "quota_exceeded", "hard_quota"}
RATE_LIMIT_CODES = {"rate_limit_exceeded", "rate_limit", "too_many_requests"}
MAX_STREAM_BYTES = 256 * 1024
MAX_ACTION_CHARS = 4000


def retry_after_deadline(header, now):
    if not header:
        return None
    try:
        delay = float(header)
        return now + delay if math.isfinite(delay) and delay >= 0 else None
    except ValueError:
        try:
            date = parsedate_to_datetime(header)
            return max(now, date.timestamp()) if date.tzinfo else None
        except (TypeError, ValueError, OverflowError):
            return None


def http_failure(status, payload=None):
    error = payload.get("error") if isinstance(payload, dict) else None
    error = error if isinstance(error, dict) else {}
    recognized = {str(error.get(k, "")).lower() for k in ("code", "type")}
    if recognized & HARD_QUOTA_CODES:
        return "API_HARD_QUOTA"
    if recognized & RATE_LIMIT_CODES:
        return "API_RATE_LIMIT"
    return {
        401: "API_AUTH_ERROR", 403: "API_AUTH_ERROR", 402: "API_HARD_QUOTA",
        404: "API_ROUTE_OR_MODEL", 429: "API_RATE_LIMIT",
    }.get(status, "API_HTTP_ERROR")


class SharedLimiter:
    """Use one process lock for the network and durable state for pacing after restart."""

    def __init__(self, ledger):
        self.ledger = ledger
        self.transport_lock = FileLock(str(ledger.path.with_suffix(".transport.lock")))
        with closing(ledger.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS phase3_transport_state (
                    id INTEGER PRIMARY KEY CHECK(id=1), next_allowed REAL NOT NULL DEFAULT 0,
                    active_until REAL NOT NULL DEFAULT 0, failure_streak INTEGER NOT NULL DEFAULT 0,
                    hard_block TEXT
                );
                INSERT OR IGNORE INTO phase3_transport_state(id) VALUES (1);
                CREATE TABLE IF NOT EXISTS phase3_transport_starts (
                    receipt_id TEXT PRIMARY KEY, started REAL NOT NULL, tokens INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS phase3_start_time ON phase3_transport_starts(started);
            """)

    def status(self, *, rpm_limit=None, tpm_limit=None, reserve_tokens=0):
        now = time.time()
        with closing(self.ledger.connect()) as db:
            next_allowed, active_until, failures, block = db.execute(
                "SELECT next_allowed,active_until,failure_streak,hard_block FROM phase3_transport_state WHERE id=1"
            ).fetchone()
            starts = db.execute(
                "SELECT started,tokens FROM phase3_transport_starts WHERE started>? ORDER BY started",
                (now - 60,),
            ).fetchall()
            quota_rows = db.execute("SELECT COUNT(*),COALESCE(SUM(reserved_tokens),0) FROM phase2_calls").fetchone()
            caps = db.execute("SELECT request_cap,token_cap FROM phase2_global_limits WHERE id=1").fetchone()
        used_tokens = sum(tokens for _, tokens in starts)
        if rpm_limit is not None and len(starts) >= rpm_limit:
            if rpm_limit > 0:
                next_allowed = max(next_allowed, starts[len(starts) - rpm_limit][0] + 60)
            else:
                block = block or "API_RPM_LIMIT_ZERO"
        if tpm_limit is not None:
            if reserve_tokens > tpm_limit:
                block = block or "API_TPM_LIMIT_REQUEST"
            else:
                excess = used_tokens + reserve_tokens - tpm_limit
                for previous, tokens in starts:
                    if excess <= 0:
                        break
                    next_allowed = max(next_allowed, previous + 60)
                    excess -= tokens
        return {
            "next_allowed_at": max(next_allowed, active_until), "in_flight": int(active_until > now),
            "failure_streak": failures, "hard_block": block, "rpm_used": len(starts), "tpm_reserved": used_tokens,
            "global_used": quota_rows[0], "global_tokens_reserved": quota_rows[1],
            "global_cap": caps[0] if caps else None,
            "global_remaining": max(0, caps[0]-quota_rows[0]) if caps and caps[0] is not None else None,
        }

    def start(self, receipt_id, tokens, local_deadline_s):
        now = time.time()
        with closing(self.ledger.connect()) as db, db:
            db.execute("INSERT INTO phase3_transport_starts VALUES (?,?,?)", (receipt_id, now, tokens))
            db.execute("UPDATE phase3_transport_state SET active_until=? WHERE id=1", (now+local_deadline_s,))

    def finish(self, code, min_interval, retry_deadline=None):
        now = time.time()
        with closing(self.ledger.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            previous, failures = db.execute(
                "SELECT next_allowed,failure_streak FROM phase3_transport_state WHERE id=1"
            ).fetchone()
            failures = 0 if code == "VALIDATED" else failures + 1
            deadline = max(previous, now + min_interval)
            if code == "API_RATE_LIMIT" and retry_deadline is not None:
                deadline = max(deadline, retry_deadline)
            elif code == "API_RATE_LIMIT" or failures >= 2 and code not in HARD_BLOCKS:
                backoff = min(120, 10 * 2 ** min(failures-1, 4))
                jitter = secrets.randbelow(250) / 100
                deadline = max(deadline, now + min(120, backoff + jitter))
            db.execute(
                "UPDATE phase3_transport_state SET active_until=0,next_allowed=?,failure_streak=?,"
                "hard_block=COALESCE(hard_block,?) WHERE id=1",
                (deadline, failures, code if code in HARD_BLOCKS else None),
            )
        return deadline


class StreamRejected(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


class SSEAccumulator:
    """Handle SSE frames in bytes so fragmented UTF-8 never reaches JSON decoding."""

    def __init__(self):
        self.pending = bytearray()
        self.frame_data = []
        self.frame_type = None
        self.events = 0
        self.bytes_seen = 0
        self.content = []
        self.content_length = 0
        self.done = False
        self.stopped = False
        self.metadata = {}

    def feed(self, chunk):
        self.bytes_seen += len(chunk)
        if self.bytes_seen > MAX_STREAM_BYTES:
            raise StreamRejected("STREAM_ENVELOPE_TOO_LARGE")
        self.pending.extend(chunk)
        while b"\n" in self.pending:
            line, _, remaining = self.pending.partition(b"\n")
            self.pending = remaining
            line = line.rstrip(b"\r")
            if not line:
                if self.frame_data:
                    self._dispatch()
                self.frame_type = None
            elif line.startswith(b"data:"):
                value = line[5:]
                self.frame_data.append(bytes(value[1:] if value.startswith(b" ") else value))
            elif line.startswith(b"event:"):
                self.frame_type = line[6:].strip()
            if self.done:
                break

    def _dispatch(self):
        raw = b"\n".join(self.frame_data)
        self.frame_data.clear()
        if not raw.strip():
            return
        if raw.strip() == b"[DONE]":
            self.done = True
            return
        self.events += 1
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise StreamRejected("STREAM_INVALID_EVENT")
        if obj.get("error") or self.frame_type == b"error":
            raise StreamRejected(http_failure(0,obj) if obj.get("error") else "STREAM_PROVIDER_ERROR")
        for key in ("id", "model", "usage"):
            if obj.get(key) is not None:
                self.metadata[key] = obj[key]
        choices = obj.get("choices") or []
        if not isinstance(choices, list) or len(choices) > 1:
            raise StreamRejected("STREAM_INVALID_EVENT")
        if not choices:
            return
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("index", 0) != 0:
            raise StreamRejected("STREAM_INVALID_EVENT")
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict):
            raise StreamRejected("STREAM_INVALID_EVENT")
        text = delta.get("content")
        if text:
            if not isinstance(text, str) or self.stopped:
                raise StreamRejected("STREAM_INVALID_EVENT")
            self.content_length += len(text)
            if self.content_length > MAX_ACTION_CHARS:
                raise StreamRejected("STREAM_ACTION_TOO_LARGE")
            self.content.append(text)
        finish = choice.get("finish_reason")
        if finish:
            if finish != "stop":
                raise StreamRejected("STREAM_UNSAFE_FINISH")
            self.stopped = True

    def decision(self):
        if not self.done or not self.stopped or not self.content:
            raise StreamRejected("STREAM_TRUNCATED")
        return "".join(self.content)


async def _read_error(response):
    body = bytearray()
    async for chunk in response.aiter_bytes():
        if len(body)+len(chunk) > 8192:
            return None
        body.extend(chunk)
    try:
        return json.loads(body)
    except (ValueError, UnicodeError):
        return None


async def _receive_stream(endpoint, key, payload, receipt, parser, *, timeout, transport, cancelled, emit):
    started = time.monotonic()
    async with httpx.AsyncClient(timeout=timeout, trust_env=False, follow_redirects=False,
                                 transport=transport) as client, client.stream(
        "POST", endpoint, headers={"Authorization":f"Bearer {key}","Accept":"text/event-stream"}, json=payload
    ) as response:
        receipt["http_status"] = response.status_code
        receipt["retry_after_at"] = retry_after_deadline(response.headers.get("Retry-After"), time.time())
        content_type = response.headers.get("Content-Type","").partition(";")[0].strip().lower()
        receipt["content_type"] = content_type if content_type in {
            "text/event-stream", "application/json", "text/plain", "text/html"
        } else None
        if response.status_code != 200:
            receipt["code"] = http_failure(response.status_code)
            try:
                failure_body = await _read_error(response)
            except httpx.RequestError:
                failure_body = None
            receipt["code"] = http_failure(response.status_code,failure_body)
            return None
        if content_type != "text/event-stream":
            receipt["code"] = "STREAM_UNSUPPORTED"
            return None
        emit("streaming", events_seen=0)
        last_events = 0
        async for chunk in response.aiter_bytes():
            if cancelled():
                raise StreamRejected("API_CANCELLED")
            parser.feed(chunk)
            if parser.content and receipt["time_to_first_token_ms"] is None:
                receipt["time_to_first_token_ms"] = round((time.monotonic()-started)*1000)
                emit("streaming", events_seen=parser.events,
                     time_to_first_token_ms=receipt["time_to_first_token_ms"])
                last_events = parser.events
            elif parser.events>=last_events+5:
                emit("streaming", events_seen=parser.events)
                last_events = parser.events
            if parser.done:
                break
        if cancelled():
            raise StreamRejected("API_CANCELLED")
        decision = parser.decision()
        receipt["stream_complete"] = True
        return decision


async def stream_request(endpoint, key, payload, receipt, *, connect_timeout, idle_timeout, total_timeout,
                         transport, cancelled, emit):
    parser = SSEAccumulator()
    timeout = httpx.Timeout(idle_timeout, connect=connect_timeout)
    task = asyncio.create_task(_receive_stream(
        endpoint, key, payload, receipt, parser, timeout=timeout, transport=transport,
        cancelled=cancelled, emit=emit,
    ))
    expires = time.monotonic() + total_timeout
    try:
        while not task.done():
            if cancelled():
                raise StreamRejected("API_CANCELLED")
            wait = min(.2, expires-time.monotonic())
            if wait<=0:
                raise StreamRejected("API_TOTAL_TIMEOUT_USAGE_UNKNOWN")
            await asyncio.wait((task,), timeout=wait)
        decision = task.result()
    except StreamRejected as exc:
        if receipt["code"] not in HARD_BLOCKS | {"API_RATE_LIMIT"} or exc.code == "API_CANCELLED":
            receipt["code"] = exc.code
        decision = None
    except httpx.ReadTimeout:
        if receipt["code"] not in HARD_BLOCKS | {"API_RATE_LIMIT"}:
            receipt["code"] = "API_STREAM_IDLE_TIMEOUT_USAGE_UNKNOWN"
        decision = None
    except httpx.RequestError:
        receipt["code"] = "API_TRANSPORT_OUTCOME_UNKNOWN"
        decision = None
    except (TypeError, ValueError, UnicodeError):
        receipt["code"] = "STREAM_INVALID_EVENT"
        decision = None
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    receipt["events_seen"] = parser.events
    return decision, parser.metadata
