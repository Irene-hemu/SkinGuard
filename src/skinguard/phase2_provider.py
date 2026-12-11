"""Bounded, auditable university Chat Completions access for Phase 2."""

import asyncio
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from filelock import Timeout

from .phase3_stream import HARD_BLOCKS, SharedLimiter, http_failure, retry_after_deadline, stream_request
from .policy import CONFIGS, HOST, context, local_profiles, schema, validate_decision
from .runtime import COST
from .store import Problem, encode


BASE_PATH = "/api/v1/start"
MAX_COMPLETION_TOKENS = 384
MAX_RESPONSE_BYTES = 256 * 1024
PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES = PROJECT.parent / "api/api"
CANONICAL_LEDGER_ROOT = PROJECT / ".runtime"
CAMPAIGN_CAP = 110
CAMPAIGN_TOKEN_CAP = 7500 * CAMPAIGN_CAP
PROVIDER = "shanghaitech_genai"
REASON_CODES = {
    "NO_ADMISSIBLE_ACTION", "near_review_boundary", "additional_independent_score",
    "model_disagreement", "stability_check", "budget_insufficient", "no_new_observation",
}


def chat_url(endpoint):
    """Resolve only the configured, documented university API base."""
    url = urlsplit(endpoint)
    if (url.scheme != "https" or url.hostname != HOST or url.port not in (None, 443)
        or url.username or url.password or url.query or url.fragment):
        raise ValueError("unapproved campus endpoint")
    path = url.path.rstrip("/")
    if path == BASE_PATH:
        path += "/chat/completions"
    if path != BASE_PATH + "/chat/completions":
        raise ValueError("unapproved campus API route")
    return f"https://{HOST}{path}"


def _safe_model(value):
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._:/-]{1,100}", value):
        return value
    return None


def _round(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (float, int)) and math.isfinite(value):
        return round(value, 2)
    return None


def _decision_payload(case, run, candidates):
    """Allow only numerical, already observed fields and registered action IDs."""
    allowed_actions = [
        action for action in dict.fromkeys(candidates)
        if action in COST
        and COST[action] <= run["budget"] - run["spent"]
        and action not in case["observations"]
    ]
    visible = context(case, run, allowed_actions)
    visible["p_malignant"] = _round(visible["p_malignant"])
    visible["risk_score"] = _round(case.get("risk"))
    visible["state_revision"] = 0  # Per-request revision; do not transmit run history.
    quality_names = {
        "blur_metric": "blur", "overexposed_fraction": "over",
        "underexposed_fraction": "under", "aspect_ratio": "aspect",
    }
    quality = case.get("quality") or {}
    visible["quality"] = {
        field: _round(quality.get(source, quality.get(field)))
        for field, source in quality_names.items()
    }
    for result in visible["observed_results"]:
        result["values"] = {
            key: [_round(item) for item in value] if isinstance(value, list) else _round(value)
            for key, value in result["values"].items()
        }
    return visible


def _ephemeral_payload(visible):
    visible = dict(visible, case_id=secrets.token_hex(10), branch_id=secrets.token_hex(10))
    visible["observed_results"] = [
        dict(observation, result_id=secrets.token_hex(10))
        for observation in visible["observed_results"]
    ]
    return visible


def _public_usage(payload):
    usage = payload.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    result = {}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(field)
        result[field] = value if type(value) is int and 0 <= value < 10_000_000 else None
    if result["total_tokens"] is None and all(result[k] is not None for k in (
        "prompt_tokens", "completion_tokens"
    )):
        result["total_tokens"] = result["prompt_tokens"] + result["completion_tokens"]
    return result


class RequestLedger:
    """Charge every reservation, including unknown transport outcomes, exactly once."""

    def __init__(self, root):
        root = Path(root)
        root.mkdir(exist_ok=True, parents=True, mode=0o700)
        self.path = root / "phase2_llm.sqlite"
        try:
            os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        except FileExistsError:
            pass
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS phase2_meta(
                    name TEXT PRIMARY KEY, value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS phase2_scopes(
                    name TEXT PRIMARY KEY, request_cap INTEGER NOT NULL, token_cap INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS phase2_global_limits(
                    id INTEGER PRIMARY KEY CHECK(id=1), request_cap INTEGER, token_cap INTEGER
                );
                CREATE TABLE IF NOT EXISTS phase2_calls(
                    scope TEXT NOT NULL, fingerprint TEXT NOT NULL,
                    reserved_tokens INTEGER NOT NULL, receipt TEXT NOT NULL,
                    PRIMARY KEY(scope,fingerprint)
                );
            """)
            db.execute("INSERT OR IGNORE INTO phase2_meta VALUES ('salt',?)", (secrets.token_hex(32),))
            self.salt = bytes.fromhex(db.execute(
                "SELECT value FROM phase2_meta WHERE name='salt'"
            ).fetchone()[0])

    def connect(self):
        return sqlite3.connect(self.path, timeout=20)

    def scope_limits(self, db, scope, request_cap, token_cap):
        db.execute("INSERT OR IGNORE INTO phase2_scopes VALUES (?,?,?)", (scope, request_cap, token_cap))
        return db.execute(
            "SELECT request_cap,token_cap FROM phase2_scopes WHERE name=?", (scope,)
        ).fetchone()

    def reserve(self, scope, fingerprint, receipt, request_cap, token_cap, global_caps):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            max_requests, max_tokens = self.scope_limits(db, scope, request_cap, token_cap)
            global_limits = db.execute(
                "SELECT request_cap,token_cap FROM phase2_global_limits WHERE id=1"
            ).fetchone() or (None, None)
            global_limits = tuple(
                min(value for value in pair if value is not None) if any(v is not None for v in pair) else None
                for pair in zip(global_limits, global_caps)
            )
            if any(value is not None for value in global_limits):
                db.execute("INSERT OR REPLACE INTO phase2_global_limits VALUES (1,?,?)", global_limits)
            existing = db.execute(
                "SELECT receipt FROM phase2_calls WHERE scope=? AND fingerprint=?",
                (scope, fingerprint),
            ).fetchone()
            if existing:
                return "replay", json.loads(existing[0])
            requests, tokens = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(reserved_tokens),0) FROM phase2_calls WHERE scope=?",
                (scope,),
            ).fetchone()
            if requests >= min(max_requests, request_cap) or tokens + receipt["reserved_tokens"] > min(
                max_tokens, token_cap
            ):
                return "budget", None
            if any(value is not None for value in global_limits):
                total = db.execute(
                    "SELECT COUNT(*), COALESCE(SUM(reserved_tokens),0) FROM phase2_calls"
                ).fetchone()
                if any(limit is not None and used + charge > limit for used, charge, limit in zip(
                    total, (1, receipt["reserved_tokens"]), global_limits
                )):
                    return "budget", None
            db.execute(
                "INSERT INTO phase2_calls VALUES (?,?,?,?)",
                (scope, fingerprint, receipt["reserved_tokens"], encode(receipt)),
            )
            return "reserved", receipt

    def lookup(self, scope, fingerprint):
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT receipt FROM phase2_calls WHERE scope=? AND fingerprint=?",
                (scope, fingerprint),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def finish(self, scope, fingerprint, receipt):
        with closing(self.connect()) as db, db:
            db.execute("UPDATE phase2_calls SET receipt=? WHERE scope=? AND fingerprint=?",
                       (encode(receipt), scope, fingerprint))

    def rows(self, scope):
        with closing(self.connect()) as db:
            return [json.loads(row[0]) for row in db.execute(
                "SELECT receipt FROM phase2_calls WHERE scope=? ORDER BY rowid", (scope,)
            )]


class LivePolicy:
    """Choose exactly one registered action from a sanitized per-case context."""

    def __init__(self, root, ledger_namespace, profile_index=0, request_cap=5, token_cap=None, *,
                 authorized=False, synthetic=False, config_path=None, transport=None,
                 timeout=30.0, global_request_cap=None, global_token_cap=None, streaming=False,
                 min_interval=None, rpm_limit=None, tpm_limit=None, connect_timeout=15.0,
                 idle_timeout=60.0, total_timeout=180.0, max_rate_limit_retries=1,
                 max_schema_repair_attempts=0, include_usage=False, allow_nonstream_fallback=False,
                 pause_on_api_failure=False, on_event=None, cancelled=None, wait_for_cooldown=False):
        if authorized and transport is None:
            if Path(root).resolve() != CANONICAL_LEDGER_ROOT.resolve():
                raise Problem("NONCANONICAL_API_LEDGER","真实 API 使用唯一项目账本")
            if (not synthetic or (PROJECT / "phase2/authorized_lock.json").is_file()) and not (
                CANONICAL_LEDGER_ROOT / "phase2_llm.sqlite"
            ).is_file():
                raise Problem("API_LEDGER_REQUIRED","已授权实验的真实调用账本不可用")
            global_request_cap = min(CAMPAIGN_CAP, global_request_cap) if global_request_cap is not None else CAMPAIGN_CAP
            global_token_cap = min(CAMPAIGN_TOKEN_CAP, global_token_cap) if global_token_cap is not None else CAMPAIGN_TOKEN_CAP
        self.ledger = RequestLedger(root)
        self.scope = ledger_namespace
        self.request_cap = max(0, int(request_cap))
        self.token_cap = max(0, int(token_cap)) if token_cap is not None else self.request_cap * 7500
        self.global_caps = tuple(max(0, int(cap)) if cap is not None else None
                                 for cap in (global_request_cap, global_token_cap))
        self.authorized = authorized
        self.synthetic = synthetic
        self.profile_index = profile_index
        self.config_path = Path(config_path) if config_path is not None else DEFAULT_PROFILES
        self.transport = transport
        self.timeout = timeout
        self.streaming = bool(streaming)
        self.min_interval = max(0.0, float(min_interval if min_interval is not None else (5 if streaming else 0)))
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit
        self.connect_timeout = float(connect_timeout)
        self.idle_timeout = float(idle_timeout)
        self.total_timeout = float(total_timeout)
        self.max_rate_limit_retries = min(1, max(0, int(max_rate_limit_retries))) if self.streaming else 0
        self.max_schema_repair_attempts = min(1, max(0, int(max_schema_repair_attempts))) if self.streaming else 0
        self.include_usage = bool(include_usage)
        self.allow_nonstream_fallback = bool(allow_nonstream_fallback)
        self.pause_on_api_failure = bool(pause_on_api_failure)
        self.on_event = on_event
        self.cancelled = cancelled or (lambda: False)
        self.wait_for_cooldown = bool(wait_for_cooldown)
        self.limiter = SharedLimiter(self.ledger)
        self.system = (CONFIGS / "decision_policy_system.md").read_text(encoding="utf-8")
        self.prompt_hash = hashlib.sha256(self.system.encode("utf-8")).hexdigest()
        self.schema_hash = hashlib.sha256((CONFIGS / "policy_decision.schema.json").read_bytes()).hexdigest()

    def receipts(self):
        return self.ledger.rows(self.scope)

    def limiter_status(self):
        return self.limiter.status(rpm_limit=self.rpm_limit,tpm_limit=self.tpm_limit)

    def _emit(self, state, **fields):
        if self.on_event:
            try:
                self.on_event({"state":state, **fields})
            except Exception:
                # A failed progress listener must not strand an in-flight reservation.
                pass

    def _stub_receipt(self, status, code, **fields):
        return {"status": status, "code": code, "request_sent": False, "replayed": False,
                "profile": self.profile_index, "provider": PROVIDER, **fields}

    def _profile(self):
        profiles = local_profiles(self.config_path)
        if type(self.profile_index) is not int or not 0 <= self.profile_index < len(profiles):
            raise ValueError("missing university profile")
        profile = profiles[self.profile_index]
        endpoint, model, key = chat_url(profile.get("url", "")), _safe_model(profile.get("model")), profile.get("key")
        if self.streaming and self.transport is None and model != "deepseek-pro":
            raise ValueError("Phase 3 uses the frozen campus model")
        if not model or not key or not re.fullmatch(r"[!-~]+", key):
            raise ValueError("invalid university profile")
        return endpoint, model, key

    def _allowed(self, run, case):
        if not self.authorized or case.get("base") != 0:
            return False
        dataset = str(run.get("dataset", "pad")).lower()
        if self.synthetic:
            return run.get("mode") == "demo" and dataset in {"pad", "demo", "synthetic"}
        return run.get("mode") == "real" and dataset in {"pad", "pad-ufes-20", "pad_ufes_20"}

    def choose(self, case, run, candidates):
        """Return (action, receipt). A successful stop has action None and status ok."""
        if not self._allowed(run, case):
            return None, self._stub_receipt("blocked", "DATA_SCOPE_NOT_AUTHORIZED")
        try:
            endpoint, model, key = self._profile()
        except (OSError, UnicodeError, ValueError, IndexError):
            return None, self._stub_receipt("blocked", "INVALID_PROVIDER_CONFIG")
        try:
            visible = _decision_payload(case, run, candidates)
            if len(visible["admissible_actions"]) <= 1:
                return None, self._stub_receipt("blocked", "NO_AFFORDABLE_ACTION")
            stable_context = encode(visible)
            visible = _ephemeral_payload(visible)
            visible["remaining_budget"]["llm_requests"] = self.request_cap
            text = encode(visible)
            if len(text) > 10_000 or not schema("runtime_context").is_valid(visible):
                raise ValueError("context rejected by schema")
        except (KeyError, TypeError, ValueError, OverflowError):
            return None, self._stub_receipt("blocked", "INVALID_CONTEXT")

        phase2_identity = [model,self.profile_index,self.synthetic,self.prompt_hash,self.schema_hash,
                           run["revision"],stable_context]
        base = phase2_identity + (["phase3-sse", self.include_usage] if self.streaming else [])
        self._emit("queued")
        attempts = []
        streaming = self.streaming
        rate_retries = repair_attempts = 0
        compatibility_fallback = False
        while True:
            ordinal = len(attempts)
            key_material = encode([*base, ordinal]) if ordinal else encode(base)
            fingerprint = hmac.digest(self.ledger.salt,key_material.encode("utf-8"),"sha256").hex()
            previous = self.ledger.lookup(self.scope,fingerprint)
            if previous:
                receipt = dict(previous,replayed=True,request_sent=False)
            else:
                receipt = self._attempt(endpoint,model,key,text,visible,fingerprint,streaming,repair_attempts)
            if receipt.get("receipt_id"):
                attempts.append(receipt)
            if receipt["status"] == "ok":
                return self._result(receipt, attempts)
            if receipt["code"] == "API_RATE_LIMIT" and rate_retries < self.max_rate_limit_retries:
                rate_retries += 1
                if not self.wait_for_cooldown and not receipt["replayed"]:
                    status = "deferred" if self.pause_on_api_failure else "fallback"
                    return self._result(dict(receipt,status=status), attempts)
                continue
            if receipt["code"] == "INVALID_DECISION" and repair_attempts < self.max_schema_repair_attempts:
                repair_attempts += 1
                if receipt["replayed"] or self.wait_for_cooldown:
                    continue
            if receipt["code"] == "STREAM_UNSUPPORTED" and self.allow_nonstream_fallback and not compatibility_fallback:
                streaming = False
                compatibility_fallback = True
                if receipt["replayed"] or self.wait_for_cooldown:
                    continue
            if receipt["code"] in HARD_BLOCKS:
                receipt = dict(receipt,status="blocked")
            elif self.pause_on_api_failure and receipt["status"] == "fallback":
                receipt = dict(receipt,status="paused")
            return self._result(receipt, attempts)

    def _result(self, receipt, attempts):
        state_by_status = {"ok":"committed", "deferred":"cooling_down", "paused":"paused",
                           "blocked":"failed", "fallback":"fallback", "budget_exhausted":"failed"}
        count = sum(bool(row.get("request_sent")) for row in attempts)
        token_rows = [row.get("total_tokens") for row in attempts if row.get("request_sent")]
        result = dict(receipt, attempt_count=len(attempts), actual_requests=count,
                      request_sent=bool(count), attempt_receipts=attempts,
                      total_tokens=sum(token_rows) if token_rows and all(t is not None for t in token_rows)
                      else receipt.get("total_tokens") if not token_rows else None)
        self._emit(state_by_status.get(receipt["status"],"failed"), code=receipt["code"],
                   next_allowed_at=receipt.get("next_allowed_at"), actual_requests=count,
                   receipt_id=receipt.get("receipt_id"))
        action = receipt.get("action")
        return (action if receipt["status"] == "ok" and action != "stop" else None), result

    def _attempt(self, endpoint,model,key,text,visible,fingerprint,streaming,repair_attempts):
        system = self.system
        if repair_attempts:
            system += "\n\n格式修复请求。严格输出一个完整 JSON 对象，禁止 Markdown 包装或解释。"
        reserve_tokens = len((system+text).encode("utf-8"))+256+MAX_COMPLETION_TOKENS
        while True:
            if self.cancelled():
                return self._stub_receipt("paused","API_CANCELLED")
            try:
                # Legacy synchronous callers already use worker threads. Streaming callers schedule their own resume.
                with self.limiter.transport_lock.acquire(timeout=0 if self.streaming else self.timeout):
                    readiness = self.limiter.status(rpm_limit=self.rpm_limit,tpm_limit=self.tpm_limit,
                                                     reserve_tokens=reserve_tokens)
                    if readiness["hard_block"]:
                        return self._stub_receipt("blocked",readiness["hard_block"])
                    remaining_wait = readiness["next_allowed_at"]-time.time()
                    if remaining_wait <= 0:
                        return self._send(endpoint,model,key,text,visible,fingerprint,streaming,system,reserve_tokens)
                    receipt = self._stub_receipt("deferred","API_COOLING_DOWN",
                                                 next_allowed_at=readiness["next_allowed_at"])
            except Timeout:
                remaining_wait = .25
                receipt = self._stub_receipt("deferred","API_QUEUE_BUSY")
            if not self.wait_for_cooldown:
                return receipt
            self._emit("cooling_down",code=receipt["code"],next_allowed_at=receipt.get("next_allowed_at"))
            time.sleep(min(1.0,max(.05,remaining_wait)))

    def _send(self, endpoint,model,key,text,visible,fingerprint,streaming,system,reserve_tokens):
        reserved = self._stub_receipt(
            "fallback","OUTCOME_UNKNOWN",receipt_id=secrets.token_hex(16),
            action=None,request_sent=True,reserved_tokens=reserve_tokens,model_requested=model,
            model_actual=None,prompt_sha256=self.prompt_hash,schema_sha256=self.schema_hash,
            prompt_tokens=None,completion_tokens=None,total_tokens=None,cost=None,http_status=None,
            elapsed_ms=None,provider_receipt=None,stream=streaming,stream_complete=False,events_seen=0,
            time_to_first_token_ms=None, content_type=None, retry_after_at=None,
        )
        decision, prior = self.ledger.reserve(
            self.scope,fingerprint,reserved,self.request_cap,self.token_cap,self.global_caps
        )
        if decision == "budget":
            return self._stub_receipt("budget_exhausted","LLM_QUOTA_EXHAUSTED")
        if decision == "replay":
            return dict(prior,replayed=True,request_sent=False)
        self.limiter.start(reserved["receipt_id"],reserve_tokens,self.total_timeout if streaming else self.timeout)
        payload = {
            "model":model,"temperature":0,"max_tokens":MAX_COMPLETION_TOKENS,
            "messages":[{"role":"system","content":system},{"role":"user","content":text}],"stream":streaming,
        }
        if streaming and self.include_usage:
            payload["stream_options"] = {"include_usage":True}
        before = time.monotonic()
        if streaming:
            content, metadata = asyncio.run(stream_request(
                endpoint,key,payload,reserved,connect_timeout=self.connect_timeout,idle_timeout=self.idle_timeout,
                total_timeout=self.total_timeout,transport=self.transport,cancelled=self.cancelled,emit=self._emit,
            ))
            self._record_metadata(metadata, key, reserved)
            if content is not None:
                self._validate_content(content, visible, reserved)
        else:
            self._request(endpoint,key,payload,visible,reserved)
        if self.cancelled():
            reserved.update(status="fallback",code="API_CANCELLED",action=None)
        reserved["elapsed_ms"] = round((time.monotonic()-before)*1000)
        reserved["next_allowed_at"] = self.limiter.finish(
            reserved["code"],self.min_interval,reserved["retry_after_at"],
        )
        self.ledger.finish(self.scope,fingerprint,reserved)
        return reserved

    @staticmethod
    def _record_metadata(parsed, key, reserved):
        reserved.update(_public_usage(parsed))
        actual_model = _safe_model(parsed.get("model"))
        if actual_model != key and not (actual_model and actual_model.startswith(("sk-", "eyJ"))):
            reserved["model_actual"] = actual_model
        upstream_id = parsed.get("id")
        if isinstance(upstream_id,str) and len(upstream_id)<=256:
            reserved["provider_receipt"] = hashlib.sha256(upstream_id.encode("utf-8")).hexdigest()[:20]

    def _validate_content(self, content, visible, reserved):
        self._emit("validating",receipt_id=reserved["receipt_id"],events_seen=reserved["events_seen"])
        try:
            if reserved["total_tokens"] is not None and reserved["total_tokens"] > reserved["reserved_tokens"]:
                reserved["code"] = "PROVIDER_TOKEN_BOUND_EXCEEDED"
                return
            validated = validate_decision(content,visible)
            reason = validated["reason_code"]
            known = [observation["result_id"] for observation in visible["observed_results"]]
            references = [known.index(ref) for ref in validated["evidence_ids"]]
            reserved.update(status="ok",code="VALIDATED",action=validated["action_id"],
                            reason_code=reason if reason in REASON_CODES else "PROVIDER_ACTION",
                            observed_evidence_ordinal=references)
        except (KeyError,TypeError,IndexError,AttributeError,ValueError,UnicodeError):
            reserved["code"] = "INVALID_DECISION"

    def _request(self, endpoint, key, payload, visible, reserved):
        try:
            timeout = httpx.Timeout(self.timeout, connect=min(self.timeout, 7.0))
            with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False,
                              transport=self.transport) as client, client.stream(
                "POST", endpoint, headers={"Authorization": f"Bearer {key}"}, json=payload
            ) as response:
                reserved["http_status"] = response.status_code
                if response.status_code != 200:
                    reserved["retry_after_at"] = retry_after_deadline(response.headers.get("Retry-After"),time.time())
                    reserved["code"] = http_failure(response.status_code)
                    try:
                        raw = next(response.iter_bytes(chunk_size=8192),b"")
                        error = json.loads(raw)
                    except (httpx.RequestError,TypeError,ValueError,UnicodeError):
                        error = None
                    reserved["code"] = http_failure(response.status_code,error)
                    return reserved
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_RESPONSE_BYTES:
                        raise ValueError("response exceeds bounded envelope")
            parsed = json.loads(body)
            if not isinstance(parsed, dict):
                raise ValueError("response is not an object")
            self._record_metadata(parsed,key,reserved)
            self._validate_content(parsed["choices"][0]["message"]["content"],visible,reserved)
        except httpx.RequestError:
            reserved["code"] = "API_TRANSPORT_OUTCOME_UNKNOWN"
        except (KeyError, TypeError, IndexError, AttributeError, ValueError, UnicodeError):
            reserved["code"] = "INVALID_DECISION"
        return reserved
