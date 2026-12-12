"""Explicitly authorized GPT gateway. Single canonical ledger and mandatory proxy."""
from contextlib import closing
from pathlib import Path
import time
from urllib.parse import urlsplit

import httpx

from .data import digest
from .phase2_provider import CANONICAL_LEDGER_ROOT, LivePolicy, local_profiles
from .phase4_remote import TRANSIENT
from .phase4_window import PROXY, validate_plan
from .store import encode


def validate(content, view):
    text = content.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    plan = validate_plan(text,view)
    if len({a[0] for a in plan["actions"]}) != len(plan["actions"]):
        raise ValueError("Follow-up must wait for feedback")
    return plan


class GPTStream(LivePolicy):
    def __init__(self, lock, opened):
        super().__init__(CANONICAL_LEDGER_ROOT,lock["scope"],authorized=True,streaming=True,
                         request_cap=18,min_interval=10,rpm_limit=6,tpm_limit=45000,
                         total_timeout=120,idle_timeout=75)
        self.deadline = opened+1800
        self.system = Path("phase5/system.txt").read_text()
        self.prompt_hash = digest(self.system.encode())
        self.schema_hash = digest(Path(__file__).read_bytes())
        self.include_usage = True

    def _profile(self):
        for index,p in enumerate(local_profiles(self.config_path)):
            url = urlsplit(p.get("url",""))
            if (url.scheme == "https" and url.netloc == "api.opentech.top" and url.path in ("","/","/v1","/v1/")
                    and not url.query and not url.fragment and p.get("model") == "gpt-6-luna" and p.get("key")):
                self.profile_index = index
                return "https://api.opentech.top/v1/chat/completions",p["model"],p["key"]
        raise ValueError("Missing authorized profile")

    def _stub_receipt(self,status,code,**fields):
        return super()._stub_receipt(status,code,**fields) | {"provider":"api.opentech.top"}

    def _send(self,endpoint,model,key,text,visible,fingerprint,streaming,system,reserve_tokens):
        # The gateway counts additional prompt overhead. Recheck the full reservation
        # while holding the inherited shared transport lock.
        ready = self.limiter.status(rpm_limit=self.rpm_limit,tpm_limit=self.tpm_limit,reserve_tokens=7500)
        if ready["hard_block"] or reserve_tokens > 7500:
            raise RuntimeError(ready["hard_block"] or "TOKEN_LIMIT")
        if ready["next_allowed_at"] > time.time():
            return self._stub_receipt("deferred","API_COOLING_DOWN")
        return super()._send(endpoint,model,key,text,visible,fingerprint,streaming,system,7500)

    def reconcile_overage(self,fingerprint,prior):
        tokens = prior["total_tokens"]
        if type(tokens) is not int or tokens > 7500:
            raise RuntimeError("TOKEN_LIMIT")
        with closing(self.ledger.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE phase2_calls SET reserved_tokens=MAX(reserved_tokens,?) WHERE scope=? AND fingerprint=?",
                       (tokens,self.scope,fingerprint))
            db.execute("UPDATE phase3_transport_starts SET tokens=MAX(tokens,?) WHERE receipt_id=?",
                       (tokens,prior["receipt_id"]))

    def _validate_content(self,content,visible,reserved):
        if (reserved.get("total_tokens") or 0) > reserved["reserved_tokens"]:
            reserved["code"] = "PROVIDER_TOKEN_BOUND_EXCEEDED"
            return
        try:
            plan = validate(content,visible)
        except (TypeError,ValueError,RecursionError):
            reserved["code"] = "INVALID_DECISION"
            return
        reserved.update(status="ok",code="VALIDATED",action=plan)

    def decide(self,arm,index,view,binding,live):
        text = encode(view)
        attempt = 0
        retry_at = 0
        while True:
            fingerprint = digest(encode([binding,arm,index,text,attempt]).encode())
            prior = self.ledger.lookup(self.scope,fingerprint)
            if prior:
                if prior["code"] == "VALIDATED" and prior["stream_complete"] and prior["status"] == "ok":
                    return validate(encode(prior["action"]),view)
                if prior["code"] == "PROVIDER_TOKEN_BOUND_EXCEEDED":
                    self.reconcile_overage(fingerprint,prior)
                elif prior["code"] not in TRANSIENT | {"INVALID_DECISION","STREAM_TRUNCATED","API_HTTP_ERROR"}:
                    raise RuntimeError(prior["code"])
                attempt += 1
                retry_at = max(prior.get("retry_after_at") or 0,prior.get("next_allowed_at") or 0)
                continue
            if not live:
                raise RuntimeError("NO_RECEIPT")
            status = self.limiter_status()
            if status["hard_block"]:
                raise RuntimeError(status["hard_block"])
            left = min(18-len(self.receipts()),status["global_remaining"])
            needed = 7-index + (7 if arm == "GPT_retrieval" else 0)
            if left < needed or attempt > 4:
                raise RuntimeError("REQUEST_RESERVE")
            ready = max(status["next_allowed_at"],retry_at,time.time())
            if ready+120 > self.deadline:
                raise RuntimeError("TIME_LIMIT")
            if ready > time.time():
                time.sleep(min(10,max(.1,ready-time.time())))
                continue
            endpoint,model,key = self._profile()
            self.transport = httpx.AsyncHTTPTransport(proxy=PROXY,trust_env=False,retries=0)
            receipt = self._attempt(endpoint,model,key,text,view,fingerprint,True,0)
            print(arm,index+1,receipt.get("http_status"),receipt["code"],flush=True)
            if receipt["status"] == "deferred":
                time.sleep(1)
            elif not receipt.get("receipt_id"):
                raise RuntimeError(receipt["code"])
