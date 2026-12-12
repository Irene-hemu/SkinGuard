"""PAD development-only, numeric SSE planner using the canonical reservation system."""
import json
import time
from pathlib import Path

import httpx

from .data import digest
from .phase2_provider import CANONICAL_LEDGER_ROOT, LivePolicy
from .phase3_monet import MONET
from .phase4_remote import RemoteWindow
from .phase4_value import order
from .runtime import SECOND
from .store import encode

TOOLS = {SECOND: "D", MONET: "M"}
PROXY = "http://127.0.0.1:27898"


def candidates(cases, scores, session, k, remaining):
    ranked = order(scores)
    cutoff = scores[ranked[k-1]]
    slots, actions = [], {}
    for case in sorted(ranked, key=lambda c: abs(scores[c] - cutoff)):
        _, seen = session.visible(case)
        available = [tool for tool in TOOLS if tool not in seen]
        if not available:
            continue
        slot = len(slots) + 1
        row = {"slot": slot, "base": round(float(cases[case]["p"]), 2),
               "risk": round(float(scores[case]), 2), "tools": [TOOLS[t] for t in available]}
        if seen.get(SECOND) is not None:
            row["dino"] = round(float(seen[SECOND][0]), 2)
        slots.append(row)
        for tool in available:
            actions[f"{slot}{TOOLS[tool]}"] = (case, tool)
        if slot == 6:
            break
    view = {"slots": slots, "remaining": remaining, "count": min(remaining, 6, len(actions)),
            "cutoff": round(float(cutoff), 2)}
    return view, actions


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON fields")
    return result


def validate_plan(content, view):
    plan = json.loads(content, object_pairs_hook=unique_fields)
    if not isinstance(plan, dict) or set(plan) != {"actions", "reason", "stop"}:
        raise ValueError("Invalid plan keys")
    legal = {f"{r['slot']}{tool}" for r in view["slots"] for tool in r["tools"]}
    actions = plan["actions"]
    if (not isinstance(actions, list) or any(not isinstance(a, str) or a not in legal for a in actions)
            or len(actions) != len(set(actions)) or len(actions) > view["count"]
            or plan["stop"] is not (len(actions) < view["count"])
            or plan["reason"] not in ("boundary", "disagreement", "complementary", "exhausted")):
        raise ValueError("Invalid window action or stop")
    return plan


class NumericStream(LivePolicy):
    def __init__(self, lock, opened):
        super().__init__(CANONICAL_LEDGER_ROOT, lock["scope"], authorized=True, streaming=True,
                         request_cap=9, min_interval=10, rpm_limit=6, tpm_limit=45000,
                         total_timeout=90, idle_timeout=60)
        self.system = Path("phase4/policies/e1_system.txt").read_text()
        self.prompt_hash = digest(self.system.encode())
        self.schema_hash = digest(Path(__file__).read_bytes())
        self.window = RemoteWindow(opened, 1800, 90, 4, 3)

    def _validate_content(self, content, visible, reserved):
        try:
            plan = validate_plan(content, visible)
        except (ValueError, TypeError, RecursionError):
            reserved["code"] = "INVALID_DECISION"
            return
        if (reserved.get("total_tokens") or 0) > reserved["reserved_tokens"]:
            reserved["code"] = "PROVIDER_TOKEN_BOUND_EXCEEDED"
            return
        if reserved.get("model_actual") not in (None, "deepseek-pro"):
            reserved["code"] = "MODEL_MISMATCH"
            return
        reserved.update(status="ok", code="VALIDATED", action=plan)

    def decide(self, view, index, binding):
        text = encode(view)
        history = []
        while True:
            fingerprint = digest(encode([binding, index, text, len(history)]).encode())
            prior = self.ledger.lookup(self.scope, fingerprint)
            if prior:
                history.append(prior)
                if prior["code"] != "VALIDATED":
                    continue
            status = self.limiter_status()
            remaining = min(status["global_remaining"] - 16, 9 - len(self.receipts()))
            step = self.window.next(history, now=time.time(), next_allowed_at=status["next_allowed_at"],
                                    remaining=remaining, hard_block=status["hard_block"])
            if step.status == "commit":
                return validate_plan(encode(history[-1]["action"]), view)
            if step.status == "wait":
                time.sleep(min(10, max(.1, step.resume_at - time.time())))
                continue
            if step.status != "send" or remaining < 6-index:
                raise RuntimeError(step.reason if step.status != "send" else "RETRY_RESERVE")
            self.transport = None
            endpoint, model, key = self._profile()
            self.transport = httpx.AsyncHTTPTransport(proxy=PROXY, trust_env=False, retries=0)
            receipt = self._attempt(endpoint, model, key, text, view, fingerprint, True, 0)
            print("round", index+1, receipt["code"], flush=True)
            if receipt["status"] == "deferred":
                time.sleep(1)
            elif not receipt.get("receipt_id"):
                raise RuntimeError(receipt["code"])
