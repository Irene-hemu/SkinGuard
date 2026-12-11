"""A closed synthetic fixture for end-to-end global SSE and evidence validation."""

import hashlib
import hmac
import json
from pathlib import Path

from .phase2_provider import LivePolicy
from .phase3_medrag import MedRAG
from .runtime import COST, SECOND, STABILITY, demo_cases
from .store import encode


PROMPT = (
    "This is a synthetic software acceptance fixture with two invented skin photograph records. "
    "Choose one allowed case/tool pair that best helps inspect the current observed evidence. "
    "Evidence IDs refer to general literature and contribute no patient finding. "
    "Return only JSON, without Markdown. For execute, use exactly action='execute', candidate_id, "
    "case_token, tool_id, evidence_ids (an array of 0 to 3 IDs from the selected candidate), "
    "and reason_code (second_model_check or stability_check). Use only candidates supplied. "
    "If stopping, return exactly {\u0022action\u0022:\u0022stop\u0022}."
)


def validate_global_choice(text, candidates):
    action = json.loads(text)
    if action == {"action": "stop"}:
        return action
    fields = {"action", "candidate_id", "case_token", "tool_id", "evidence_ids", "reason_code"}
    if not isinstance(action, dict) or action.keys() != fields or action["action"] != "execute":
        raise ValueError("invalid action fields")
    token = action["candidate_id"]
    candidate = candidates.get(token) if isinstance(token, str) else None
    if candidate is None or any(action[key] != candidate[key] for key in ("case_token", "tool_id")):
        raise ValueError("candidate is stale or mismatched")
    references = action["evidence_ids"]
    if (not isinstance(references, list) or len(references) > 3
            or any(not isinstance(ref, str) or ref not in candidate["evidence_ids"] for ref in references)):
        raise ValueError("reference is unavailable")
    reason = "second_model_check" if action["tool_id"] == SECOND else "stability_check"
    if action["reason_code"] != reason:
        raise ValueError("unknown reason")
    return action


class SyntheticGlobalPolicy(LivePolicy):
    """Accept only the fixed generated fixture, with no route for a real case."""

    def __init__(self, root, *, config_path=None, transport=None):
        super().__init__(root, "phase3-synthetic-global-evidence-v1", request_cap=1, authorized=True,
                         synthetic=True, streaming=True, config_path=config_path, transport=transport)
        self.system = PROMPT
        self.prompt_hash = hashlib.sha256(PROMPT.encode()).hexdigest()
        self.schema_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def _validate_content(self, content, visible, receipt):
        candidates = {item["candidate_id"]: item for item in visible["candidates"]}
        self._emit("validating", receipt_id=receipt["receipt_id"])
        try:
            if receipt.get("total_tokens") is not None and receipt["total_tokens"] > receipt["reserved_tokens"]:
                raise ValueError("usage exceeded reserved budget")
            result = validate_global_choice(content, candidates)
        except (ValueError, TypeError, KeyError):
            receipt["code"] = "INVALID_DECISION"
            return
        receipt.update(status="ok", code="VALIDATED",
                       action=result.get("candidate_id", "stop"),
                       cited_evidence_count=len(result.get("evidence_ids", [])),
                       reason_code=result.get("reason_code"))

    def choose(self, *args, **kwargs):
        raise TypeError("Synthetic global policy accepts only choose_fixture()")

    def choose_fixture(self):
        from .worker import demo_tool
        corpus = MedRAG().retrieve("irregular_border")
        if corpus["status"] != "ok":
            raise RuntimeError("local official retrieval unavailable")
        evidence = corpus["evidence"][:3]
        public = [{"evidence_id": f"ev_{i + 1}", "kind": "general clinical reference",
                   "applicability": item["applicability"]} for i, item in enumerate(evidence)]
        pair = [
            {"candidate_id": "c_01", "case_token": "demo_a", "tool_id": SECOND,
             "base_score": .24, "simulated_concept": "irregular_border",
             "evidence_ids": [item["evidence_id"] for item in public]},
            {"candidate_id": "c_02", "case_token": "demo_a", "tool_id": STABILITY,
             "base_score": .24, "simulated_concept": "irregular_border",
             "evidence_ids": [item["evidence_id"] for item in public]},
            {"candidate_id": "c_03", "case_token": "demo_b", "tool_id": SECOND,
             "base_score": .41, "simulated_concept": None, "evidence_ids": []},
        ]
        visible = {"synthetic": True, "visual_budget": 3, "evidence": public, "candidates": pair}
        endpoint, model, key = self._profile()
        if model != "deepseek-pro":
            raise ValueError("unexpected fixture model")
        text = encode(visible)
        identity = encode([model, self.system, visible, corpus["query_id"]])
        fingerprint = hmac.digest(self.ledger.salt, identity.encode(), "sha256").hex()
        receipt = self.ledger.lookup(self.scope, fingerprint)
        if receipt is None:
            receipt = self._attempt(endpoint, model, key, text, visible, fingerprint, True, 0)
        selected = next((item for item in pair if item["candidate_id"] == receipt.get("action")), None)
        tool_record = None
        if receipt["status"] == "ok" and selected:
            case = demo_cases()[1 if selected["case_token"] == "demo_a" else 2]
            case["p"] = selected["base_score"]
            tool_record = demo_tool(case, selected["tool_id"]) | {
                "case_token": selected["case_token"], "tool": selected["tool_id"],
                "logical_cost": COST[selected["tool_id"]], "physical_forwards": 0,
            }
        return {
            "scope": "synthetic_cases_and_real_local_retrieval",
            "global_candidate_cases": 2, "global_candidate_pairs": len(pair),
            "evidence_catalog_count": len(evidence),
            "evidence_links": [item["source_url"] for item in evidence],
            "raw_passages_sent": 0, "real_case_fields_sent": 0,
            "receipt": receipt, "synthetic_tool_result": tool_record,
        }
