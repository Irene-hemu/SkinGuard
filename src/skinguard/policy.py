"""Narrow structured policy input and provider boundary."""
import json
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import httpx
from jsonschema import Draft202012Validator

from .store import Problem, encode

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
PROFILES = {"predict_second_model":"default_v1","stability_probe":"stability_v1",
            "lesion_crop_probe":"crop_v1","stop":"default_v1"}
HOST = "genaiapi.shanghaitech.edu.cn"


@lru_cache
def schema(name):
    return Draft202012Validator(json.loads((CONFIGS / f"{name}.schema.json").read_text()))


def context(case, run, candidates):
    from .runtime import COST
    fields = {"score":"p_malignant","scores":"probe_probabilities",
              "std":"std","max_delta":"max_abs_delta"}
    seen = []
    for action, obs in case["observations"].items():
        if action in case["excluded"] or action not in PROFILES:
            continue
        if obs["status"] not in {"ok","unavailable","failed","invalid"}:
            continue
        values = {alias:obs[key] for key,alias in fields.items() if key in obs}
        seen.append({"result_id":obs["id"],"action_id":action,"status":obs["status"],"values":values})
    return {"schema_version":1,"case_id":case["id"],"state_revision":run["revision"],"branch_id":run["id"],
            "base_prediction":case["base"],"p_malignant":case["p"],"observed_results":seen,
            "admissible_actions":[{"action_id":a,"parameter_profile":PROFILES[a],
                                   "visual_forwards":COST.get(a,0)} for a in [*candidates,"stop"]],
            "remaining_budget":{"visual_forwards":run["budget"]-run["spent"],
                                "tool_calls":max(0,2000-run["attempts"]),
                                "llm_requests":max(0,100-run.get("stub_requests",0))}}


def unique_pairs(items):
    mapping = {}
    for key, value in items:
        if key in mapping:
            raise ValueError("duplicate JSON key")
        mapping[key] = value
    return mapping


def invalid_constant(_value):
    raise ValueError("non-finite JSON")


def validate_decision(raw, allowed_context):
    if not isinstance(raw,str) or len(raw) > 4000:
        raise ValueError("invalid response size")
    value = json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=invalid_constant)
    if not schema("policy_decision").is_valid(value):
        raise ValueError("invalid response schema")
    actions = {a["action_id"]:a["parameter_profile"] for a in allowed_context["admissible_actions"]}
    evidence = {obs["result_id"] for obs in allowed_context["observed_results"]}
    if (value["case_id"] != allowed_context["case_id"]
        or value["state_revision"] != allowed_context["state_revision"]
        or value["action_id"] not in actions
        or value["parameter_profile"] != actions[value["action_id"]]
        or not set(value["evidence_ids"]) <= evidence):
        raise ValueError("decision is stale or outside tool allowlist")
    return value


def synthetic_decision(visible, action):
    return encode({"case_id":visible["case_id"],"state_revision":visible["state_revision"],"action_id":action,
                   "parameter_profile":PROFILES[action],"reason_code":"SYNTHETIC_SELECTION",
                   "reason":"根据当前允许动作进行合成策略选择。","evidence_ids":[],
                   "stop_reason":"NO_AFFORDABLE_ACTION" if action == "stop" else None})


def local_profiles(path):
    """Read university profiles on the server without returning values to the UI."""
    items = []
    current = {}
    keys = {"模型名称":"name","模型编码":"model","API地址":"url","API 地址":"url","端点地址":"url","API Key":"key"}
    if not path.is_file():
        return items
    pending = None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        field, delimiter, value = line.replace("：",":",1).partition(":")
        label = keys.get(field.strip()) if delimiter else None
        if label == "name":
            if current:
                items.append(current)
            current = {}
        if label:
            if value.strip():
                current[label] = value.strip()
                pending = None
            else:
                pending = label
        elif pending:
            current[pending] = line
            pending = None
        elif line.startswith("https://"):
            current["url"] = line
    if current:
        items.append(current)
    return items


def openai_chat(*, endpoint, model, key, visible, allow_live=False, reserve=None):
    """Call only an explicitly enabled endpoint with a prior budget reservation."""
    if not allow_live or reserve is None or not key:
        raise Problem("LIVE_LLM_DISABLED","需要启用真实服务及请求预算")
    url = urlparse(endpoint)
    if (url.scheme,url.hostname) != ("https",HOST) or url.username or url.password or url.port not in (None,443):
        raise Problem("API_ENDPOINT_INVALID","需要学校提供的 HTTPS API 地址")
    text = encode(visible)
    if len(text) > 10000 or not schema("runtime_context").is_valid(visible):
        raise Problem("CONTEXT_INVALID","API 上下文超出允许格式")
    system = (CONFIGS / "decision_policy_system.md").read_text()
    reserve(input_upper_bound=len((system + text).encode("utf-8"))+128, output_limit=384)
    try:
        with httpx.Client(timeout=30,trust_env=False,follow_redirects=False) as client:
            response = client.post(endpoint,headers={"Authorization":f"Bearer {key}"},json={
                "model":model,"temperature":0,"max_tokens":384,
                "messages":[{"role":"system","content":system},{"role":"user","content":text}],"stream":False,
            })
        if response.status_code in {401,403}:
            raise Problem("API_AUTH_ERROR","校内 API 身份或权限校验失败")
        if response.status_code == 429:
            raise Problem("API_RATE_LIMIT","校内 API 返回限流")
        if response.status_code != 200:
            raise Problem("API_RESPONSE_ERROR","校内 API 返回异常状态")
        payload = response.json()
        return validate_decision(payload["choices"][0]["message"]["content"],visible), payload.get("usage")
    except httpx.RequestError as exc:
        raise Problem("API_USAGE_UNKNOWN","请求或费用状态未确定，需核对回执") from exc
