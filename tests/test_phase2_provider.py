import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from skinguard.phase2_provider import LivePolicy, chat_url
from skinguard.policy import PROFILES, schema
from skinguard.runtime import SECOND, STABILITY


FIXTURE_ENDPOINT = "https://genaiapi.shanghaitech.edu.cn/api/v1/start"


def make_config(tmp_path):
    target = tmp_path / "fixture_profiles"
    target.write_text(
        "模型名称：Synthetic\n端点地址：" + FIXTURE_ENDPOINT
        + "\n模型编码：mock-only\nAPI Key: fixture-credential\n",
        encoding="utf-8",
    )
    return target


def make_state(case_id="patient-PRIVATE"):
    return (
        {
            "id": case_id, "base": 0, "p": .367987, "risk": .2251,
            "diagnosis": "PRIVATE_DIAGNOSIS", "group": "PRIVATE_GROUP",
            "quality": {"miss": "PRIVATE_QUALITY", "blur_metric": 12.34567},
            "excluded": [], "observations": {
                STABILITY: {"id": "result-PRIVATE", "status": "ok",
                            "std": .241278, "file": "/private/path"}
            },
        },
        {
            "id": "run-PRIVATE", "mode": "real", "dataset": "pad", "revision": 3,
            "budget": 6, "spent": 3, "attempts": 1,
        },
    )


def mock_response(request, *, action=SECOND, response_usage=True):
    state = json.loads(json.loads(request.content)["messages"][-1]["content"])
    result = {
        "case_id": state["case_id"], "state_revision": state["state_revision"],
        "action_id": action, "parameter_profile": PROFILES[action],
        "reason_code": "research-action", "reason": "model-output-not-retained",
        "evidence_ids": [], "stop_reason": "done" if action == "stop" else None,
    }
    payload = {
        "id": "mock-private-upstream-id", "model": "mock-only",
        "choices": [{"message": {"content": json.dumps(result)}}],
    }
    if response_usage:
        payload["usage"] = {"prompt_tokens": 97, "completion_tokens": 31, "total_tokens": 128}
    return httpx.Response(200, json=payload)


def policy(tmp_path, handler, **kwargs):
    return LivePolicy(tmp_path, "test", authorized=kwargs.pop("authorized", True),
                      request_cap=kwargs.pop("request_cap", 1),
                      config_path=make_config(tmp_path),
                      transport=httpx.MockTransport(handler), **kwargs)


def test_chat_url_is_scoped_to_the_official_route():
    assert chat_url(FIXTURE_ENDPOINT) == FIXTURE_ENDPOINT + "/chat/completions"
    assert chat_url(FIXTURE_ENDPOINT + "/chat/completions") == FIXTURE_ENDPOINT + "/chat/completions"
    for url in [
        "http://genaiapi.shanghaitech.edu.cn/api/v1/start",
        "https://genaiapi.shanghaitech.edu.cn.evil.example/api/v1/start",
        "https://test:pass@genaiapi.shanghaitech.edu.cn/api/v1/start",
        FIXTURE_ENDPOINT + "?anything",
        "https://genaiapi.shanghaitech.edu.cn/api/v1/other",
    ]:
        with pytest.raises(ValueError):
            chat_url(url)


def test_sanitized_context_and_receipt_replay(tmp_path):
    requests = []

    def handler(request):
        requests.append(request)
        payload = json.loads(request.content)
        content = payload["messages"][-1]["content"]
        assert "PRIVATE" not in content and "fixture-credential" not in content
        assert request.headers["authorization"] == "Bearer fixture-credential"
        assert str(request.url) == FIXTURE_ENDPOINT + "/chat/completions"
        state = json.loads(content)
        assert schema("runtime_context").is_valid(state)
        assert state["p_malignant"] == .37 and state["risk_score"] == .23
        assert state["observed_results"][0]["values"]["std"] == .24
        return mock_response(request)

    session = policy(tmp_path, handler)
    case, run = make_state()
    action, record = session.choose(case, run, [SECOND])
    assert action == SECOND and record["status"] == "ok" and record["total_tokens"] == 128
    assert record["receipt_id"] and record["request_sent"]
    assert "model-output-not-retained" not in json.dumps(record)
    assert "mock-private-upstream-id" not in json.dumps(record)

    restarted = policy(tmp_path, handler)
    action, replayed = restarted.choose(case, run, [SECOND])
    assert action == SECOND and not replayed["request_sent"] and replayed["replayed"]
    assert replayed["receipt_id"] == record["receipt_id"] and len(requests) == 1
    other_case, _ = make_state("other")
    assert restarted.choose(other_case, run, [SECOND])[1]["status"] == "budget_exhausted"


def test_rejects_unauthorized_real_and_ddi_even_with_live_flag(tmp_path):
    def unexpected(_request):
        raise AssertionError("No request is allowed")
    case, run = make_state()
    assert policy(tmp_path, unexpected, authorized=False).choose(case, run, [SECOND])[1]["status"] == "blocked"
    assert policy(tmp_path, unexpected, synthetic=True).choose(case, run, [SECOND])[1]["status"] == "blocked"
    assert policy(tmp_path, unexpected).choose(case, dict(run, dataset="ddi"), [SECOND])[1]["status"] == "blocked"
    assert policy(tmp_path, unexpected, token_cap=1).choose(case, run, [SECOND])[1]["status"] == "budget_exhausted"


def test_illegal_action_retains_actual_usage_without_executing(tmp_path):
    def handler(request):
        return mock_response(request, action=STABILITY)
    case, run = make_state()
    action, record = policy(tmp_path, handler).choose(case, run, [SECOND])
    assert action is None and record["status"] == "fallback" and record["code"] == "INVALID_DECISION"
    assert record["total_tokens"] == 128 and record["http_status"] == 200


def test_successful_stop_and_unknown_usage_are_unambiguous(tmp_path):
    case, run = make_state()
    action, record = policy(tmp_path, lambda req: mock_response(req, action="stop", response_usage=False)).choose(
        case, run, [SECOND]
    )
    assert action is None and record["status"] == "ok" and record["action"] == "stop"
    assert record["total_tokens"] is None


def test_atomic_request_budget_between_process_equivalent_sessions(tmp_path):
    first = policy(tmp_path, lambda req: mock_response(req))
    second = policy(tmp_path, lambda req: mock_response(req))
    with ThreadPoolExecutor(2) as pool:
        def run(pair):
            case, state = make_state(pair[0])
            return pair[1].choose(case, state, [SECOND])[1]["status"]
        statuses = list(pool.map(run, [("o1", first), ("o2", second)]))
    assert sorted(statuses) == ["budget_exhausted", "ok"]


def test_persisted_global_request_cap_covers_other_namespaces(tmp_path):
    config = make_config(tmp_path)
    transport = httpx.MockTransport(mock_response)
    first = LivePolicy(tmp_path, "dev", request_cap=4, global_request_cap=1, authorized=True,
                       config_path=config, transport=transport)
    second = LivePolicy(tmp_path, "heldout", request_cap=4, authorized=True, config_path=config,
                        transport=transport)
    case, run = make_state()
    assert first.choose(case, run, [SECOND])[1]["status"] == "ok"
    assert second.choose(case, run, [SECOND])[1]["status"] == "budget_exhausted"


def test_real_routes_cannot_open_secondary_or_lost_ledger(tmp_path, monkeypatch):
    from skinguard import phase2_provider
    from skinguard.store import Problem
    canonical = tmp_path / "canonical"
    canonical.mkdir()
    monkeypatch.setattr(phase2_provider,"CANONICAL_LEDGER_ROOT",canonical)
    with pytest.raises(Problem) as malformed:
        LivePolicy(tmp_path / "alternate","live",authorized=True)
    assert malformed.value.code=="NONCANONICAL_API_LEDGER"
    with pytest.raises(Problem) as missing:
        LivePolicy(canonical,"live",authorized=True)
    assert missing.value.code=="API_LEDGER_REQUIRED"
