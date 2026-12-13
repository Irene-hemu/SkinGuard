import json

import pytest

from skinguard.phase3_synthetic import validate_global_choice


def test_global_choice_checks_pair_and_evidence_from_same_candidate():
    visible = {"c_01": {"case_token": "demo_a", "tool_id": "predict_second_model",
                        "evidence_ids": ["ev_1"]},
               "c_02": {"case_token": "demo_b", "tool_id": "stability_probe",
                        "evidence_ids": []}}
    payload = {"action": "execute", "candidate_id": "c_01", "case_token": "demo_a",
               "tool_id": "predict_second_model", "evidence_ids": ["ev_1"],
               "reason_code": "second_model_check"}
    assert validate_global_choice(json.dumps(payload), visible) == payload
    with pytest.raises(ValueError):
        validate_global_choice(json.dumps(payload | {"case_token": "demo_b"}), visible)
    with pytest.raises(ValueError):
        validate_global_choice(json.dumps(payload | {"evidence_ids": ["ev_2"]}), visible)
    with pytest.raises(ValueError):
        validate_global_choice(json.dumps(payload | {"probability": .9}), visible)


def test_global_sse_mock_executes_synthetic_tool_and_never_sends_excerpt(tmp_path, monkeypatch):
    import httpx

    from skinguard.phase3_synthetic import MedRAG, SyntheticGlobalPolicy
    from test_phase2_provider import make_config

    monkeypatch.setattr(MedRAG, "retrieve", lambda *args: {
        "status": "ok", "query_id": "fixed",
        "evidence": [{"source_url": "https://www.ncbi.nlm.nih.gov/example",
                      "applicability": "general", "excerpt": "LOCAL EXCERPT"}],
    })

    def reply(request):
        payload = json.loads(request.content)
        assert payload["stream"]
        assert "LOCAL EXCERPT" not in str(payload)
        context = json.loads(payload["messages"][1]["content"])
        assert context["synthetic"] and len(context["candidates"]) == 3
        candidate = next(item for item in context["candidates"] if item["candidate_id"] == "c_01")
        decision = {key: candidate[key] for key in ("candidate_id", "case_token", "tool_id", "evidence_ids")}
        decision.update(action="execute", reason_code="second_model_check")
        event = {"choices": [{"delta": {"content": json.dumps(decision)}, "finish_reason": "stop"}]}
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                              content=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode())

    config = make_config(tmp_path)
    config.write_text(config.read_text(encoding="utf-8").replace("mock-only", "deepseek-pro"), encoding="utf-8")
    policy = SyntheticGlobalPolicy(tmp_path, config_path=config,
                                   transport=httpx.MockTransport(reply))
    result = policy.choose_fixture()
    assert result["receipt"]["status"] == "ok"
    assert result["synthetic_tool_result"]["tool"] == "predict_second_model"
    assert len(policy.receipts()) == 1
