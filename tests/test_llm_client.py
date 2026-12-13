"""Offline unit tests for the Qwen chat client, using httpx.MockTransport."""
import json

import httpx
import pytest

from skinguard import llm_client


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("SKINGUARD_API_BASE", "https://example.invalid/api/v1/start")
    monkeypatch.setenv("SKINGUARD_API_MODEL", "Qwen-3.8")
    monkeypatch.setenv("SKINGUARD_API_KEY", "test-key-not-real")


def install_transport(monkeypatch, reply):
    order = []
    transport = httpx.MockTransport(reply)
    original = httpx.Client

    def factory(**kwargs):
        order.append(kwargs)
        return original(transport=transport, **kwargs)

    monkeypatch.setattr(llm_client.httpx, "Client", factory)
    return order


def ok_body(**extra):
    body = {
        "id": "chatcmpl-test",
        "model": "qwen-instruct",
        "choices": [{"message": {"role": "assistant", "content": "hello"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
    body.update(extra)
    return body


def test_load_env_skips_comments_and_blanks(tmp_path):
    path = tmp_path / "env"
    path.write_text("# comment\n\nA=1\nB = \"two\"\n", encoding="utf-8")
    assert llm_client.load_env(path) == {"A": "1", "B": "two"}


def test_load_env_missing_file_returns_empty(tmp_path):
    assert llm_client.load_env(tmp_path / "absent") == {}


def test_settings_prefers_environment_over_file(tmp_path, monkeypatch):
    path = tmp_path / "env"
    path.write_text("SKINGUARD_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setattr(llm_client, "ENV_FILE", path)
    monkeypatch.setenv("SKINGUARD_API_KEY", "from-env")
    assert llm_client.settings()["key"] == "from-env"


def test_chat_completion_sends_expected_request_and_parses(configured, monkeypatch):
    seen = {}

    def reply(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["Authorization"]
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json=ok_body())

    calls = install_transport(monkeypatch, reply)
    result = llm_client.chat_completion([{"role": "user", "content": "hi"}], max_tokens=16)

    assert seen["url"] == "https://example.invalid/api/v1/start/chat/completions"
    assert seen["auth"] == "Bearer test-key-not-real"
    assert seen["payload"]["model"] == "Qwen-3.8"
    assert seen["payload"]["stream"] is False
    assert seen["payload"]["max_tokens"] == 16
    assert seen["payload"]["messages"] == [{"role": "user", "content": "hi"}]
    assert "logprobs" not in seen["payload"]
    assert calls[0]["trust_env"] is False
    assert result["content"] == "hello"
    assert result["model"] == "qwen-instruct"
    assert result["usage"]["total_tokens"] == 5
    assert result["id"] == "chatcmpl-test"
    assert isinstance(result["elapsed_ms"], float)
    assert result["logprobs"] is None


def test_multimodal_content_is_forwarded_verbatim(configured, monkeypatch):
    seen = {}
    multimodal = [
        {"role": "user", "content": [
            {"type": "text", "text": "describe this lesion"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]},
    ]

    def reply(request):
        seen["messages"] = json.loads(request.content)["messages"]
        return httpx.Response(200, json=ok_body())

    install_transport(monkeypatch, reply)
    llm_client.chat_completion(multimodal)

    assert seen["messages"] == multimodal
    assert seen["messages"][0]["content"][1]["image_url"]["url"] == "data:image/png;base64,AAAA"


def test_logprobs_request_and_parse(configured, monkeypatch):
    seen = {}
    payload_logprobs = {
        "content": [{"token": "hello", "logprob": -0.25,
                     "top_logprobs": [{"token": "hello", "logprob": -0.25}]}]
    }

    def reply(request):
        seen["payload"] = json.loads(request.content)
        body = ok_body()
        body["choices"][0]["logprobs"] = payload_logprobs
        return httpx.Response(200, json=body)

    install_transport(monkeypatch, reply)
    result = llm_client.chat_completion([{"role": "user", "content": "hi"}],
                                        logprobs=True, top_logprobs=3)

    assert seen["payload"]["logprobs"] is True
    assert seen["payload"]["top_logprobs"] == 3
    assert result["logprobs"] == payload_logprobs


def test_top_logprobs_ignored_without_logprobs(configured, monkeypatch):
    seen = {}

    def reply(request):
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json=ok_body())

    install_transport(monkeypatch, reply)
    llm_client.chat_completion([{"role": "user", "content": "hi"}], top_logprobs=3)

    assert "logprobs" not in seen["payload"]
    assert "top_logprobs" not in seen["payload"]


def test_missing_credentials_raise(configured, monkeypatch):
    for name in ("SKINGUARD_API_BASE", "SKINGUARD_API_MODEL", "SKINGUARD_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm_client, "ENV_FILE", llm_client.PROJECT / ".env.local-absent")
    with pytest.raises(RuntimeError, match="not configured"):
        llm_client.chat_completion([{"role": "user", "content": "hi"}])


def test_http_error_is_raised(configured, monkeypatch):
    install_transport(monkeypatch, lambda request: httpx.Response(401, json={"error": "denied"}))
    with pytest.raises(httpx.HTTPStatusError):
        llm_client.chat_completion([{"role": "user", "content": "hi"}])
