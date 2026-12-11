import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import format_datetime

import httpx
import pytest

from skinguard.phase2_provider import LivePolicy
from skinguard.phase3_stream import retry_after_deadline
from skinguard.runtime import SECOND
from test_phase2_provider import make_config, make_state, mock_response


class Chunks(httpx.AsyncByteStream):
    def __init__(self, parts, cancel=None):
        self.parts = parts
        self.cancel = cancel

    async def __aiter__(self):
        for i, part in enumerate(self.parts):
            if i and self.cancel:
                self.cancel.set()
            yield part


def sse(request, *, done=True, complete=True, cancellation=None):
    valid = mock_response(request).json()
    content = valid["choices"][0]["message"]["content"]
    content = content.replace("model-output-not-retained", "依据已授权数值选择动作")
    chunks = [{"id": valid["id"], "model": valid["model"],
               "choices": [{"delta": {"reasoning_content": "HIDDEN THINKING"}, "finish_reason": None}]},
              {"choices": [{"delta": {"content": content[:67]}, "finish_reason": None}]}]
    if complete:
        chunks.extend([
            {"choices": [{"delta": {"content": content[67:]}, "finish_reason": "stop"}]},
            {"choices": [], "usage": valid["usage"]},
        ])
    content = ": keeper\r\n\r\n" + "".join("data: " + json.dumps(
        chunk, ensure_ascii=False
    ) + "\r\n\r\n" for chunk in chunks)
    if done:
        content += "data: [DONE]\r\n\r\n"
    blob = content.encode()
    return httpx.Response(200, headers={"content-type":"text/event-stream; charset=utf-8"},
                          stream=Chunks([blob[i:i+7] for i in range(0, len(blob), 7)], cancellation))


def policy(tmp_path, transport, scope="stream", **kwargs):
    return LivePolicy(tmp_path, scope, authorized=True, request_cap=8, min_interval=0,
                      config_path=make_config(tmp_path), streaming=True,
                      transport=httpx.MockTransport(transport), **kwargs)


def test_sse_normal_reassembles_utf8_reports_usage_never_reasoning(tmp_path):
    states = []

    def transport(request):
        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert "stream_options" not in payload
        assert "PRIVATE" not in payload["messages"][-1]["content"]
        return sse(request)

    live = policy(tmp_path, transport, on_event=states.append)
    case, run = make_state()
    action, receipt = live.choose(case,run,[SECOND])
    assert action == SECOND and receipt["status"] == "ok"
    assert receipt["stream_complete"] and receipt["events_seen"] == 4
    assert receipt["total_tokens"] == 128 and receipt["time_to_first_token_ms"] >= 0
    assert "HIDDEN THINKING" not in json.dumps([states,live.receipts()])
    assert {"queued","streaming","validating","committed"} <= {s["state"] for s in states}
    second, replay = live.choose(case,run,[SECOND])
    assert second == SECOND and replay["replayed"] and len(live.receipts()) == 1


@pytest.mark.parametrize("done,complete,code", [(False,True,"STREAM_TRUNCATED"),
                                                (True,False,"STREAM_TRUNCATED")])
def test_truncated_stream_has_no_action(tmp_path, done, complete, code):
    live = policy(tmp_path, lambda req:sse(req, done=done, complete=complete))
    case, run = make_state()
    action, receipt = live.choose(case,run,[SECOND])
    assert action is None and receipt["code"] == code and not receipt["stream_complete"]
    assert len(live.receipts()) == 1


def test_persisted_429_cooldown_and_counts_each_attempt(tmp_path, monkeypatch):
    from skinguard import phase2_provider, phase3_stream
    seconds = [canonical := 1890000000.0]
    monkeypatch.setattr(phase2_provider.time, "time", lambda:seconds[0])
    monkeypatch.setattr(phase3_stream.time, "time", lambda:seconds[0])
    asks = []

    def transport(req):
        asks.append(req)
        if len(asks) == 1:
            return httpx.Response(429, headers={"Retry-After": "12"})
        return sse(req)

    live = policy(tmp_path, transport, pause_on_api_failure=True)
    case, run = make_state()
    _, first = live.choose(case,run,[SECOND])
    assert first["next_allowed_at"] == canonical + 12 and first["status"] == "deferred"
    restarted = policy(tmp_path, transport, pause_on_api_failure=True)
    _, cooled = restarted.choose(case,run,[SECOND])
    assert cooled["code"] == "API_COOLING_DOWN" and len(asks) == 1
    seconds[0] += 12
    action, end = restarted.choose(case,run,[SECOND])
    assert action == SECOND and end["attempt_count"] == 2 and len(asks) == 2
    assert len(restarted.receipts()) == 2


def test_provider_quota_does_not_retry_across_namespaces(tmp_path):
    first = policy(tmp_path,lambda _req:httpx.Response(429,json={"error":{"code":"insufficient_quota"}}))
    case, run = make_state()
    _, receipt = first.choose(case,run,[SECOND])
    assert receipt["code"] == "API_HARD_QUOTA"
    second = policy(tmp_path,lambda _req:pytest.fail("unexpected request"),scope="other")
    assert second.choose(case,run,[SECOND])[1]["code"] == "API_HARD_QUOTA"


def test_only_one_stream_allowed_at_a_time(tmp_path):
    entered = threading.Event()
    release = threading.Event()

    def hold(request):
        entered.set()
        assert release.wait(2)
        return sse(request)

    scoped = policy(tmp_path,hold,scope="first")
    alternative = policy(tmp_path,lambda _req:pytest.fail("concurrent request"),scope="second")
    with ThreadPoolExecutor(2) as pool:
        case, run = make_state()
        pending = pool.submit(scoped.choose,case,run,[SECOND])
        assert entered.wait(2)
        try:
            _, receipt = alternative.choose(case,run,[SECOND])
            assert receipt["code"] == "API_QUEUE_BUSY" and not receipt["request_sent"]
        finally:
            release.set()
        assert pending.result()[0] == SECOND


def test_cancel_stream_never_returns_partial_action(tmp_path):
    cancel = threading.Event()
    live = policy(tmp_path,lambda req:sse(req,cancellation=cancel),cancelled=cancel.is_set)
    case, run = make_state()
    action, receipt = live.choose(case,run,[SECOND])
    assert action is None and receipt["code"] == "API_CANCELLED" and receipt["request_sent"]


def test_retry_after_http_date_and_invalid_header():
    now = 1890000000.0
    stamp = datetime.fromtimestamp(now+27, tz=timezone.utc)
    assert retry_after_deadline(format_datetime(stamp,usegmt=True), now) == now+27
    assert retry_after_deadline("oops",now) is None


def test_hard_total_deadline_cancels_waiting_stream(tmp_path):
    import asyncio

    async def transport(_request):
        await asyncio.sleep(.2)
        return httpx.Response(200)

    live = policy(tmp_path,transport,total_timeout=.02)
    case, run = make_state()
    action, receipt = live.choose(case,run,[SECOND])
    assert action is None and receipt["code"] == "API_TOTAL_TIMEOUT_USAGE_UNKNOWN"
    assert receipt["elapsed_ms"] < 190 and receipt["request_sent"]
    assert live.limiter_status()["in_flight"] == 0


def test_rpm_and_requests_share_canonical_ledger(tmp_path, monkeypatch):
    from skinguard import phase2_provider, phase3_stream
    seconds = [1800000000.0]
    monkeypatch.setattr(phase2_provider.time,"time",lambda:seconds[0])
    monkeypatch.setattr(phase3_stream.time,"time",lambda:seconds[0])
    one = policy(tmp_path, lambda req:sse(req), scope="rpm-a", rpm_limit=1)
    two = policy(tmp_path, lambda req:sse(req), scope="rpm-b", rpm_limit=1)
    case, run = make_state()
    assert one.choose(case,run,[SECOND])[0] == SECOND
    action, receipt = two.choose(case,run,[SECOND])
    assert action is None and receipt["code"] == "API_COOLING_DOWN"
    assert receipt["next_allowed_at"] == seconds[0]+60 and len(two.receipts()) == 0
    seconds[0] += 60
    assert two.choose(case,run,[SECOND])[0] == SECOND


def test_429_retry_budget_is_per_logical_state_across_many_restarts(tmp_path, monkeypatch):
    from skinguard import phase2_provider, phase3_stream
    seconds = [1800000000.0]
    monkeypatch.setattr(phase2_provider.time,"time",lambda:seconds[0])
    monkeypatch.setattr(phase3_stream.time,"time",lambda:seconds[0])
    sent = []

    def transport(request):
        sent.append(request)
        return httpx.Response(429,headers={"Retry-After":"6"})

    case, run = make_state()
    for _ in range(4):
        live = policy(tmp_path,transport,pause_on_api_failure=True)
        assert live.choose(case,run,[SECOND])[0] is None
        seconds[0] += 6
    assert len(sent) == len(live.receipts()) == 2


def test_stream_is_never_accidentally_satisfied_by_nonstream_response(tmp_path):
    case, run = make_state()
    live = policy(tmp_path,lambda req:mock_response(req))
    action, receipt = live.choose(case,run,[SECOND])
    assert action is None and receipt["code"] == "STREAM_UNSUPPORTED"
    assert not receipt["stream_complete"] and len(live.receipts()) == 1


def test_malformed_stream_json_cannot_commit(tmp_path):
    case, run=make_state()
    live = policy(tmp_path,lambda _req:httpx.Response(
        200,headers={"Content-Type":"text/event-stream"},stream=Chunks([b"data: { bad json }\n\n"])
    ))
    action, receipt=live.choose(case,run,[SECOND])
    assert action is None and receipt["code"] == "STREAM_INVALID_EVENT"


def test_idling_error_body_does_not_lose_http_429_or_retry_after(tmp_path):
    class IdleError(httpx.AsyncByteStream):
        async def __aiter__(self):
            raise httpx.ReadTimeout("simulated idle response body")
            yield b""

    case, run = make_state()
    live = policy(tmp_path,lambda _req:httpx.Response(
        429,headers={"Retry-After":"45"},stream=IdleError()
    ))
    _, receipt = live.choose(case,run,[SECOND])
    assert receipt["code"] == "API_RATE_LIMIT" and receipt["retry_after_at"] is not None
