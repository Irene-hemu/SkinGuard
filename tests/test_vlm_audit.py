"""Offline unit tests for skinguard.vlm_audit using httpx.MockTransport."""
import base64
import io
import json
import math
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from skinguard import llm_client, vlm_audit


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("SKINGUARD_API_BASE", "https://example.invalid/api/v1/start")
    monkeypatch.setenv("SKINGUARD_API_MODEL", "Qwen-3.8")
    monkeypatch.setenv("SKINGUARD_API_KEY", "test-key-not-real")


def install_transport(monkeypatch, handler):
    calls = []
    transport = httpx.MockTransport(handler)
    original = httpx.Client

    def factory(**kwargs):
        calls.append(kwargs)
        return original(transport=transport, **kwargs)

    monkeypatch.setattr(llm_client.httpx, "Client", factory)
    return calls


def _lp_resp(token0, top_logprobs, content=None, total_tokens=12):
    return {
        "id": "chatcmpl-vlm-test",
        "model": "Qwen-3.8",
        "choices": [{
            "message": {"role": "assistant", "content": content if content is not None else token0},
            "logprobs": {"content": [{"token": token0, "logprob": top_logprobs[0]["logprob"],
                                      "top_logprobs": top_logprobs}]},
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": total_tokens},
    }


def test_preprocess_rgba_compositing_crop_resize_and_exif_strip(tmp_path):
    # 800x400 RGBA: transparent left half, red right half; EXIF orientation tag present.
    rgba = Image.new("RGBA", (800, 400), (0, 0, 0, 0))
    red = Image.new("RGBA", (400, 400), (220, 40, 40, 255))
    rgba.paste(red, (400, 0))
    exif = Image.Exif()
    exif[0x0112] = 1
    src = tmp_path / "sample.png"
    rgba.save(src, format="PNG")

    b64_full, sha_full = vlm_audit.preprocess_image(src, max_side=512)
    raw_full = base64.b64decode(b64_full)
    with Image.open(io.BytesIO(raw_full)) as out:
        assert out.mode == "RGB"
        assert max(out.size) == 512
        assert out.size == (512, 256)
        assert len(out.getexif()) == 0
        # Transparent left pixel composited on white -> near (255, 255, 255)
        px_left = out.getpixel((20, 128))
        assert min(px_left) >= 250

    b64_crop, sha_crop = vlm_audit.preprocess_image(src, crop=(0.5, 0.0, 1.0, 1.0), max_side=200)
    assert sha_crop != sha_full
    with Image.open(io.BytesIO(base64.b64decode(b64_crop))) as cropped:
        assert max(cropped.size) == 200
        px_mid = cropped.getpixel((100, 100))
        assert px_mid[0] > 180 and px_mid[1] < 80


def test_estimate_peri_lesional_ita_groups_and_unreliable(tmp_path):
    cases = [
        ("light.png", (235, 210, 195), "12"),
        ("medium.png", (180, 130, 95), "34"),
        ("dark.png", (85, 58, 42), "56"),
        ("black.png", (10, 10, 10), "unreliable"),
    ]
    for name, rgb, expected in cases:
        p = tmp_path / name
        Image.new("RGB", (200, 200), rgb).save(p)
        assert vlm_audit.estimate_peri_lesional_ita(p) == expected


def test_jsonl_cache_roundtrip(tmp_path):
    cache_path = tmp_path / "sub" / "cache.jsonl"
    c1 = vlm_audit.JsonlCache(cache_path)
    assert c1.get("vlm_logodds_full", "abc", "v1") is None
    c1.put("vlm_logodds_full", "abc", "v1", {"s_vlm": 1.25})
    c2 = vlm_audit.JsonlCache(cache_path)
    assert c2.get("vlm_logodds_full", "abc", "v1") == {"s_vlm": 1.25}


def test_vlm_logodds_symmetric_logsumexp_and_cache(configured, monkeypatch, tmp_path):
    seen = []

    def reply(request):
        payload = json.loads(request.content)
        seen.append(payload)
        text = payload["messages"][0]["content"][1]["text"]
        if text.startswith("A: additional specialist"):
            # Pass 1: A warranted
            top = [
                {"token": "A", "logprob": math.log(0.60)},
                {"token": " A", "logprob": math.log(0.10)},
                {"token": "B", "logprob": math.log(0.20)},
                {"token": " B", "logprob": math.log(0.05)},
            ]
            return httpx.Response(200, json=_lp_resp("A", top, total_tokens=20))
        # Pass 2: B warranted
        top = [
            {"token": "B", "logprob": math.log(0.50)},
            {"token": " B", "logprob": math.log(0.10)},
            {"token": "A", "logprob": math.log(0.30)},
        ]
        return httpx.Response(200, json=_lp_resp("B", top, total_tokens=22))

    install_transport(monkeypatch, reply)
    cache = vlm_audit.JsonlCache(tmp_path / "cache.jsonl")
    res = vlm_audit.vlm_logodds_score("AAAA", "sha1", cache, view="full")

    expected_f = math.log(0.70) - math.log(0.25)
    expected_s = math.log(0.60) - math.log(0.30)
    assert res["s_forward"] == pytest.approx(expected_f, abs=1e-6)
    assert res["s_swap"] == pytest.approx(expected_s, abs=1e-6)
    assert res["s_vlm"] == pytest.approx(0.5 * (expected_f + expected_s), abs=1e-6)
    assert res["censored"] is False
    assert res["abstain"] is False
    assert res["tokens"] == 42
    assert len(seen) == 2

    # Second call hits cache with zero HTTP calls
    res2 = vlm_audit.vlm_logodds_score("AAAA", "sha1", cache, view="full")
    assert res2 == res
    assert len(seen) == 2


def test_vlm_logodds_top_k_fallback_censoring_and_abstain(configured, monkeypatch, tmp_path):
    top_k_reqs = []

    def reply(request):
        payload = json.loads(request.content)
        top_k_reqs.append(payload["top_logprobs"])
        if payload["top_logprobs"] == 20:
            return httpx.Response(400, json={"error": "top_logprobs <= 5 only"})
        text = payload["messages"][0]["content"][1]["text"]
        if text.startswith("A: additional specialist"):
            # B missing from top-5 -> censored=True, p_rem = min(1 - 0.96, 0.01) = 0.01
            top = [
                {"token": "A", "logprob": math.log(0.95)},
                {"token": "X", "logprob": math.log(0.01)},
            ]
            return httpx.Response(200, json=_lp_resp("A", top))
        # Pass 2: low {A,B} mass (0.20 < 0.50) and first token "Sorry" -> abstain=True
        top = [
            {"token": "Sorry", "logprob": math.log(0.70)},
            {"token": "B", "logprob": math.log(0.15)},
            {"token": "A", "logprob": math.log(0.05)},
        ]
        return httpx.Response(200, json=_lp_resp("Sorry", top))

    install_transport(monkeypatch, reply)
    cache = vlm_audit.JsonlCache(tmp_path / "cache.jsonl")
    res = vlm_audit.vlm_logodds_score("AAAA", "sha2", cache, view="crop")

    assert top_k_reqs == [20, 5, 20, 5]
    assert res["censored"] is True
    assert res["abstain"] is True
    assert res["s_forward"] == pytest.approx(math.log(0.95) - math.log(0.01), abs=1e-6)
    assert res["s_swap"] == pytest.approx(math.log(0.15) - math.log(0.05), abs=1e-6)


def test_old_discrete_and_grounded_brief_mock(configured, monkeypatch, tmp_path):
    def reply(request):
        payload = json.loads(request.content)
        msg = payload["messages"][0]["content"]
        if isinstance(msg, str):
            return httpx.Response(200, json={
                "id": "1", "model": "Qwen-3.8",
                "choices": [{"message": {"role": "assistant", "content": '{"review_priority": 67}'}}],
                "usage": {"total_tokens": 15},
            })
        brief = {
            "visual_observations": ["asymmetric pigmented macule"],
            "vlm_skin_tone": "56",
            "conflict_flag": False,
            "supporting_cues": ["irregular border"],
            "counter_cues": ["small diameter"],
            "unknown_limitations": ["no dermoscopy"],
            "review_summary": "Recommend specialist review.",
        }
        return httpx.Response(200, json={
            "id": "2", "model": "Qwen-3.8",
            "choices": [{"message": {"role": "assistant", "content": json.dumps(brief)}}],
            "usage": {"total_tokens": 90},
        })

    install_transport(monkeypatch, reply)
    cache = vlm_audit.JsonlCache(tmp_path / "cache.jsonl")
    old = vlm_audit.llm_old_discrete_score("DDI_1", 0.31, 0.44, cache)
    assert old["review_priority"] == 67

    out = vlm_audit.vlm_grounded_brief(
        "DDI_1", "AAAA", "sha3",
        {"resnet_tta": 0.31, "vit_tta": 0.44}, "56",
        [{"ddi_id": 10, "cosine_sim": 0.91, "malignant": True, "disease": "melanoma", "skin_tone": 56}],
        cache,
    )
    assert out["vlm_skin_tone"] == "56"
    assert out["conflict_flag"] is False
    assert out["tokens"] == 90


def test_vlm_caserag_logodds_score_and_cache(configured, monkeypatch, tmp_path):
    seen = []

    def reply(request):
        payload = json.loads(request.content)
        seen.append(payload)
        parts = payload["messages"][0]["content"]
        img_parts = [p for p in parts if p["type"] == "image_url"]
        assert len(img_parts) == 5  # 4 refs + 1 target
        tail_text = parts[-1]["text"]
        assert "Fitzpatrick V-VI" in tail_text
        # Target header must not expose target ground-truth label
        target_idx = next(i for i, p in enumerate(parts) if p.get("type") == "text" and "Target lesion" in p["text"])
        assert "biopsy=" not in parts[target_idx]["text"]
        if "A: additional specialist" in tail_text:
            top = [
                {"token": "A", "logprob": math.log(0.55)},
                {"token": " A", "logprob": math.log(0.05)},
                {"token": "B", "logprob": math.log(0.30)},
            ]
            return httpx.Response(200, json=_lp_resp("A", top, total_tokens=40))
        top = [
            {"token": "B", "logprob": math.log(0.75)},
            {"token": "A", "logprob": math.log(0.15)},
            {"token": " A", "logprob": math.log(0.05)},
        ]
        return httpx.Response(200, json=_lp_resp("B", top, total_tokens=42))

    install_transport(monkeypatch, reply)
    cache = vlm_audit.JsonlCache(tmp_path / "cache.jsonl")
    refs = [
        {"ddi_id": 1, "b64": "R1", "sha": "s1", "cosine_sim": 0.90, "malignant": True, "disease": "melanoma", "skin_tone": "56"},
        {"ddi_id": 2, "b64": "R2", "sha": "s2", "cosine_sim": 0.85, "malignant": False, "disease": "nevus", "skin_tone": "56"},
        {"ddi_id": 3, "b64": "R3", "sha": "s3", "cosine_sim": 0.80, "malignant": True, "disease": "bcc", "skin_tone": "34"},
        {"ddi_id": 4, "b64": "R4", "sha": "s4", "cosine_sim": 0.75, "malignant": False, "disease": "sk", "skin_tone": "12"},
    ]
    res = vlm_audit.vlm_caserag_logodds_score("Q1", "qsha", refs, cache)

    exp_f = math.log(0.60) - math.log(0.30)
    exp_s = math.log(0.75) - math.log(0.20)
    assert res["s_forward"] == pytest.approx(exp_f, abs=1e-6)
    assert res["s_swap"] == pytest.approx(exp_s, abs=1e-6)
    assert res["s_vlm"] == pytest.approx(0.5 * (exp_f + exp_s), abs=1e-6)
    assert res["tokens"] == 82
    assert len(seen) == 2

    res2 = vlm_audit.vlm_caserag_logodds_score("Q1", "qsha", refs, cache)
    assert res2 == res
    assert len(seen) == 2


def test_vlm_anchored_skin_tone_and_cache(configured, monkeypatch, tmp_path):
    seen = []

    def reply(request):
        payload = json.loads(request.content)
        seen.append(payload)
        parts = payload["messages"][0]["content"]
        assert sum(1 for p in parts if p["type"] == "image_url") == 4  # 3 anchors + 1 target
        top = [
            {"token": "C", "logprob": math.log(0.70)},
            {"token": " C", "logprob": math.log(0.05)},
            {"token": "B", "logprob": math.log(0.15)},
            {"token": "A", "logprob": math.log(0.05)},
        ]
        return httpx.Response(200, json=_lp_resp("C", top, total_tokens=33))

    install_transport(monkeypatch, reply)
    cache = vlm_audit.JsonlCache(tmp_path / "cache.jsonl")
    anchors = [
        {"skin_tone": "12", "ddi_id": 11, "b64": "A1", "sha": "sa1"},
        {"skin_tone": "34", "ddi_id": 22, "b64": "A2", "sha": "sa2"},
        {"skin_tone": "56", "ddi_id": 33, "b64": "A3", "sha": "sa3"},
    ]
    res = vlm_audit.vlm_anchored_skin_tone("Q2", "qsha2", anchors, cache)
    assert sum(res["probs"].values()) == pytest.approx(1.0, abs=1e-6)
    assert res["pred"] == "56"
    assert res["probs"]["56"] == pytest.approx(0.75 / 0.95, abs=1e-6)
    assert res["probs"]["34"] == pytest.approx(0.15 / 0.95, abs=1e-6)
    assert res["probs"]["12"] == pytest.approx(0.05 / 0.95, abs=1e-6)
    assert len(seen) == 1

    res2 = vlm_audit.vlm_anchored_skin_tone("Q2", "qsha2", anchors, cache)
    assert res2 == res
    assert len(seen) == 1


def test_softgate_alpha_monotonic_and_bounds():
    assert vlm_audit.softgate_alpha(0.0, 0.35, 0.25) == pytest.approx(0.35)
    assert vlm_audit.softgate_alpha(0.5, 0.35, 0.25) == pytest.approx(0.475)
    assert vlm_audit.softgate_alpha(1.0, 0.35, 0.25) == pytest.approx(0.60)
    assert vlm_audit.softgate_alpha(0.0, 0.0, 0.1) == pytest.approx(0.05)
    assert vlm_audit.softgate_alpha(1.0, 0.5, 0.8) == pytest.approx(0.90)
    arr = vlm_audit.softgate_alpha(np.array([0.0, 0.5, 1.0]), 0.35, 0.25)
    assert np.allclose(arr, [0.35, 0.475, 0.60])


def test_vlm_grounded_brief_with_tool_profile_and_cache(configured, monkeypatch, tmp_path):
    seen = []

    def reply(request):
        payload = json.loads(request.content)
        seen.append(payload)
        prompt_text = payload["messages"][0]["content"][1]["text"]
        assert "Estimated peri-lesional Fitzpatrick group (est_skin_tone): 56" in prompt_text
        assert "Tool capability profile & routing context:" in prompt_text
        assert '"p_dark": 0.82' in prompt_text
        brief = {
            "visual_observations": ["hyperpigmented plaque"],
            "vlm_skin_tone": "56",
            "conflict_flag": True,
            "supporting_cues": ["high Case-RAG match"],
            "counter_cues": ["low numeric score"],
            "unknown_limitations": ["no dermoscopy"],
            "review_summary": "Dark-skin underdiagnosis check triggered.",
        }
        return httpx.Response(200, json={
            "id": "brief-tp", "model": "Qwen-3.8",
            "choices": [{"message": {"role": "assistant", "content": json.dumps(brief)}}],
            "usage": {"total_tokens": 88},
        })

    install_transport(monkeypatch, reply)
    cache = vlm_audit.JsonlCache(tmp_path / "cache.jsonl")
    profile = {"ranking_arm": "Fusion_SoftGate_pDark_FairCal", "p_dark": 0.82, "alpha_vlm": 0.555}
    out = vlm_audit.vlm_grounded_brief(
        "DDI_99", "AAAA", "sha99",
        {"numeric_stack": 0.22, "s_vlm_caserag": 1.8},
        "56",
        [{"ddi_id": 10, "cosine_sim": 0.91, "malignant": True, "disease": "mycosis-fungoides", "skin_tone": 56}],
        cache,
        tool_profile=profile,
    )
    assert out["conflict_flag"] is True
    assert len(seen) == 1

    out2 = vlm_audit.vlm_grounded_brief(
        "DDI_99", "AAAA", "sha99",
        {"numeric_stack": 0.22, "s_vlm_caserag": 1.8},
        "56",
        [{"ddi_id": 10, "cosine_sim": 0.91, "malignant": True, "disease": "mycosis-fungoides", "skin_tone": 56}],
        cache,
        tool_profile=profile,
    )
    assert out2 == out
    assert len(seen) == 1


def test_cv5_splits_non_overlapping_and_stratified():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import phase10_ddi_benchmark as bench

    rows = []
    did = 1
    for tone, mal, n in [("12", 0, 159), ("12", 1, 45), ("34", 0, 167), ("34", 1, 73), ("56", 0, 159), ("56", 1, 48)]:
        for _ in range(n):
            rows.append({"DDI_ID": did, "skin_str": tone, "y": mal})
            did += 1
    df = pd.DataFrame(rows)
    folds = bench.build_cv5_splits(df, seed=42)
    assert len(folds) == 5

    all_te = []
    for tr_idx, te_idx in folds:
        tr_set = set(tr_idx.tolist())
        te_set = set(te_idx.tolist())
        assert tr_set.isdisjoint(te_set)
        assert len(tr_set) + len(te_set) == 651
        all_te.extend(te_idx.tolist())
        # Every stratum appears in every test fold
        sub = df.iloc[te_idx]
        assert set(sub["skin_str"]) == {"12", "34", "56"}
        assert set(sub["y"]) == {0, 1}
    assert len(all_te) == 651
    assert set(all_te) == set(range(651))


def test_phase10_api_and_static_page(tmp_path):
    from fastapi.testclient import TestClient
    from skinguard.api import create_app

    client = TestClient(create_app(tmp_path))
    api_resp = client.get("/api/phase10")
    assert api_resp.status_code == 200
    payload = api_resp.json()
    assert payload["ok"] is True
    data = payload["data"]
    for key in (
        "cv5_summary", "cv5_skin_tone_breakdown", "cv5_diagnostics",
        "ddi_benchmark_summary", "top_k_audit_samples", "cases",
        "human_review_counts", "figures",
    ):
        assert key in data
    assert len(data["cv5_summary"]) >= 10
    assert len(data["cases"]) == 90
    assert data["human_review_counts"]["total_cases"] == 90
    assert data["human_review_counts"]["required_total"] > 0
    assert any(u.endswith("fig1_roc_pr_bootstrap.png") for u in data["figures"])

    first_req = next(c for c in data["cases"] if c["human_review_required"])
    post_resp = client.post(
        "/api/phase10/human_review",
        json={"ddi_id": first_req["ddi_id"], "decision": "refer_biopsy", "note": "Clinical biopsy advised"},
    )
    assert post_resp.status_code == 200
    assert post_resp.json()["data"]["decision"] == "refer_biopsy"

    after_resp = client.get("/api/phase10")
    assert after_resp.status_code == 200
    after_data = after_resp.json()["data"]
    assert after_data["human_review_counts"]["reviewed_count"] >= 1
    updated_case = next(c for c in after_data["cases"] if c["ddi_id"] == first_req["ddi_id"])
    assert updated_case["human_review"]["decision"] == "refer_biopsy"
    assert updated_case["human_review"]["note"] == "Clinical biopsy advised"

    exp_resp = client.get("/api/phase10/human_review/export")
    assert exp_resp.status_code == 200
    assert "text/csv" in exp_resp.headers["content-type"]
    assert "skinguard_human_review_queue.csv" in exp_resp.headers["content-disposition"]
    assert str(first_req["ddi_id"]) in exp_resp.text
    assert "refer_biopsy" in exp_resp.text

    page_resp = client.get("/static/phase10.html")
    assert page_resp.status_code == 200
    assert "P10" in page_resp.text

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "/static/phase10.html" in index_resp.text
