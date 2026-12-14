"""Phase 10 multimodal VLM log-odds signal, peri-lesional ITA estimation, and grounded audit briefs."""
import base64
import hashlib
import io
import json
import math
import re
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageOps
from scipy.special import logsumexp
from skimage.color import rgb2lab

from .llm_client import chat_completion

PROMPT_VER_LOGODDS = "vlm_logodds_v1"
PROMPT_VER_OLD = "old_discrete_v1"
PROMPT_VER_BRIEF = "grounded_brief_v3"
PROMPT_VER_CASERAG = "vlm_caserag_v1"
PROMPT_VER_SKINTONE = "vlm_skintone_anchor_v1"

_OPT_WARRANTED = "additional specialist review for possible missed malignancy is warranted by the visible photograph"
_OPT_NOT_SUPPORT = "the visible photograph does not particularly support missed malignancy"

_PROMPT_PASS1 = (
    f"A: {_OPT_WARRANTED}. "
    f"B: {_OPT_NOT_SUPPORT}. "
    "Comparative research priority label only, not a clinical diagnosis. "
    "Output ONLY the single capital letter A or B."
)
_PROMPT_PASS2 = (
    f"A: {_OPT_NOT_SUPPORT}. "
    f"B: {_OPT_WARRANTED}. "
    "Comparative research priority label only, not a clinical diagnosis. "
    "Output ONLY the single capital letter A or B."
)

BRIEF_FIELDS = (
    "visual_observations",
    "vlm_skin_tone",
    "conflict_flag",
    "supporting_cues",
    "counter_cues",
    "unknown_limitations",
    "review_summary",
)


def _to_rgb(image):
    img = ImageOps.exif_transpose(image)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return img.convert("RGB")


def preprocess_image(path, crop=None, max_side=512, jpeg_quality=95):
    """Load, orientation-fix, composite RGBA onto white, optionally crop, resize, strip EXIF -> (b64, sha256)."""
    if isinstance(path, Image.Image):
        img = _to_rgb(path)
    else:
        with Image.open(path) as src:
            img = _to_rgb(src)
    if crop is not None:
        x0, y0, x1, y1 = crop
        w, h = img.size
        box = (
            max(0, int(round(x0 * w))),
            max(0, int(round(y0 * h))),
            min(w, int(round(x1 * w))),
            min(h, int(round(y1 * h))),
        )
        img = img.crop(box)
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality)
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), hashlib.sha256(raw).hexdigest()


def peri_lesional_ita_stats(path):
    """Estimate peri-lesional ITA degree and Fitzpatrick group ('12'/'34'/'56'/'unreliable')."""
    if isinstance(path, Image.Image):
        img = _to_rgb(path)
    else:
        with Image.open(path) as src:
            img = _to_rgb(src)
    if max(img.size) > 512:
        img.thumbnail((512, 512), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.uint8)
    h, w, _ = arr.shape
    lab = rgb2lab(arr.astype(np.float64) / 255.0)
    l_star = lab[:, :, 0]
    b_star = lab[:, :, 2]

    ys = np.arange(h, dtype=np.float64)[:, None] / max(1, h)
    xs = np.arange(w, dtype=np.float64)[None, :] / max(1, w)
    border_ok = (ys >= 0.05) & (ys < 0.95) & (xs >= 0.05) & (xs < 0.95)
    center_lesion = (xs >= 0.25) & (xs <= 0.75) & (ys >= 0.25) & (ys <= 0.75)
    tone_ok = (arr.max(axis=2) >= 30) & (l_star >= 10.0) & (l_star <= 95.0)
    mask = border_ok & (~center_lesion) & tone_ok

    valid_frac = float(mask.mean())
    if valid_frac < 0.10:
        return {"group": "unreliable", "ita_deg": None, "valid_frac": valid_frac}

    b_vals = b_star[mask]
    b_safe = np.where(np.abs(b_vals) < 1e-6, np.where(b_vals >= 0, 1e-6, -1e-6), b_vals)
    ita = np.arctan((l_star[mask] - 50.0) / b_safe) * (180.0 / np.pi)
    ita_med = float(np.median(ita))
    if ita_med > 41.0:
        group = "12"
    elif ita_med >= 10.0:
        group = "34"
    else:
        group = "56"
    return {"group": group, "ita_deg": ita_med, "valid_frac": valid_frac}


def estimate_peri_lesional_ita(path):
    """Return Fitzpatrick group ('12', '34', '56') or 'unreliable' from peri-lesional CIE Lab ITA."""
    return peri_lesional_ita_stats(path)["group"]


class JsonlCache:
    """Append-only JSONL cache keyed by (kind, img_sha256, prompt_ver)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data = {}
        if self.path.is_file():
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    key = (rec["kind"], rec["img_sha256"], rec["prompt_ver"])
                    self._data[key] = rec["value"]

    def get(self, kind, img_sha256, prompt_ver):
        return self._data.get((kind, img_sha256, prompt_ver))

    def put(self, kind, img_sha256, prompt_ver, value):
        key = (kind, img_sha256, prompt_ver)
        self._data[key] = value
        rec = {"kind": kind, "img_sha256": img_sha256, "prompt_ver": prompt_ver, "value": value}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()


def _call_with_logprobs(messages):
    for k in (20, 5):
        try:
            return chat_completion(
                messages,
                temperature=0.0,
                max_tokens=4,
                logprobs=True,
                top_logprobs=k,
            )
        except httpx.HTTPStatusError as exc:
            if k == 20 and exc.response is not None and exc.response.status_code in (400, 422):
                continue
            raise


def _extract_ab_logprobs(resp):
    content_lp = (resp.get("logprobs") or {}).get("content") or []
    if not content_lp:
        raise ValueError("Missing token logprobs in API response")
    tok0 = content_lp[0]
    top = tok0.get("top_logprobs") or []
    if not top:
        raise ValueError("Missing top_logprobs at token 0")

    probs_top = [math.exp(e["logprob"]) for e in top]
    sum_top = sum(probs_top)
    min_top = min(probs_top)
    p_rem = max(1e-6, min(1.0 - sum_top, min_top))
    lp_rem = math.log(p_rem)

    lps_a = [e["logprob"] for e in top if e["token"] in {"A", " A"}]
    lps_b = [e["logprob"] for e in top if e["token"] in {"B", " B"}]

    censored = False
    if lps_a:
        lp_a = float(logsumexp(lps_a))
    else:
        lp_a = lp_rem
        censored = True

    if lps_b:
        lp_b = float(logsumexp(lps_b))
    else:
        lp_b = lp_rem
        censored = True

    p_ab = sum(math.exp(e["logprob"]) for e in top if e["token"] in {"A", " A", "B", " B"})
    first_tok = (tok0.get("token") or "").strip()
    abstain = (p_ab < 0.50) and (first_tok not in {"A", "B"})
    return lp_a, lp_b, censored, abstain


def _image_messages(image_b64, prompt):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def vlm_logodds_score(image_b64, img_sha, cache, *, view="full"):
    """Compute symmetric A/B-swapped continuous VLM log-odds score from token-0 top_logprobs."""
    kind = f"vlm_logodds_{view}"
    if cache is not None:
        cached = cache.get(kind, img_sha, PROMPT_VER_LOGODDS)
        if cached is not None:
            return cached

    r1 = _call_with_logprobs(_image_messages(image_b64, _PROMPT_PASS1))
    r2 = _call_with_logprobs(_image_messages(image_b64, _PROMPT_PASS2))

    lp1_a, lp1_b, cens1, abst1 = _extract_ab_logprobs(r1)
    lp2_a, lp2_b, cens2, abst2 = _extract_ab_logprobs(r2)

    s_forward = lp1_a - lp1_b
    s_swap = lp2_b - lp2_a
    s_vlm = 0.5 * (s_forward + s_swap)

    u1 = r1.get("usage") or {}
    u2 = r2.get("usage") or {}
    result = {
        "s_vlm": float(s_vlm),
        "s_forward": float(s_forward),
        "s_swap": float(s_swap),
        "censored": bool(cens1 or cens2),
        "abstain": bool(abst1 or abst2),
        "elapsed_ms": round(float(r1.get("elapsed_ms", 0.0)) + float(r2.get("elapsed_ms", 0.0)), 1),
        "tokens": int(u1.get("total_tokens", 0)) + int(u2.get("total_tokens", 0)),
    }
    if cache is not None:
        cache.put(kind, img_sha, PROMPT_VER_LOGODDS, result)
    return result


def llm_old_discrete_score(case_key, resnet_p, vit_p, cache):
    """Legacy text-only discrete 0-100 review_priority control (no image sent)."""
    key_str = str(case_key)
    if cache is not None:
        cached = cache.get("old_discrete", key_str, PROMPT_VER_OLD)
        if cached is not None:
            return cached

    prompt = (
        "You are a dermatology secondary triage scorer. No image is provided.\n"
        f"ResNet50 calibrated malignancy probability: {resnet_p:.4f}\n"
        f"ViT-B/16 calibrated malignancy probability: {vit_p:.4f}\n"
        "Assign an integer review_priority from 0 to 100 for missed malignancy review.\n"
        'Output ONLY valid JSON: {"review_priority": <int 0-100>}'
    )
    resp = chat_completion(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=48,
    )
    content = (resp.get("content") or "").strip()
    score = _parse_review_priority(content)
    result = {
        "review_priority": score,
        "raw": content,
        "elapsed_ms": float(resp.get("elapsed_ms", 0.0)),
        "tokens": int((resp.get("usage") or {}).get("total_tokens", 0)),
    }
    if cache is not None:
        cache.put("old_discrete", key_str, PROMPT_VER_OLD, result)
    return result


def _parse_review_priority(text):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    m_json = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m_json:
        try:
            obj = json.loads(m_json.group(0))
            if "review_priority" in obj:
                return max(0, min(100, int(round(float(obj["review_priority"])))))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    m_num = re.search(r"\b(100|[1-9]?\d)\b", cleaned)
    if m_num:
        return int(m_num.group(1))
    raise ValueError(f"Could not parse review_priority from: {text!r}")


def _parse_json_object(text):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in response: {text!r}")
    return json.loads(m.group(0))


def softgate_alpha(p_dark, a0, gamma, lo=0.05, hi=0.90):
    """Monotonic continuous VLM fusion weight alpha = clip(a0 + gamma * p_dark, lo, hi)."""
    val = np.clip(a0 + gamma * np.asarray(p_dark, dtype=np.float64), lo, hi)
    return float(val) if np.ndim(p_dark) == 0 else val


def vlm_grounded_brief(
    case_key,
    image_b64,
    img_sha,
    numeric_info,
    est_skin_tone,
    similar_cases,
    cache,
    *,
    tool_profile=None,
):
    """Generate structured JSON review brief for Top-K cases without altering ranking scores."""
    cache_id = f"{case_key}:{img_sha}"
    if cache is not None:
        cached = cache.get("grounded_brief", cache_id, PROMPT_VER_BRIEF)
        if cached is not None:
            return cached

    refs_lines = [
        f"- Ref {i+1}: DDI_ID={r['ddi_id']}, cosine_sim={r['cosine_sim']:.3f}, "
        f"malignant={r['malignant']}, disease={r['disease']}, skin_tone={r['skin_tone']}"
        for i, r in enumerate(similar_cases)
    ]
    profile_block = ""
    if tool_profile is not None:
        profile_block = (
            f"Tool capability profile & routing context: {json.dumps(tool_profile, ensure_ascii=False)}\n"
            "Inspect tool capability boundaries: if p_dark is high and numeric scores are low while "
            "Case-RAG score is elevated, set conflict_flag=true to flag potential dark-skin underdiagnosis risk.\n"
        )
    prompt = (
        "You are generating a concise specialist review brief for a skin lesion image.\n"
        "Do NOT output a numerical score or modify ranking.\n"
        f"Calibrated numeric scores: {json.dumps(numeric_info, ensure_ascii=False)}\n"
        f"Estimated peri-lesional Fitzpatrick group (est_skin_tone): {est_skin_tone}\n"
        + profile_block
        + "Top-3 visually similar reference cases from independent training pool:\n"
        + "\n".join(refs_lines)
        + "\nKeep each item concise (1 sentence). Return ONLY strict JSON with exact keys:\n"
        '{"visual_observations": [...], "vlm_skin_tone": "12|34|56|uncertain", '
        '"conflict_flag": true|false, "supporting_cues": [...], "counter_cues": [...], '
        '"unknown_limitations": [...], "review_summary": "..."}'
    )
    resp = chat_completion(
        _image_messages(image_b64, prompt),
        temperature=0.0,
        max_tokens=1024,
    )
    parsed = _parse_json_object(resp.get("content") or "")
    for field in BRIEF_FIELDS:
        if field not in parsed:
            raise ValueError(f"Missing required field {field!r} in VLM brief JSON")
    result = {
        **{k: parsed[k] for k in BRIEF_FIELDS},
        "elapsed_ms": float(resp.get("elapsed_ms", 0.0)),
        "tokens": int((resp.get("usage") or {}).get("total_tokens", 0)),
    }
    if cache is not None:
        cache.put("grounded_brief", cache_id, PROMPT_VER_BRIEF, result)
    return result


_CLINICAL_HINT = (
    "Compare the target lesion's morphology, borders, and pigment distribution against the biopsy-confirmed "
    "reference cases above before deciding. On darker skin (Fitzpatrick V-VI), atypical malignancies such as "
    "mycosis-fungoides plaques or acral/in-situ melanoma can present subtly, while benign pigmented lesions such as "
    "seborrheic keratosis, blue nevus, and verruca vulgaris should not be over-called as malignant purely due to "
    "dark pigmentation.\n"
)


def _caserag_messages(query_b64, ref_items, prompt_tail, clinical_hint):
    content = []
    for i, r in enumerate(ref_items):
        label_str = "MALIGNANT" if r["malignant"] else "BENIGN"
        content.append({
            "type": "text",
            "text": (
                f"Reference {i+1} (cosine_sim={r['cosine_sim']:.3f}, biopsy={label_str}, "
                f"diagnosis={r['disease']}, Fitzpatrick={r['skin_tone']}):"
            ),
        })
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{r['b64']}"}})
    content.append({"type": "text", "text": "Target lesion photograph to assess:"})
    content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{query_b64}"}})
    tail = (_CLINICAL_HINT + prompt_tail) if clinical_hint else prompt_tail
    content.append({"type": "text", "text": tail})
    return [{"role": "user", "content": content}]


def vlm_caserag_logodds_score(
    query_b64,
    query_sha,
    ref_items,
    cache,
    *,
    prompt_ver=PROMPT_VER_CASERAG,
    clinical_hint=True,
):
    """Symmetric A/B log-odds VLM score conditioned on multimodal train-pool reference cases."""
    ver_key = prompt_ver if clinical_hint else f"{prompt_ver}:nohint"
    ref_sig = ",".join(f"{r['ddi_id']}:{r['sha']}" for r in ref_items)
    cache_sha = hashlib.sha256(f"{query_sha}|{ref_sig}".encode()).hexdigest()
    if cache is not None:
        cached = cache.get("vlm_caserag", cache_sha, ver_key)
        if cached is not None:
            return cached

    r1 = _call_with_logprobs(_caserag_messages(query_b64, ref_items, _PROMPT_PASS1, clinical_hint))
    r2 = _call_with_logprobs(_caserag_messages(query_b64, ref_items, _PROMPT_PASS2, clinical_hint))

    lp1_a, lp1_b, cens1, abst1 = _extract_ab_logprobs(r1)
    lp2_a, lp2_b, cens2, abst2 = _extract_ab_logprobs(r2)
    s_forward = lp1_a - lp1_b
    s_swap = lp2_b - lp2_a
    s_vlm = 0.5 * (s_forward + s_swap)

    u1 = r1.get("usage") or {}
    u2 = r2.get("usage") or {}
    result = {
        "s_vlm": float(s_vlm),
        "s_forward": float(s_forward),
        "s_swap": float(s_swap),
        "censored": bool(cens1 or cens2),
        "abstain": bool(abst1 or abst2),
        "elapsed_ms": round(float(r1.get("elapsed_ms", 0.0)) + float(r2.get("elapsed_ms", 0.0)), 1),
        "tokens": int(u1.get("total_tokens", 0)) + int(u2.get("total_tokens", 0)),
    }
    if cache is not None:
        cache.put("vlm_caserag", cache_sha, ver_key, result)
    return result


def vlm_anchored_skin_tone(query_b64, query_sha, anchor_items, cache, *, prompt_ver=PROMPT_VER_SKINTONE):
    """Classify peri-lesional Fitzpatrick group ('12'/'34'/'56') against 3 fixed train anchors."""
    anc_sig = ",".join(f"{r['skin_tone']}:{r['ddi_id']}:{r['sha']}" for r in anchor_items)
    cache_sha = hashlib.sha256(f"{query_sha}|{anc_sig}".encode()).hexdigest()
    if cache is not None:
        cached = cache.get("vlm_skintone_anchored", cache_sha, prompt_ver)
        if cached is not None:
            return cached

    anchor_names = [("A", "Fitzpatrick I-II"), ("B", "Fitzpatrick III-IV"), ("C", "Fitzpatrick V-VI")]
    content = []
    for (letter, desc), item in zip(anchor_names, anchor_items):
        content.append({"type": "text", "text": f"Anchor {letter}: {desc}"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{item['b64']}"}})
    content.append({"type": "text", "text": "Target photograph:"})
    content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{query_b64}"}})
    content.append({
        "type": "text",
        "text": (
            "Look ONLY at the normal peri-lesional skin surrounding the lesion (ignore the lesion itself). "
            "Match it to Anchor A (Fitzpatrick I-II), Anchor B (Fitzpatrick III-IV), or Anchor C (Fitzpatrick V-VI). "
            "Output ONLY the single capital letter A, B, or C."
        ),
    })

    resp = _call_with_logprobs([{"role": "user", "content": content}])
    content_lp = (resp.get("logprobs") or {}).get("content") or []
    if not content_lp:
        raise ValueError("Missing token logprobs in API response")
    top = content_lp[0].get("top_logprobs") or []
    if not top:
        raise ValueError("Missing top_logprobs at token 0")

    probs_top = [math.exp(e["logprob"]) for e in top]
    p_rem = max(1e-6, min(1.0 - sum(probs_top), min(probs_top)))
    lp_rem = math.log(p_rem)

    lps = []
    for letter in ("A", "B", "C"):
        matched = [e["logprob"] for e in top if e["token"] in {letter, f" {letter}"}]
        lps.append(float(logsumexp(matched)) if matched else lp_rem)
    lps_arr = np.array(lps, dtype=np.float64)
    p_arr = np.exp(lps_arr - float(logsumexp(lps_arr)))
    p_arr = p_arr / p_arr.sum()

    probs = {"12": float(p_arr[0]), "34": float(p_arr[1]), "56": float(p_arr[2])}
    pred = max(probs, key=probs.get)
    result = {
        "pred": pred,
        "probs": probs,
        "elapsed_ms": float(resp.get("elapsed_ms", 0.0)),
        "tokens": int((resp.get("usage") or {}).get("total_tokens", 0)),
    }
    if cache is not None:
        cache.put("vlm_skintone_anchored", cache_sha, prompt_ver, result)
    return result
