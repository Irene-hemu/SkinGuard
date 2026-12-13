"""Minimal OpenAI-compatible chat client for the Qwen-3.8 test endpoint.

Reads credentials from the environment or the project-root ``.env``. This is a
thin probe used by ``scripts/test_qwen_api.py``; it does not touch the canonical
phase2 ledger. ``messages`` is forwarded verbatim, so plain text and multimodal
content arrays both work, and ``logprobs`` can be requested and returned.
"""
import os
import time
from pathlib import Path

import httpx

PROJECT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT / ".env"


def load_env(path=None):
    """Load ``KEY=VALUE`` pairs from ``path`` (default ``ENV_FILE``)."""
    if path is None:
        path = ENV_FILE
    if not Path(path).is_file():
        return {}
    values = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def settings():
    env = load_env()
    return {
        "base": os.environ.get("SKINGUARD_API_BASE") or env.get("SKINGUARD_API_BASE", ""),
        "model": os.environ.get("SKINGUARD_API_MODEL") or env.get("SKINGUARD_API_MODEL", ""),
        "key": os.environ.get("SKINGUARD_API_KEY") or env.get("SKINGUARD_API_KEY", ""),
    }


def chat_completion(messages, *, model=None, temperature=0.0, max_tokens=512, timeout=30.0,
                    logprobs=False, top_logprobs=None):
    """POST ``{base}/chat/completions`` and return content, model, usage, elapsed_ms, logprobs.

    ``messages`` is forwarded verbatim, so plain text and multimodal content
    arrays (``{"type": "image_url", ...}``) both work unchanged.
    """
    config = settings()
    base, model, key = config["base"], model or config["model"], config["key"]
    if not base or not model or not key:
        raise RuntimeError("SKINGUARD_API_BASE / SKINGUARD_API_MODEL / SKINGUARD_API_KEY not configured")
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if logprobs:
        payload["logprobs"] = True
        if top_logprobs is not None:
            payload["top_logprobs"] = top_logprobs
    started = time.perf_counter()
    with httpx.Client(timeout=timeout, trust_env=False) as client:
        response = client.post(f"{base.rstrip('/')}/chat/completions", json=payload,
                               headers={"Authorization": f"Bearer {key}"})
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    response.raise_for_status()
    body = response.json()
    choice = body["choices"][0]
    return {
        "content": (choice.get("message") or {}).get("content") or "",
        "model": body.get("model"),
        "usage": body.get("usage") or {},
        "elapsed_ms": elapsed_ms,
        "id": body.get("id"),
        "logprobs": choice.get("logprobs"),
    }
