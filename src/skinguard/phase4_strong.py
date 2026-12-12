"""Frozen R1 Boundary comparator shared by the reference replay and browser."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .data import digest
from .runtime import SECOND, tie
from .store import Problem

STRONG_POLICY = "P4-strong-boundary"
STRONG_MODE = "real_local_preregistered_comparator"
HEAD_PATH = Path("phase4/r1_boundary_head.json")


def export_heads(profile):
    heads = {}
    for name, mask in (("base", ()), ("dino", (SECOND,))):
        standard, logistic = profile.heads[mask].steps
        scaler, model = standard[1], logistic[1]
        heads[name] = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                       "coef": model.coef_[0].tolist(), "bias": float(model.intercept_[0])}
    return heads


def predict_score(heads, case):
    if case["base"] != 0:
        return case["p"]
    observed = case["observations"].get(SECOND)
    enabled = observed and observed["status"] == "ok" and SECOND not in case["excluded"]
    features = [case["logit"], observed["score"], observed["logit"]] if enabled else [case["logit"]]
    head = heads["dino" if enabled else "base"]
    scaled = (np.asarray(features) - head["mean"]) / head["scale"]
    return float(expit(np.dot(scaled, head["coef"]) + head["bias"]))


def boundary_cases(cases, k):
    ranked = sorted((c for c in cases if c["base"] == 0),
                    key=lambda row: (-row["risk"], tie(row["id"])))
    if not k:
        return []
    boundary = ranked[k - 1]["risk"]
    return sorted(ranked, key=lambda row: abs(row["risk"] - boundary))


def strong_lock():
    path = Path(__file__).resolve().parents[2] / "phase4/policies/strong_web_lock.json"
    data = path.read_bytes()
    return json.loads(data), digest(data)


def load_locked_head(root):
    from .vision import tool_version

    lock, lock_hash = strong_lock()
    head = root / HEAD_PATH
    try:
        head_bytes = head.read_bytes()
        versions_match = (digest(head_bytes) == lock["head_sha256"]
                          and tool_version(root, SECOND) == lock["dino_tool_version"]
                          and digest((root / "models/predictions.json").read_bytes()) == lock["predictions_sha256"])
    except OSError:
        versions_match = False
    if not versions_match:
        raise Problem("PHASE4_STRONG_ARTIFACT", "R1 对照模型、基础预测或 DINO 工具与锁不一致", 409)
    return json.loads(head_bytes), lock_hash
