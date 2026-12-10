"""Fit observed-mask risks and out-of-fold action reward proxies."""
import itertools
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import SEED, digest, load_json, write_json
from .runtime import SECOND, STABILITY
from .vision import cached_artifact, real_cases, real_tool, save_joblib, tool_version

TOOLS = (SECOND, STABILITY)
MASKS = ((), (SECOND,), (STABILITY,), TOOLS)


def visible(case):
    return {action: observation for action, observation in case["observations"].items()
            if action not in case["excluded"] and observation["status"] == "ok"}


def features(case, mask):
    quality = case["quality"]
    output = [case["logit"], np.log1p(quality["blur"]), quality["over"], quality["under"], quality["aspect"]]
    observed = visible(case)
    for action in mask:
        obs = observed[action]
        if action == SECOND:
            output.extend((obs["logit"], obs["delta"]))
        else:
            output.extend((obs["std"], obs["max_delta"]))
    return output


def head():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000))


def fit_mask(rows, labels, groups):
    for n_folds in (3, 2):
        folds = list(StratifiedGroupKFold(n_folds, shuffle=True, random_state=SEED).split(rows, labels, groups))
        if all(np.bincount(labels[train], minlength=2).min() >= 5 for train, _ in folds):
            oof = np.empty(len(rows))
            for train, valid in folds:
                oof[valid] = head().fit(rows[train], labels[train]).predict_proba(rows[valid])[:,1]
            return head().fit(rows, labels), oof, n_folds
    return None, None, None


def version(root):
    return tuple(tool_version(root, action) for action in TOOLS)


def train_risk(root, progress):
    truth = {row["id"]: row for row in load_json(root / "data" / "truth" / "riskfit.json")}
    cases = {case["id"]: case for case in real_cases(root, "riskfit") if case["p"] is not None}
    failures = {}
    for index, (id_, case) in enumerate(cases.items(), 1):
        for action in TOOLS:
            try:
                case["observations"][action] = real_tool(root, case, action)
            except Exception as exc:
                code = getattr(exc, "code", type(exc).__name__)
                failures[code] = failures.get(code, 0) + 1
        if index % 6 == 0:
            progress(index, len(cases))
    heads = {}
    oof_map = {}
    report = {"masks": {}, "gains": {}, "tool_failures": failures}
    for mask in MASKS:
        ids = [id_ for id_, case in cases.items() if all(action in visible(case) for action in mask)]
        labels = np.array([truth[id_]["y"] for id_ in ids], dtype=int)
        stats = {"n": len(ids), "positives": int(labels.sum()), "negatives": len(ids)-int(labels.sum())}
        if len(ids) and np.bincount(labels, minlength=2).min() >= 10:
            rows = np.array([features(cases[id_], mask) for id_ in ids])
            groups = [truth[id_]["cluster"] for id_ in ids]
            fitted, oof, folds = fit_mask(rows, labels, groups)
            if fitted is not None:
                heads[mask] = fitted
                oof_map[mask] = dict(zip(ids, oof))
                stats.update(folds=folds, oof_brier=float(brier_score_loss(labels,oof)),
                             oof_nll=float(log_loss(labels,oof,labels=[0,1])))
        report["masks"]["+".join(mask) or "none"] = stats
    gains = {}
    for mask, action in itertools.product(MASKS, TOOLS):
        after = tuple(tool for tool in TOOLS if tool in mask or tool == action)
        if action in mask or mask not in oof_map or after not in oof_map:
            continue
        ids = sorted(oof_map[mask].keys() & oof_map[after].keys())
        labels = np.array([truth[id_]["y"] for id_ in ids], dtype=int)
        if np.bincount(labels, minlength=2).min() < 15:
            continue
        x = [features(cases[id_], mask) for id_ in ids]
        target = [(truth[id_]["y"] - oof_map[mask][id_])**2 -
                  (truth[id_]["y"] - oof_map[after][id_])**2 for id_ in ids]
        gains[mask,action] = make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(x,target)
        report["gains"][("+".join(mask) or "none") + " → " + action] = {
            "n": len(ids), "mean_proxy_gain": float(np.mean(target)),
        }
    paired = [c for c in cases.values() if SECOND in visible(c)]
    base_error = [int(c["base"] != truth[c["id"]]["y"]) for c in paired]
    second_error = [int((visible(c)[SECOND]["score"] >= .5) != truth[c["id"]]["y"]) for c in paired]
    report["second_error_correlation"] = float(np.corrcoef(base_error,second_error)[0,1]) if (
        len(set(base_error)) > 1 and len(set(second_error)) > 1) else None
    path = root / "models" / "risk.joblib"
    save_joblib(path, {"heads": heads, "gains": gains, "version": version(root)})
    report["artifact_hash"] = digest(path.read_bytes())
    write_json(root / "models" / "risk_report.json", report)
    progress(len(cases), len(cases))
    return report


def artifact(root):
    path = root / "models" / "risk.joblib"
    if not path.exists():
        return None
    state = cached_artifact(path.resolve(), path.stat().st_mtime_ns)
    return state if state["version"] == version(root) else None


def score_case(root, case, *, empty=False):
    state = artifact(root)
    if state and case["p"] is not None and not case.get("exploratory_roi"):
        observed = {} if empty else visible(case)
        for mask in reversed(MASKS):
            if mask in state["heads"] and all(action in observed for action in mask):
                score = state["heads"][mask].predict_proba([features(case, mask)])[0,1]
                return float(score), "+".join(mask) or "r_empty"
    return case["p"], "fallback_base"


def gain_function(root):
    state = artifact(root)
    if not state or not state["gains"]:
        return None
    def gain(case, action):
        observed = visible(case)
        mask = tuple(tool for tool in TOOLS if tool in observed)
        model = state["gains"].get((mask, action))
        return float(model.predict([features(case,mask)])[0]) if model else 0.
    return gain
