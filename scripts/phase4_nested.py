"""Strictly group-nested development evaluation on frozen encoder features."""
import argparse
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit

from skinguard.data import digest, load_json, write_json
from skinguard.phase3_monet import (MONET, REVISION, assets_directory, load_encoder,
                                    observation, provenance)
from skinguard.phase4_development import DEV_ROLES, group_folds, main_budget, verify_roles
from skinguard.phase4_value import numeric_observation
from skinguard.risk import head
from skinguard.runtime import SECOND, tie
from skinguard.vision import calibration_point, get_embeddings, manifest_row, read_image

LOCK_NAME = "policies/nested_development_lock.json"


def inputs(root, lock):
    roles = {role: load_json(root / "data/truth" / f"{role}.json") for role in DEV_ROLES}
    verify_roles(roles)
    cohort = {r["id"]: r | {"role": role} for role, rows in roles.items() for r in rows}
    if list(lock["dataset_roles"]) != list(DEV_ROLES) or len(cohort) != lock["expected_n"]:
        raise ValueError("Wrong development dataset")
    return cohort


def by_indices(rows, assignment, indices):
    return [r for r in rows if assignment[r["id"]] in indices]


def train_and_score(vectors, fit, cal, hold):
    verify_roles({"fit": fit, "calibration": cal, "score": hold})
    stack = lambda rows: np.stack([vectors[row["id"]] for row in rows])
    model = head().fit(stack(fit), [row["y"] for row in fit])
    cal_stats = calibration_point(model.decision_function(stack(cal)), np.array([row["y"] for row in cal]))
    logits = model.decision_function(stack(hold))
    score = expit(logits / cal_stats["temperature"])
    return {row["id"]: (float(p), float(logit), int(p >= cal_stats["threshold"]))
            for row, p, logit in zip(hold, score, logits, strict=True)}, cal_stats


def prepare(root, out, lock, lock_sha):
    start = perf_counter()
    cohort = inputs(root, lock)
    y = {key: row["y"] for key, row in cohort.items()}
    rows = list(cohort.values())
    encoders = {kind: get_embeddings(root, kind)["values"] for kind in ("base", "second")}
    if any(not set(cohort) <= values.keys() for values in encoders.values()):
        raise ValueError("Development embeddings are incomplete")
    outer = group_folds(rows, y, count=lock["outer_folds"])
    outer_ids = set(range(lock["outer_folds"]))
    inner_ids = set(range(lock["inner_folds"]))
    plan, proof = {}, []
    for f in sorted(outer_ids):
        development = by_indices(rows, outer, outer_ids - {f})
        hold = by_indices(rows, outer, {f})
        inner = group_folds(development, y, count=lock["inner_folds"])
        oof = {}
        inner_summary = []

        def predictions(fit, cal, evaluate):
            output = {kind: train_and_score(vects, fit, cal, evaluate) for kind, vects in encoders.items()}
            base, bcal = output["base"]
            second, dcal = output["second"]
            cases = {key: {"id": key, "p": b[0], "logit": b[1], "base": b[2],
                           "second": list(second[key][:2])} for key, b in base.items()}
            return cases, {"fit_n": len(fit), "calibration_n": len(cal), "score_n": len(evaluate),
                           "fit_components": len({r["cluster"] for r in fit}),
                           "cal_components": len({r["cluster"] for r in cal}),
                           "score_components": len({r["cluster"] for r in evaluate}),
                           "base_threshold": bcal["threshold"], "dino_threshold": dcal["threshold"]}

        for i in sorted(inner_ids):
            c = (i+1) % lock["inner_folds"]
            held_inner = by_indices(development, inner, {i})
            inner_cal = by_indices(development, inner, {c})
            inner_fit = by_indices(development, inner, inner_ids - {i, c})
            verify_roles({"fit": inner_fit, "calibration": inner_cal, "risk_prediction": held_inner, "outer": hold})
            rec, counts = predictions(inner_fit, inner_cal, held_inner)
            if set(rec) & oof.keys():
                raise ValueError("An inner case was scored more than once")
            oof.update(rec)
            inner_summary.append({"fold": i, **counts, "inner_fn": sum(y[k] for k, r in rec.items() if r["base"] == 0)})
        if len(oof) != len(development):
            raise ValueError("Risk train cases require component-excluded predictions")
        held, counts = predictions(by_indices(development, inner, inner_ids-{0}),
                                   by_indices(development, inner, {0}), hold)
        n = sum(row["base"] == 0 for row in held.values())
        k, b = main_budget(n)
        plan[str(f)] = {"risk_oof": oof, "outer_hold": held, "inner_fold_by_id": inner}
        proof.append({"outer_fold": f, "outer_train": len(oof), "outer_eval": len(held), "n": n,
                      "k": k, "b": b, "outer_fit_cal": counts, "inner": inner_summary})
    if set().union(*(set(p["outer_hold"]) for p in plan.values())) != set(cohort):
        raise ValueError("Outer folds must score each development case exactly once")
    private = root / "phase4"
    path = private / "nested_predictions.json"
    write_json(path, {"lock_sha256": lock_sha, "folds": plan})
    path.chmod(0o600)
    needed = {key for section in plan.values() for name in ("risk_oof", "outer_hold")
              for key, row in section[name].items() if row["base"] == 0}
    write_json(out / "dev_splits/nested_manifest.json",
               {"lock_sha256": lock_sha, "predictions_sha256": digest(path.read_bytes()),
                "cases": len(cohort), "unique_initial_negatives_in_inner_or_outer": len(needed),
                "case_ids_public": False, "actual_classifier_image_forwards": 0, "folds": proof,
                "wall_seconds": perf_counter()-start})
    print(f"Nested prediction preparation: {len(cohort)} development cases; {len(needed)} need MONET", flush=True)


def bank(root, out, lock, lock_sha):
    start = perf_counter()
    private = root / "phase4"
    manifest = load_json(out / "dev_splits/nested_manifest.json")
    path = private / "nested_predictions.json"
    if manifest["lock_sha256"] != lock_sha or digest(path.read_bytes()) != manifest["predictions_sha256"]:
        raise ValueError("Nested predictions are unregistered")
    predictions = load_json(path)["folds"]
    keys = {key for fold in predictions.values() for role in ("risk_oof", "outer_hold")
            for key, case in fold[role].items() if case["base"] == 0}
    cohort = inputs(root, lock)
    if not keys <= cohort.keys():
        raise ValueError("MONET sample includes cases outside development")
    observations = {}
    counts = {"physical_forwards": 0, "cache_hits": 0, "unavailable": 0}
    for index, key in enumerate(sorted(keys, key=tie), 1):
        row = manifest_row(root, key)
        if row["split"] != cohort[key]["role"]:
            raise ValueError("Image role disagrees with development group")
        image_version = row["file_hash"]
        hash_key = digest("||".join((image_version, REVISION, provenance()["registry_sha256"],
                                   "whole-image-v1")).encode())
        historical = root / "phase3/monet_observations" / f"{hash_key}.json"
        own = private / "tool_cache/monet" / f"{hash_key}.json"
        cached = own if own.is_file() else historical
        if cached.is_file():
            payload = load_json(cached)
            if payload.get("image_version") != image_version:
                raise ValueError("MONET cache image version mismatch")
            counts["cache_hits"] += 1
        else:
            image = read_image(row)
            if min(image.size) < 224:
                counts["unavailable"] += 1
                observations[key] = None
                continue
            encoder = load_encoder(assets_directory(root))
            scores = encoder.score(image)
            if not all(map(isfinite, scores)):
                raise ValueError("MONET scores are non-finite")
            payload = observation(image_version, scores)
            write_json(own, payload)
            counts["physical_forwards"] += 1
        observations[key] = numeric_observation(MONET, payload)
        if index % 50 == 0:
            print(f"Nested MONET {index}/{len(keys)}; {counts}", flush=True)
    result = private / "nested_monet.json"
    write_json(result, observations)
    result.chmod(0o600)
    write_json(out / "tool_value/nested_bank.json",
               {"lock_sha256": lock_sha, "bank_sha256": digest(result.read_bytes()),
                "cases": len(keys), "counts": counts, "remote_requests": 0,
                "wall_seconds": perf_counter()-start})
    print(f"Nested MONET complete: {len(keys)}; {counts}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "bank"])
    parser.add_argument("--root", type=Path, default=Path(".runtime"))
    parser.add_argument("--out", type=Path, default=Path("phase4"))
    args = parser.parse_args()
    state = load_json(args.out / "state.json")
    lock_path = args.out / LOCK_NAME
    lock_sha = digest(lock_path.read_bytes())
    if state["active_gate"] != "P4-2" or state["nested_lock_hash"] != lock_sha:
        raise ValueError("The nested development protocol must be the current locked action")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    {"prepare": prepare, "bank": bank}[args.stage](args.root, args.out, load_json(lock_path), lock_sha)
