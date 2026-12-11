"""Execute a locked, development-only central-crop tool screen."""

from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from phase4_value import cal_stats, interval, replay
from skinguard.data import digest, load_json, write_json
from skinguard.evaluation import metrics
from skinguard.phase4_crop import controlled_crop, read_crop_score
from skinguard.phase4_development import evaluate, main_budget
from skinguard.phase4_medical import overlay_runtime
from skinguard.phase4_value import RiskProfile, numeric_observation
from skinguard.runtime import CROP, SECOND
from skinguard.vision import manifest_row, real_cases, real_tool


ROOT = Path(".runtime")
OUT = Path("phase4")
LOCK = OUT / "policies/center_crop_development_lock.json"
CROP_BANK = ROOT / "phase4/center_crop_bank.json"
BANK_RECEIPT = OUT / "tool_value/center_crop_bank_receipt.json"


def collect(cases, lock_sha):
    weight_sha = digest((ROOT / "models/base.joblib").read_bytes())
    if CROP_BANK.is_file() and BANK_RECEIPT.is_file():
        receipt = load_json(BANK_RECEIPT)
        if (receipt["lock_sha256"] != lock_sha
                or receipt.get("frozen_base_weights_sha256") != weight_sha
                or receipt["bank_sha256"] != digest(CROP_BANK.read_bytes())):
            raise ValueError("Archived crop measurements do not match the lock")
        return load_json(CROP_BANK), receipt
    start = perf_counter()
    runtime = overlay_runtime(ROOT.resolve())
    raw = {}
    counts = Counter()
    for role, rows in cases.items():
        for case_id, case in rows.items():
            image = manifest_row(ROOT, case_id)
            roi = controlled_crop(image["dimensions"], case.get("modality", "clinical_photo"))
            record = {"input_sha256": image["file_hash"], "roi": roi, "role": role}
            if roi is None:
                counts["ineligible_geometry"] += 1
                record["observation"] = {"status": "unavailable"}
            else:
                result = real_tool(runtime, case | {"roi": roi}, CROP)
                record["observation"] = result
                counts["eligible"] += 1
                counts["successful"] += result["status"] == "ok"
                counts["physical_forwards"] += result.get("physical_forwards", 0)
                counts["cache_hits"] += bool(result.get("cache_hit"))
            raw[case_id] = record
    write_json(CROP_BANK, raw)
    CROP_BANK.chmod(0o600)
    receipt = {"lock_sha256": lock_sha, "bank_sha256": digest(CROP_BANK.read_bytes()),
               "device": "cpu", "elapsed_seconds": perf_counter()-start,
               "frozen_base_weights_sha256": weight_sha,
               "counts": dict(counts), "api_requests": 0}
    write_json(BANK_RECEIPT, receipt)
    return raw, receipt


def main():
    start = perf_counter()
    lock = load_json(LOCK)
    if lock["parent_experiment_sha256"] != digest((OUT / "experiment_lock.json").read_bytes()):
        raise ValueError("Crop lock refers to a different parent experiment")
    # The geometry and tool collection stage uses no labels.
    all_dev = real_cases(ROOT, "policy_validation")
    cases = {"riskfit": {r["id"]: r for r in real_cases(ROOT, "riskfit") if r["base"] == 0},
             "policy_validation": {r["id"]: r for r in all_dev if r["base"] == 0}}
    train, dev = cases["riskfit"], cases["policy_validation"]
    if train.keys() & dev.keys() or not train or not dev:
        raise ValueError("Invalid development split")
    k, b = main_budget(len(dev))
    if {"n": len(dev), "k": k, "b": b} != lock["main"]:
        raise ValueError("Unexpected locked pool")
    dino_path = ROOT / "phase4/bank_full.json"
    if digest(dino_path.read_bytes()) != load_json(OUT / "tool_value/bank_full.json")["bank_sha256"]:
        raise ValueError("DINO bank changed")
    dino = load_json(dino_path)
    crop, receipt = collect(cases, digest(LOCK.read_bytes()))
    bank = {case: {SECOND: numeric_observation(SECOND, dino[case][SECOND]),
                   CROP: read_crop_score(crop[case]["observation"])} for case in train.keys() | dev.keys()}
    yfit = {r["id"]: r["y"] for r in load_json(ROOT / "data/truth/riskfit.json") if r["id"] in train}
    support = Counter(yfit[case] for case in train if bank[case][CROP] is not None)
    arms = list(zip(lock["arms"], ((SECOND,), (CROP,), (SECOND, CROP)), strict=True))
    queues, complete_scores = {}, {}
    for name, tools in arms:
        profile = RiskProfile("logistic", tools).fit(train, {c: bank[c] for c in train}, yfit)
        queues[name] = replay(dev, lambda case, tool: bank[case][tool], lock["costs"],
                              profile, "boundary", tools, k, b,
                              eligible=lambda c, t: t != CROP or crop[c]["roi"] is not None)
        complete_scores[name] = {c: profile.predict(row, [bank[c]])[0] for c, row in dev.items()}
    path = ROOT / "phase4/center_crop_trajectories.json"
    write_json(path, queues)
    path.chmod(0o600)
    truth_all = load_json(ROOT / "data/truth/policy_validation.json")
    rows = [r for r in truth_all if r["id"] in dev]
    truth = {r["id"]: r["y"] for r in rows}
    ref = queues[lock["arms"][0]]["queue"]
    ref_tp = {c for c in ref if truth[c]}
    results = {}
    for name, run in queues.items():
        queue = run["queue"]
        found = {c for c in queue if truth[c]}
        groups = {}
        for group in sorted({r["group"] for r in truth_all}):
            group_labels = {r["id"]: r["y"] for r in truth_all if r["group"] == group}
            groups[group] = metrics([c for c in all_dev if c["id"] in group_labels],
                                    set(queue) & group_labels.keys(), group_labels)
        results[name] = evaluate(truth, queue, k=k) | {
            "logical_cost": run["spent"], "actions": dict(Counter(tool for _,tool,_ in run["trace"])),
            "failures": sum(not ok for _,_,ok in run["trace"]), "new_fn": len(found-ref_tp),
            "lost_fn": len(ref_tp-found), "conditional_paired_capture": interval(queue, ref, rows),
            "full_information_only": cal_stats(list(truth.values()), [complete_scores[name][c] for c in truth]),
            "group_audit": groups}
    reference = results[lock["arms"][0]]
    joint = results[lock["arms"][2]]
    keep = (min(support[0], support[1]) >= 5 and joint["captured_fn"] > reference["captured_fn"]
            and joint["full_information_only"]["brier"] < reference["full_information_only"]["brier"])
    output = {"lock_sha256": digest(LOCK.read_bytes()), "trace_sha256": digest(path.read_bytes()),
              "classification": "real_numeric_development_screen_only", "training": {str(k):v for k,v in support.items()},
              "bank": receipt, "groups": results, "retain": keep,
              "screen_elapsed_seconds": perf_counter()-start, "api_requests": 0}
    write_json(OUT / "tool_value/center_crop_result.json", output)
    print({k: (v["captured_fn"], v["logical_cost"], v["actions"]) for k,v in results.items()},
          "KEEP" if keep else "DROP")


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
