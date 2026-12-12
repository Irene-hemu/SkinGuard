"""Seal real DINO controls for the cap-limited development mechanism pilot."""

from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from phase4_value import interval, profiles, replay
from skinguard.data import digest, load_json, write_json
from skinguard.phase4_development import evaluate
from skinguard.phase4_medical import overlay_runtime
from skinguard.phase4_pilot import bounded_panel, pilot_envelope
from skinguard.phase4_remote import read_campaign_budget
from skinguard.phase4_review import RATERS, ReviewStore, reviewed_rag_actions
from skinguard.phase4_value import numeric_observation
from skinguard.runtime import SECOND
from skinguard.vision import real_cases, real_tool


def main():
    start = perf_counter()
    root, out = Path(".runtime"), Path("phase4")
    lock_path = out / "policies/remote_pilot_capacity_lock.json"
    lock = load_json(lock_path)
    lock_hash = digest(lock_path.read_bytes())
    if lock["parent_experiment_sha256"] != digest((out / "experiment_lock.json").read_bytes()):
        raise ValueError("Pilot lock no longer binds the parent comparison")
    bounded = bounded_panel(real_cases(root, "policy_validation"), lock["n"])
    fit = {row["id"]: row for row in real_cases(root, "riskfit") if row["base"] == 0}
    if bounded.keys() & fit.keys():
        raise ValueError("Pilot and risk model fit share cases")
    ledger = read_campaign_budget(root / "phase2_llm.sqlite")
    remote = lock["remote_envelope"]
    envelope = pilot_envelope(len(bounded), remote["arms"], remote["shared_retries_max"],
                              remaining=ledger["remaining"])
    if (envelope["k"], envelope["b"], envelope["per_arm_ceiling"], envelope["charged_ceiling"]) != (
        lock["k"], lock["b"], remote["max_nonretry_requests_per_arm"], remote["max_total_charged_attempts"]
    ):
        raise ValueError("Pilot capacity does not match the registered resource envelope")
    bank_path = root / "phase4/bank_full.json"
    if digest(bank_path.read_bytes()) != load_json(out / "tool_value/bank_full.json")["bank_sha256"]:
        raise ValueError("Locked riskfit bank has changed")
    raw = load_json(bank_path)
    fit_bank = {c: {SECOND: numeric_observation(SECOND, raw[c][SECOND])} for c in fit}
    fit_labels = {row["id"]: row["y"] for row in load_json(root / "data/truth/riskfit.json") if row["id"] in fit}
    if fit.keys() != fit_labels.keys():
        raise ValueError("Incomplete riskfit labels")
    heads = profiles()
    strong = heads["R1"].fit(fit, fit_bank, fit_labels)
    runtime = overlay_runtime(root.resolve())
    expenses, traces = {}, {}
    for name, profile, allocator in (("Strong", strong, "boundary"), ("C2", heads["C2"], "fixed")):
        cost = Counter()

        def acquire(case, tool):
            receipt = real_tool(runtime, bounded[case], tool)
            cost["physical_forwards"] += receipt.get("physical_forwards", 0)
            cost["cache_hits"] += bool(receipt.get("cache_hit"))
            cost["tool_seconds"] += receipt.get("seconds", 0.0)
            return numeric_observation(tool, receipt)

        trace = replay(bounded, acquire, {SECOND: 1}, profile, allocator, (SECOND,), lock["k"], lock["b"])
        if trace["spent"] != lock["b"] or any(not ok for _, _, ok in trace["trace"]):
            raise ValueError("The capacity pilot comparator did not deliver its registered endpoint")
        expenses[name], traces[name] = dict(cost), trace
    private = root / "phase4/remote_capacity_pilot_comparators.json"
    write_json(private, {"lock_sha256": lock_hash, "case_ids": list(bounded), "traces": traces})
    private.chmod(0o600)
    stored = load_json(private)
    truth_rows = [r for r in load_json(root / "data/truth/policy_validation.json")
                  if r["id"] in stored["case_ids"]]
    truth = {r["id"]: r["y"] for r in truth_rows}
    if truth.keys() != bounded.keys():
        raise ValueError("Missing pilot evaluation row")
    outcomes = {}
    for name, trace in stored["traces"].items():
        outcomes[name] = evaluate(truth, trace["queue"], k=lock["k"]) | {
            "logical_spent": trace["spent"], **expenses[name]}
    review = ReviewStore(root)
    annotation = load_json(review.annotation / "blinded_review_case_mapping.json")
    annotation_cases = {row["local_case_id"] for row in annotation.values()}
    authorization = load_json(out / "llm/access_status.json")
    result = {
        "classification": "real_development_controls_for_capacity_pilot_not_h5",
        "lock_sha256": lock_hash, "trace_sha256": digest(private.read_bytes()),
        "ledger": ledger, "envelope": envelope, "endpoints": outcomes,
        "strong_minus_c2": interval(traces["Strong"]["queue"], traces["C2"]["queue"], truth_rows),
        "fn_capture_estimable": bool(sum(truth.values())),
        "panel_cases_in_existing_monet_blind_review": len(annotation_cases & bounded.keys()),
        "reviewed_rag_action_mappings": sum(map(len, reviewed_rag_actions(review, development_only=True).values())),
        "submitted_independent_reviews": {kind: sum(bool(review.receipt(rater, kind)) for rater in RATERS)
                                          for kind in ("monet", "medrag")},
        "authorized_medical_fields": authorization["medical_or_multicase_payload_authorized"],
        "verified_provider_capacity": authorization["verified_provider_capacity"],
        "remote_attempts": 0,
        "elapsed_seconds": perf_counter()-start,
    }
    write_json(out / "llm/remote_capacity_pilot.json", result)
    print({k: result[k] for k in ("envelope", "endpoints", "submitted_independent_reviews",
                                "panel_cases_in_existing_monet_blind_review", "remote_attempts")})


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
