"""Read current eligibility and check matching on a sealed local PAD run without API use."""

import argparse
from collections import Counter
from pathlib import Path

from skinguard.data import digest, load_json, write_json
from skinguard.phase2_provider import CANONICAL_LEDGER_ROOT
from skinguard.phase4_matched import matched_views, select_e5
from skinguard.phase4_remote import read_campaign_budget
from skinguard.phase4_review import ReviewStore, reviewed_rag_actions


def audit_plans(trace, reviewed_actions):
    result = Counter()
    for case in trace["run"]["cases"]:
        for observation in case["observations"].values():
            plan = observation.get("phase4_plan")
            if not plan:
                continue
            views = matched_views(plan, reviewed_actions=reviewed_actions)
            result["paired_states"] += 1
            result["matching_views"] += views["E4"] == views["E5"] and (
                views["E2"] == views["E4"] | {"evidence": []}
            )
            result["multiple_ready_tools"] += len({a["tool"] for a in views["E2"]["candidates"]}) > 1
            result["states_with_retrieved_sources"] += bool(plan["retrieval"]["evidence"])
            result["states_with_reviewed_action"] += bool(views["E4"]["evidence"])
            positive_test_values = {a["action_id"]: 1.0 for a in views["E5"]["candidates"]}
            result["e5_gate_refusals_with_positive_test_values"] += (
                select_e5(views["E5"], positive_test_values)["action_id"] == "stop"
            )
    return dict(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="Write the aggregate local receipt")
    args = parser.parse_args()
    out = Path("phase4")
    root = CANONICAL_LEDGER_ROOT
    ledger = read_campaign_budget(root / "phase2_llm.sqlite")
    authorization = load_json(out / "llm/access_status.json")
    review = root / "phase4/medical_review/submissions"
    submissions = {kind: sum((review / rater / f"{kind}.json").is_file() for rater in ("A", "B"))
                   for kind in ("monet", "medrag")}
    pilot_artifact = root / "phase4/local_engineering_pilot.json"
    pilot_report = load_json(out / "medical_review/local_engineering_pilot.json")
    if digest(pilot_artifact.read_bytes()) != pilot_report["trace_sha256"]:
        raise ValueError("Local pilot provenance mismatch")
    trace = load_json(pilot_artifact)
    if trace["lock_sha256"] != pilot_report["lock_sha256"] or trace["run"]["split"] != "policy_validation":
        raise ValueError("Unexpected pilot lock or dataset")
    reviewed = reviewed_rag_actions(ReviewStore(root), development_only=True)
    states = audit_plans(trace, reviewed)
    if states["matching_views"] != states["paired_states"]:
        raise ValueError("Paired views do not share the same action set")
    # This is the ceiling of the per-action protocol, including a final stop
    # request, before retransmissions. It does not estimate model behavior.
    paired_ceiling = 2 * (pilot_report["b"] + 1)
    result = {
        "classification": "real_local_preflight_not_h5",
        "charged_api_attempts_in_this_audit": 0,
        "ledger": ledger,
        "human_submissions_present": submissions,
        "reviewed_rag_action_mappings": sum(map(len, reviewed.values())),
        "provider_capacity_verified": authorization["verified_provider_capacity"],
        "medical_payload_authorized": authorization["medical_or_multicase_payload_authorized"],
        "pool": {field: pilot_report[field] for field in ("n", "k", "b")},
        "per_action_pair_request_ceiling_before_retries": paired_ceiling,
        "per_action_pair_ceiling_fits_campaign": paired_ceiling <= ledger["remaining"],
        "two_phase_fixed_state_matching": states,
        "locked_local_pilot_sha256": pilot_report["trace_sha256"],
        "formal_arms_launched": [],
    }
    if args.write:
        write_json(out / "llm/remote_preflight.json", result)
    print(result)


if __name__ == "__main__":
    main()
