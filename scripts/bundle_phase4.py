"""Build a deterministic Phase 4 review bundle from explicit sanitized outputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import zipfile

FILES = """
phase4/AGENT_REVIEW_PHASE4.md
phase4/USER_INPUT_REQUIRED.md
phase4/claim_ledger.md
phase4/state.json
phase4/iteration_log.jsonl
phase4/resource_budget.json
phase4/implementation_dependencies.md
phase4/experiment_lock.json
phase4/audit/inventory.json
phase4/audit/probe_lock.json
phase4/dev_splits/split_manifest.json
phase4/dev_splits/nested_manifest.json
phase4/policies/local_engineering_lock.json
phase4/policies/strong_web_lock.json
phase4/policies/center_crop_development_lock.json
phase4/policies/nested_development_lock.json
phase4/policies/voi_recenter_lock.json
phase4/llm/access_status.json
phase4/llm/window_diagnostic.json
phase4/llm/query_coverage.json
phase4/llm/window_sensitivity.json
phase4/llm/alias_diagnostic.json
phase4/llm/e1_controls.json
phase4/llm/e1_live.json
phase4/llm/first_window.json
phase4/llm/diverse_control.json
phase4/llm/diverse_live.json
phase4/llm/diverse_verification.json
phase4/policies/diverse_transfer.json
phase4/policies/diverse_window.json
phase4/results/diverse_transfer.json
phase4/ui_acceptance/browser_window.json
scripts/phase4_diverse.py
scripts/phase4_diverse_transfer.py
scripts/phase4_diverse_live.py
scripts/phase4_first_window.py
scripts/verify_phase4_diverse.py
phase4/policies/window_diagnostic.json
phase4/policies/query_coverage.json
phase4/policies/e1_system.txt
phase4/policies/e1_window.json
phase4/policies/window_sensitivity.json
phase4/policies/alias_diagnostic.json
phase4/results/window_mechanism.md
scripts/phase4_window_diagnostic.py
scripts/phase4_query_coverage.py
scripts/phase4_window_sensitivity.py
scripts/phase4_e1.py
scripts/verify_phase4_e1.py
src/skinguard/phase4_window.py
tests/test_phase4_window.py
phase4/llm/remote_preflight.json
phase4/llm/remote_capacity_pilot.json
phase4/policies/remote_pilot_capacity_lock.json
phase4/medical_review/held_questions.json
phase4/medical_review/retrieval_overlap.json
scripts/phase4_retrieval_overlap.py
phase4/medical_review/review_preparation.json
phase4/medical_review/submission_status.json
phase4/medical_review/local_engineering_pilot.json
phase4/tool_value/acquisition_opportunity.md
phase4/tool_value/bank_probe.json
phase4/tool_value/bank_full.json
phase4/tool_value/center_crop_bank_receipt.json
phase4/tool_value/center_crop_result.json
phase4/tool_value/development_group_audit.csv
phase4/tool_value/development_main_comparison.csv
phase4/tool_value/nested_bank.json
phase4/tool_value/tool_complementarity.json
phase4/tool_value/tool_value.csv
phase4/tool_value/voi_recenter.json
phase4/results/ablations.csv
phase4/results/cost_and_coverage.csv
phase4/results/full_workflow_comparison.csv
phase4/results/group_audit.csv
phase4/results/independent_verification.json
phase4/results/main_comparison.csv
phase4/results/mechanism_analysis.md
phase4/results/nested_by_fold.csv
phase4/results/nested_evidence.json
phase4/ui_acceptance/browser.json
scripts/audit_phase4_remote_preflight.py
scripts/browser_phase4_smoke.py
scripts/phase4_bank.py
scripts/phase4_crop_screen.py
scripts/phase4_capacity_pilot.py
scripts/phase4_local_chain.py
scripts/phase4_nested.py
scripts/phase4_nested_compare.py
scripts/phase4_review_packet.py
scripts/phase4_review_status.py
scripts/phase4_run_strong.py
scripts/phase4_splits.py
scripts/phase4_value.py
scripts/phase4_voi_diagnostic.py
scripts/verify_phase4_development.py
scripts/verify_phase4_nested.py
scripts/verify_phase4_capacity_pilot.py
src/skinguard/phase4_development.py
src/skinguard/phase4_crop.py
src/skinguard/phase4_medical.py
src/skinguard/phase4_matched.py
src/skinguard/phase4_remote.py
src/skinguard/phase4_strong.py
src/skinguard/phase4_pilot.py
src/skinguard/phase4_review.py
src/skinguard/phase4_value.py
""".split() + [f"phase4/gates/P4-{i}/gate_report.json" for i in range(7)]

BUNDLE = Path("phase4/REVIEW_BUNDLE.zip")
CHECKSUM = BUNDLE.with_suffix(".sha256")


def members():
    return {name: Path(name).read_bytes() for name in sorted(FILES)}


def checksum(data):
    return sha256(data).hexdigest()


def build():
    records = members()
    manifest = {"scope": "sanitized Phase 4 development and local browser evidence",
                "entries": {name: checksum(payload) for name, payload in records.items()}}
    records["MANIFEST.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    with zipfile.ZipFile(BUNDLE, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, payload in sorted(records.items()):
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(info, payload)
    CHECKSUM.write_text(checksum(BUNDLE.read_bytes()) + "  " + BUNDLE.name + "\n", encoding="ascii")


def verify():
    assert CHECKSUM.read_text().split()[0] == checksum(BUNDLE.read_bytes())
    with zipfile.ZipFile(BUNDLE) as bundle:
        manifest = json.loads(bundle.read("MANIFEST.json"))
        assert sorted(bundle.namelist()) == sorted(FILES + ["MANIFEST.json"])
        assert not bundle.testzip()
        for name, current in members().items():
            assert checksum(bundle.read(name)) == checksum(current) == manifest["entries"][name]
    print(f"Verified {len(FILES)} allowlisted files plus manifest. SHA256 {checksum(BUNDLE.read_bytes())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    if not options.verify:
        build()
    verify()
