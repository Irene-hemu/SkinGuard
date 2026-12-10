"""Build the review archive from explicit aggregate and de-identified files."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

from skinguard.policy import local_profiles

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "phase2/REVIEW_BUNDLE.zip"
LOCKS = ("phase2/experiment_lock.json","phase2/authorized_lock.json","results/experiment_lock.json")
EXPLICIT = (
    "README.md","report_phase2.md","data.md",
    "phase2/AGENT_REVIEW_PHASE2.md","phase2/authorizations.md",
    "phase2/audit/reproduction.json","phase2/audit/action_breakdown.csv",
    "phase2/audit/cold_warm_probe.csv","phase2/audit/risk_head_diagnostics.csv",
    "phase2/audit/pad_metadata_audit.csv","phase2/audit/pad_metadata_audit.json",
    "phase2/audit/leakage_audit.md","phase2/audit/root_cause.md",
    "phase2/baselines/dev_metrics.csv","phase2/baselines/full_classifier_comparison.csv",
    "phase2/baselines/tool_ablation.csv","phase2/baselines/manifest.json",
    "phase2/policies/selected_policy.json","phase2/policies/dev_budget_grid.csv","phase2/policies/voi_diagnostics.md",
    "phase2/results/primary_results.json","phase2/results/metrics.csv","phase2/results/group_metrics.csv",
    "phase2/results/action_counts.csv","phase2/results/costs.csv","phase2/results/paired_comparison.csv",
    "phase2/results/receipts.json","phase2/results/independent_verification.json",
    "phase2/results/full_classifier_comparison.csv","phase2/results/negative_reliability.csv",
    "phase2/results/llm_h2.json","phase2/results/llm_costs.csv",
    "phase2/ddi/data_audit.json","phase2/ddi/run_manifest.json","phase2/ddi/metrics.csv",
    "phase2/ddi/group_metrics.csv","phase2/ddi/diagnosis_metrics.csv","phase2/ddi/group_gaps.csv",
    "phase2/ddi/transfer_failure_analysis.md","phase2/llm/usage_totals.json","phase2/llm/api_diagnostics.md",
    "phase2/figures/pad_budget_curve.png","phase2/figures/ddi_group_burden.png","phase2/figures/pad_risk_reliability.png",
    "phase2/ui_acceptance/browser_phase2_authorized.json","phase2/ui_acceptance/phase1_browser_regression.json",
    "phase2/ui_acceptance/pad_phase2_results.png","phase2/ui_acceptance/root_cause.md",
    "phase2/ui_acceptance/recording.json","phase2/ui_acceptance/browser_phase2.json",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make():
    names = [*EXPLICIT,*(f"gates/phase2/G{i}/gate_report.json" for i in range(10,17))]
    items = {name:(BASE/name).read_bytes() for name in names}
    for name in LOCKS:
        raw=(BASE/name).read_bytes()
        lock=json.loads(raw)
        if "inputs" in lock:
            lock["inputs"]={key.split("/")[-1]:value for key,value in lock["inputs"].items()}
        lock["source_file_sha256"]=sha(raw)
        items[name]=json.dumps(lock,ensure_ascii=False,indent=2).encode()
    with (BASE/"phase2/audit/case_comparison.csv").open(newline="",encoding="utf-8") as file:
        reader=csv.DictReader(file)
        fields=[k for k in reader.fieldnames
                if k in {"audit_case_token","initial_fn"} or k.endswith(("_reviewed","_rank","_evidence_mask"))]
        output=io.StringIO()
        writer=csv.DictWriter(output,fields,extrasaction="ignore",lineterminator="\n")
        writer.writeheader()
        writer.writerows(reader)
        items["phase2/audit/case_comparison.csv"]=output.getvalue().encode()
    keys=[p["key"].encode() for p in local_profiles(BASE.parent/"api/api") if p.get("key")]
    assert not any(key in payload for payload in items.values() for key in keys)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=BASE,text=True).strip()
    manifest={
        "source_git_commit":commit,"source_paths":["src/skinguard/","scripts/","tests/"],
        "archive_scope":"aggregate results and anonymous PAD ranking/action comparisons",
        "excluded":"original images, case-level DDI records, raw PAD metadata, model weights, credentials, raw API logs",
        "files":{name:sha(payload) for name,payload in sorted(items.items())},
    }
    items["phase2/review_manifest.json"]=json.dumps(manifest,ensure_ascii=False,indent=2).encode()
    temporary=OUT.with_suffix(".tmp.zip")
    with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED) as work:
        for name,payload in sorted(items.items()):
            work.writestr(name,payload)
    with zipfile.ZipFile(temporary) as work:
        assert work.testzip() is None and set(work.namelist())==set(items)
    temporary.replace(OUT)
    print(f"{OUT} · {len(items)} files · SHA-256 {sha(OUT.read_bytes())}")

if __name__=="__main__":
    make()
