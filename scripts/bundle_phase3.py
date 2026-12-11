"""Allowlist Phase 3 aggregate reports and reviewable implementation files."""

import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


PHASE = Path("phase3")
FILES = [
    "README.md", "THIRD_PARTY_NOTICES.md",
    "phase3/AGENT_REVIEW_PHASE3.md", "phase3/implementation_plan.md", "phase3/failure_analysis.md",
    "phase3/experiment_lock.json", "phase3/medical_development_lock.json",
    "phase3/llm/authorization.md", "phase3/llm/stream_lock.json", "phase3/llm/stream_smoke.json",
    "phase3/llm/synthetic_global.json",
    "phase3/audit/phase1_replay.json", "phase3/audit/phase2_replay.json",
    "phase3/medrag/README.md", "phase3/medrag/manifest.json",
    "phase3/medrag/development_benchmark.json", "phase3/medrag/development_iterations.json",
    "phase3/medrag/development_questions.json", "phase3/monet/README.md",
    "phase3/monet/concept_registry.json", "phase3/monet/development_concept_diagnostics.csv",
    "phase3/monet/development_inference.json", "phase3/monet/observation_schema.json",
    "phase3/monet/official_api_parity.json", "phase3/monet/source_integrity.json",
    "phase3/monet/requirements-monet.txt",
    "phase3/policies/h5_matrix.json", "phase3/results/h2_stream.json",
    "phase3/results/h3_local.json", "phase3/results/h3_global_development.json",
    "phase3/results/h3_budget_summary.csv", "phase3/results/h5_development.json",
    "phase3/figures/h3_budget_capture.png", "phase3/ui_acceptance/browser.json",
    "phase3/ui_acceptance/legacy_p1.json", "phase3/ui_acceptance/legacy_p2.json",
    "phase3/ui_acceptance/preparation.png", "phase3/ui_acceptance/results.png",
    "src/skinguard/api.py", "src/skinguard/worker.py", "src/skinguard/phase2_provider.py",
    "src/skinguard/phase3_stream.py", "src/skinguard/phase3_policy.py",
    "src/skinguard/phase3_medrag.py", "src/skinguard/phase3_monet.py", "src/skinguard/phase3_medical.py",
    "src/skinguard/web/app.js", "src/skinguard/web/index.html",
    "scripts/phase3_experiment.py", "scripts/phase3_stream_smoke.py", "scripts/phase3_medical_development.py",
    "scripts/phase3_medrag.py", "scripts/phase3_monet_audit.py", "scripts/browser_phase3_smoke.py",
    "scripts/verify_phase3.py", "scripts/render_phase3.py", "scripts/bundle_phase3.py",
    "scripts/phase3_synthetic_global.py", "src/skinguard/phase3_synthetic.py", "tests/test_phase3_synthetic.py",
    "tests/test_phase3_medical.py", "tests/test_phase3_medrag.py",
    "tests/test_phase3_monet.py", "tests/test_phase3_policy.py", "tests/test_phase3_stream.py",
] + [f"phase3/gates/P3-{index}/gate_report.json" for index in range(8)]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    commit = subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip()
    records = {}
    for name in sorted(FILES):
        path = Path(name)
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"missing allowlisted file: {name}")
        records[name] = path.read_bytes()
    manifest = {"review_commit": commit, "count": len(records),
                "files": {path: sha(data) for path, data in records.items()}}
    raw_manifest = json.dumps(manifest, sort_keys=True, indent=2).encode() + b"\n"
    archive = PHASE / "REVIEW_BUNDLE.zip"
    temporary = archive.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        for path, content in records.items():
            bundle.writestr(zipfile.ZipInfo(path), content, compress_type=zipfile.ZIP_DEFLATED)
        bundle.writestr(zipfile.ZipInfo("REVIEW_BUNDLE.manifest.json"), raw_manifest,
                        compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temporary) as bundle:
        assert bundle.testzip() is None
        assert set(bundle.namelist()) == set(records) | {"REVIEW_BUNDLE.manifest.json"}
        assert all(sha(bundle.read(path)) == expected for path, expected in manifest["files"].items())
    temporary.replace(archive)
    (PHASE / "REVIEW_BUNDLE.manifest.json").write_bytes(raw_manifest)
    print(f"{sha(archive.read_bytes())}  {archive.name}")


if __name__ == "__main__":
    main()
