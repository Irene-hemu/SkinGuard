import csv

import pytest
from PIL import Image

from skinguard.runtime import make_run
from skinguard.store import Problem


FIELDS = ["DDI_ID", "DDI_file", "skin_tone", "malignant", "disease"]


def cohort(tmp_path):
    data = tmp_path / "data" / "ddi_data"
    images = data / "Files_files"
    images.mkdir(parents=True)
    rows = [
        ("1", "one.png", "12", "true", "basal cell carcinoma"),
        ("2", "two.png", "56", "false", "unknown"),
        ("3", "missing.png", "34", "true", "squamous cell carcinoma"),
    ]
    for file, color in (("one.png", "green"), ("two.png", "red")):
        Image.new("RGB", (8, 8), color).save(images / file)
    with (data / "ddi_metadata.csv").open("w", newline="") as handle:
        output = csv.writer(handle)
        output.writerow(FIELDS)
        output.writerows(rows)
    return tmp_path / "data"


def test_ddi_inventory_includes_missing_and_hides_raw_reference_rows(tmp_path):
    from skinguard.phase2_ddi import inspect_ddi

    data = cohort(tmp_path)
    audit = inspect_ddi(data)
    assert audit["registered_images"] == 3
    assert audit["missing_images"] == 1
    assert audit["patient_id_available"] is False
    assert audit["groups"]["I–II"] == {"registered": 1, "malignant": 1}
    assert len(audit["metadata_sha256"]) == len(audit["image_inventory_sha256"]) == 64
    assert "one.png" not in repr(audit)
    assert "basal cell carcinoma" not in repr(audit)


def test_ddi_preparation_requires_authorization_before_files(tmp_path):
    from skinguard.phase2_ddi import prepare_ddi, real_cases

    with pytest.raises(Problem, match="研究使用"):
        prepare_ddi(tmp_path, tmp_path / "missing", authorized=False, lock_path=tmp_path / "missing.json")
    with pytest.raises(Problem, match="研究使用"):
        real_cases(tmp_path, authorized=False)


def test_ddi_sealed_group_metrics_handle_zero_denominators():
    from skinguard.phase2_ddi import score_run

    cases = [
        {"id": "a", "p": 0.3, "risk": 0.6, "base": 0, "observations": {}},
        {"id": "b", "p": 0.6, "risk": 0.6, "base": 1, "observations": {}},
        {"id": "c", "p": None, "risk": None, "base": None, "observations": {}},
    ]
    truth = [
        {"id": "a", "y": 1, "group": "I–II", "diagnosis": "BCC"},
        {"id": "b", "y": 0, "group": "V–VI", "diagnosis": "other_nonmalignant"},
        {"id": "c", "y": 1, "group": "V–VI", "diagnosis": "MEL"},
    ]
    run = make_run("real", cases, 1.0, 1.0, "B1", dataset="ddi", split="external")
    run.update(sealed=True, seal_hash="test")
    report = score_run(run, truth)
    assert report["groups"]["I–II"]["capture"] == 1.0
    assert report["groups"]["V–VI"]["capture"] is None
    assert report["groups"]["V–VI"]["review_rate"] is None
    assert report["groups"]["V–VI"]["queue_coverage_malignant"] == 0.0
    assert report["groups"]["V–VI"]["unscored_malignant"] == 1
    assert report["groups"]["V–VI"]["specificity"] == 0.0
    assert report["groups"]["III–IV"]["registered"] == 0
    assert report["diagnoses"]["MEL"]["unscored"] == 1


def test_ddi_runtime_manifest_excludes_labels_and_preserves_unscored(tmp_path, monkeypatch):
    import numpy as np
    from skinguard import phase2_ddi, vision
    from skinguard.data import write_json

    data = cohort(tmp_path)
    root = tmp_path / "runtime"
    lock = tmp_path / "lock.json"
    audit = phase2_ddi.inspect_ddi(data)
    bindings = {"base": "a", "second": "b", "risk": "c"}
    write_json(lock, {"ddi": {"enabled": True, "tools": [phase2_ddi.SECOND], "remote_api": False,
                               "metadata_sha256": audit["metadata_sha256"], "model_sha256": bindings}})
    monkeypatch.setattr(phase2_ddi, "model_bindings", lambda _: bindings)
    monkeypatch.setattr(vision, "fitted", lambda *_: {"threshold": .5, "temperature": 1})
    monkeypatch.setattr(vision, "load_encoder", lambda *_: (None, None))
    monkeypatch.setattr(vision, "ready_features", lambda _, __, ___, images: np.full(len(images), -1.0))
    monkeypatch.setattr(vision, "raw_logits", lambda _, values: values)
    result = phase2_ddi.prepare_ddi(root, data, authorized=True, lock_path=lock)
    assert result["failures"] == {"MISSING_IMAGE": 1}
    cases = phase2_ddi.real_cases(root, authorized=True)
    assert [case["base"] for case in cases] == [0, 0, None]
    assert not any({"y", "group", "diagnosis", "path", "DDI_ID", "disease"} & set(case) for case in cases)
    assert sum(row["y"] for row in phase2_ddi.load_truth(root, authorized=True)) == 2
    assert phase2_ddi.prepare_ddi(root, data, authorized=True, lock_path=lock)["reused"]
