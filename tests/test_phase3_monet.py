from functools import lru_cache

from PIL import Image
from jsonschema import Draft202012Validator

from skinguard.data import load_json

from skinguard.phase3_monet import MONET, PROJECT, concept_registry, observation, run_monet


def test_monet_registry_is_clinical_and_remains_unvalidated():
    registry = concept_registry()
    assert 8 <= len(registry["concepts"]) <= 15
    assert len({row["id"] for row in registry["concepts"]}) == len(registry["concepts"])
    assert registry["modality"] == "clinical_photo"
    assert all(not row["validated"] for row in registry["concepts"])
    assert all("melanoma" not in row["prompt"].lower() for row in registry["concepts"])


def test_monet_scores_stay_raw_and_reject_nonfinite():
    import pytest
    concepts = concept_registry()["concepts"]
    result = observation("imghash", [0.2] * len(concepts))
    assert result["tool_id"] == MONET
    assert result["score_type"] == "embedding_cosine_similarity"
    assert not result["risk_input_permitted"]
    assert all(c["grade"] == "unknown" and not c["verified"] and c["raw_similarity"] == .2 for c in result["concepts"])
    with pytest.raises(ValueError):
        observation("imghash", [float("nan")] * len(concepts))


def test_monet_rejects_dataset_and_formal_test_before_any_assets(tmp_path):
    for case in ({"split": "internal_test"}, {"split": "riskfit", "dataset": "ddi"},
                 {"split": "policy_validation", "modality": "dermoscopy"}):
        response = run_monet(tmp_path, case)
        assert response["status"] == "unavailable"
        assert response["physical_forwards"] == 0
        assert response["concepts"] == []


def test_monet_cache_only_after_explicit_call_and_reports_physical_forwards(tmp_path, monkeypatch):
    import skinguard.phase3_monet as module
    counts = []
    manifest = {"id": "synthetic-contract-fixture", "file_hash": "input", "split": "policy_validation"}
    monkeypatch.setattr(module, "available", lambda root=None: True)
    monkeypatch.setattr(module, "manifest_row", lambda root, case_id: manifest)
    monkeypatch.setattr(module, "read_image", lambda row: Image.new("RGB", (224, 224), "#345678"))

    class FakeEncoder:
        def score(self, image):
            counts.append(image.size)
            return [.1] * len(concept_registry()["concepts"])

    monkeypatch.setattr(module, "load_encoder", lru_cache()(lambda directory: FakeEncoder()))
    case = {"id": manifest["id"], "split": manifest["split"], "dataset": "pad", "base": 0}
    first = run_monet(tmp_path, case)
    second = run_monet(tmp_path, case)
    assert first["physical_forwards"] == 1 and not first["cache_hit"]
    assert second["physical_forwards"] == 0 and second["cache_hit"]
    assert first["concepts"] == second["concepts"]
    assert counts == [(224, 224)]
    assert "synthetic-contract-fixture" not in str(first)

def test_monet_contract_schema_validates_real_shape_and_no_evidence_state(tmp_path):
    model = load_json(PROJECT / "phase3" / "monet" / "observation_schema.json")
    validator = Draft202012Validator(model)
    assert validator.is_valid(observation("image-version", [0.1] * len(concept_registry()["concepts"])))
    blocked = run_monet(tmp_path, {"split":"internal_test", "id":"unused"})
    assert validator.is_valid(blocked)
    assert not validator.is_valid(blocked | {"automated_trigger_permitted":True})
