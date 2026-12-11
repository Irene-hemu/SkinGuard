"""Frozen local MONET concepts for PAD development images."""
import hashlib
import math
import os
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from .data import load_json, write_json
from .store import Problem
from .vision import manifest_row, read_image

MONET = "run_monet"
MODEL = "suinleelab/monet"
REVISION = "1d1efd0b8d61bde82cde22d2e93c28d73441f29e"
TRANSFORMERS_VERSION = "4.53.3"
PROJECT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = PROJECT / "phase3" / "monet" / "concept_registry.json"
WEIGHT_BYTES = 1710537716
DEVELOPMENT_SPLITS = {"riskfit", "policy_validation"}
EXACT_FILES = {
    "model.safetensors": "f5b874fff0aa8119484a75a497c997da8b4ff300a8c81c838aab893f301390af",
    "config.json": "8a09b467700c58138c29d53c605b34ebc69beaadd13274a8a2af8ad2c2f4032a",
    "merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "preprocessor_config.json": "037e84d8297d5938920d834d9f7a87c5be82585ba00a89560050da61f46599fc",
    "special_tokens_map.json": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
    "tokenizer.json": "a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4",
    "tokenizer_config.json": "deef455e52fa5e8151e339add0582e4235f066009601360999d3a9cda83b1129",
    "vocab.json": "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69",
}


def assets_directory(root=None):
    override = os.environ.get("SKINGUARD_MONET_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if root is not None:
        local = Path(root).resolve() / "phase3" / "monet"
        if (local / "model").is_dir():
            return local
    return PROJECT / ".runtime" / "phase3" / "monet"


def available(root=None):
    directory = assets_directory(root)
    model = directory / "model"
    checkpoint = model / "model.safetensors"
    return bool(
        REGISTRY_PATH.is_file()
        and (directory / "deps" / "transformers").is_dir()
        and all((model / name).is_file() for name in EXACT_FILES)
        and checkpoint.stat().st_size == WEIGHT_BYTES
    )


@lru_cache(maxsize=1)
def concept_registry():
    registry = load_json(REGISTRY_PATH)
    ids = [row["id"] for row in registry["concepts"]]
    if len(ids) != len(set(ids)) or not 8 <= len(ids) <= 15 or registry["modality"] != "clinical_photo":
        raise Problem("MONET_REGISTRY_INVALID", "MONET clinical-photograph registry is invalid")
    return registry


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def provenance():
    return {
        "model_id": MODEL,
        "revision": REVISION,
        "weight_sha256": EXACT_FILES["model.safetensors"],
        "processor_sha256": EXACT_FILES["preprocessor_config.json"],
        "registry_id": concept_registry()["version"],
        "registry_sha256": sha_file(REGISTRY_PATH),
        "transformers": TRANSFORMERS_VERSION,
        "scope": "pad_development_research_exploratory",
    }


class FrozenMonet:
    def __init__(self, torch, processor, model):
        self.torch = torch
        self.processor = processor
        self.model = model
        prompts = [row["prompt"] for row in concept_registry()["concepts"]]
        inputs = processor(text=prompts, padding=True, return_tensors="pt")
        with torch.inference_mode():
            self.text_inputs = inputs
            self.text_embedding = self.normalize(model.get_text_features(**inputs))
        self.text_front_seconds = 0.0

    def normalize(self, vector):
        if not self.torch.isfinite(vector).all() or (vector.norm(dim=-1) <= 0).any():
            raise Problem("MONET_INVALID_EMBEDDING", "Nonfinite or zero MONET embedding")
        return self.torch.nn.functional.normalize(vector, dim=-1)

    def embed(self, image):
        pixels = self.processor(images=image, return_tensors="pt")
        with self.torch.inference_mode():
            image_embedding = self.normalize(self.model.get_image_features(**pixels))
        return image_embedding, pixels

    def score(self, image):
        image_embedding, _ = self.embed(image)
        with self.torch.inference_mode():
            return (image_embedding @ self.text_embedding.T)[0].tolist()


@lru_cache(maxsize=2)
def load_encoder(directory):
    directory = Path(directory)
    model_dir = directory / "model"
    for name, expected in EXACT_FILES.items():
        if sha_file(model_dir / name) != expected:
            raise Problem("MONET_ASSET_INTEGRITY", "MONET weight or preprocessing hash mismatch")
    dependencies = str(directory / "deps")
    if dependencies not in sys.path:
        sys.path.append(dependencies)
    import torch
    import transformers
    from transformers import AutoModelForZeroShotImageClassification, AutoProcessor

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise Problem("MONET_DEPENDENCY_VERSION", "The isolated MONET transformers version does not match")
    torch.set_num_threads(int(os.environ.get("SKINGUARD_MONET_THREADS", "4")))
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False,
                                             use_fast=False)
    model = AutoModelForZeroShotImageClassification.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True,
    )
    model.eval().requires_grad_(False)
    start = perf_counter()
    encoder = FrozenMonet(torch, processor, model)
    encoder.text_front_seconds = perf_counter() - start
    return encoder


def observation(image_version, values):
    registry = concept_registry()["concepts"]
    values = list(values)
    if len(values) != len(registry) or any(not math.isfinite(value) or not -1.000001 <= value <= 1.000001
                                          for value in values):
        raise ValueError("Invalid MONET cosine similarities")
    return {
        "tool_id": MONET,
        "image_version": image_version,
        "status": "ok",
        "score_type": "embedding_cosine_similarity",
        "grade": "unknown",
        "modality": "clinical_photo",
        "risk_input_permitted": False,
        "automated_trigger_permitted": False,
        "concepts": [
            {
                "concept_id": entry["id"], "label": entry["label"], "prompt": entry["prompt"],
                "applicability": "clinical_photo_candidate", "raw_similarity": round(max(-1., min(1., float(value))), 7),
                "grade": "unknown", "verified": False,
            }
            for entry, value in zip(registry, values, strict=True)
        ],
        "provenance": provenance(),
        "depends_on": [],
    }


def unavailable(code, image_version=None):
    return {
        "tool_id": MONET,
        "status": "unavailable",
        "error_code": code,
        "image_version": image_version,
        "score_type": "embedding_cosine_similarity",
        "grade": "unknown",
        "concepts": [],
        "risk_input_permitted": False,
        "automated_trigger_permitted": False,
        "physical_forwards": 0,
        "cache_hit": False,
        "seconds": 0.,
    }


def run_monet(root, case):
    start = perf_counter()
    if (case.get("split") not in DEVELOPMENT_SPLITS or case.get("dataset","pad") != "pad"
            or case.get("modality","clinical_photo") != "clinical_photo" or case.get("roi") is not None):
        return unavailable("MONET_UNSUPPORTED_CONTEXT")
    if not available(root):
        return unavailable("MONET_NOT_PREPARED")
    row = manifest_row(root, case["id"])
    if row.get("split") != case["split"]:
        return unavailable("MONET_UNSUPPORTED_CONTEXT")
    key_parts = (row["file_hash"], REVISION, provenance()["registry_sha256"], "whole-image-v1")
    key = hashlib.sha256("||".join(key_parts).encode()).hexdigest()
    cached = Path(root) / "phase3" / "monet_observations" / f"{key}.json"
    if cached.is_file():
        return {
            **load_json(cached), "cache_hit": True, "physical_forwards": 0, "text_batch_encoded": False,
            "text_templates_encoded": 0, "seconds": perf_counter()-start,
        }
    image = read_image(row)
    if min(image.size) < 224:
        return unavailable("MONET_LOW_RESOLUTION", row["file_hash"])
    directory = assets_directory(root)
    misses_before = load_encoder.cache_info().misses
    encoder = load_encoder(directory)
    text_encoded = load_encoder.cache_info().misses > misses_before
    result = observation(row["file_hash"], encoder.score(image))
    write_json(cached, result)
    return {
        **result, "cache_hit":False, "physical_forwards":1, "text_batch_encoded":text_encoded,
        "text_templates_encoded":len(result["concepts"]) if text_encoded else 0,
        "seconds":perf_counter()-start,
    }
