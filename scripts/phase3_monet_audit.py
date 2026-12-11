"""Run local official-example parity and PAD development-only MONET diagnostics."""
import argparse
import csv
import random
import statistics
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from skinguard.data import digest, write_json
from skinguard.phase3_monet import (EXACT_FILES, PROJECT, assets_directory, available,
                                     concept_registry, load_encoder, provenance, run_monet)
from skinguard.vision import manifest_row, read_image, real_cases

DEV_SPLIT = "policy_validation"
SEED = 20261211


def sample_development(cases, count):
    # Balance the frozen prediction strata and within-stratum clarity quartiles.
    strata = defaultdict(list)
    for case in cases:
        if case["p"] is not None and case["quality"].get("blur") is not None:
            strata[case["base"]].append(case)
    rng = random.Random(SEED)
    buckets = []
    for prediction in sorted(strata):
        rows = sorted(strata[prediction], key=lambda c: (c["quality"]["blur"], c["id"]))
        for bin_ in range(4):
            bucket = rows[len(rows)*bin_//4:len(rows)*(bin_+1)//4]
            rng.shuffle(bucket)
            buckets.append(bucket)
    result = []
    while len(result) < count and any(buckets):
        for bucket in buckets:
            if bucket and len(result) < count:
                result.append(bucket.pop())
    return result


def parity(encoder, image):
    with encoder.torch.inference_mode():
        embedding, pixels = encoder.embed(image)
        reference = encoder.model(**encoder.text_inputs, **pixels)
        own = embedding @ encoder.text_embedding.T
        official = reference.logits_per_image / encoder.model.logit_scale.exp()
        repeated, _ = encoder.embed(image)
        result = {
            "image_embedding_shape": list(embedding.shape),
            "text_embedding_shape": list(encoder.text_embedding.shape),
            "pixel_shape": list(pixels["pixel_values"].shape),
            "image_norm_max_abs_error": float((embedding.norm(dim=-1)-1).abs().max()),
            "text_norm_max_abs_error": float((encoder.text_embedding.norm(dim=-1)-1).abs().max()),
            "official_clip_forward_cosine_max_abs_error": float((official-own).abs().max()),
            "repeated_image_embedding_max_abs_error": float((embedding-repeated).abs().max()),
            "all_finite": bool(encoder.torch.isfinite(own).all()),
        }
        assert result["all_finite"]
        assert all(result[key] < 1e-5 for key in (
            "image_norm_max_abs_error","text_norm_max_abs_error","official_clip_forward_cosine_max_abs_error",
            "repeated_image_embedding_max_abs_error",
        ))
        return result


def csv_file(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT / ".runtime")
    parser.add_argument("--out", type=Path, default=PROJECT / "phase3" / "monet")
    parser.add_argument("--count", type=int, default=48)
    args = parser.parse_args()
    root, out = args.root, args.out
    out.mkdir(parents=True, exist_ok=True)
    assert available(root), "Verified MONET checkpoint and CPU dependencies required"
    selected = sample_development(real_cases(root, DEV_SPLIT), args.count)
    assert len(selected) == args.count
    start = perf_counter()
    encoder = load_encoder(assets_directory(root))
    initial_load = perf_counter() - start
    example = read_image(manifest_row(root, selected[0]["id"]))
    parity_result = parity(encoder, example)
    write_json(out / "official_api_parity.json", parity_result)
    print(f"PASS local official API parity {parity_result}", flush=True)
    records = []
    for i,case in enumerate(selected,1):
        observation = run_monet(root, case)
        records.append((i,case,observation))
        if i % 8 == 0:
            print(f"completed {i}/{len(selected)} local PAD development images",flush=True)
    successful = [(i,c,result) for i,c,result in records if result["status"] == "ok"]
    assert successful
    aggregate = []
    for item in concept_registry()["concepts"]:
        values = [x["raw_similarity"] for _,_,result in successful for x in result["concepts"]
                  if x["concept_id"] == item["id"]]
        aggregate.append({
            "concept_id": item["id"], "successful_scores":len(values),
            "mean_cosine":statistics.mean(values), "stdev_cosine":statistics.stdev(values) if len(values)>1 else None,
            "min_cosine":min(values),"max_cosine":max(values),"verified":False,
            "positive_labels":0,"negative_labels":0,"auroc":None,"average_precision":None,
        })
    csv_file(out / "development_concept_diagnostics.csv",aggregate)
    fingerprint = digest("|".join([concept_registry()["version"], *(case["id"] for _,case,_ in successful)]).encode())[:16]
    local = root / "phase3" / "monet" / "annotation" / f"{DEV_SPLIT}-{fingerprint}"
    local.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(local / "blinded_review_case_mapping.json",{
        f"MONET-DEV-{i:03}":{"local_case_id":case["id"],"split":DEV_SPLIT} for i,case,_ in successful
    })
    template = [{"case_token":f"MONET-DEV-{i:03}","concept_id":concept["concept_id"],
                 "decision":"","notes":""}
                for i,_,result in successful for concept in result["concepts"]]
    for rater in ("A","B"):
        table = local / f"rater_{rater}.csv"
        if not table.exists():
            csv_file(table, template)
    write_json(out / "development_inference.json",{
        "source":"PAD-UFES-20","split":DEV_SPLIT,"selection_seed":SEED,
        "selection":"balanced frozen prediction strata and quartile strata of observable blur metric",
        "selected":len(selected),"succeeded":len(successful),"failed_or_unavailable":len(selected)-len(successful),
        "first_model_and_text_load_seconds":initial_load,"first_text_encoding_seconds":encoder.text_front_seconds,
        "image_physical_forwards":sum(result["physical_forwards"] for _,_,result in records),
        "logical_image_forwards_if_executed_in_budget":len(successful),
        "observation_cache_hits":sum(result["cache_hit"] for _,_,result in records),
        "median_request_seconds":statistics.median(result["seconds"] for _,_,result in records),
        "concepts":len(aggregate),"verified_concepts":0,"human_labels_completed":0,
        "annotation_sheet_scope":"local, blinded to model responses, two empty templates",
        "annotation_set":f"{DEV_SPLIT}-{fingerprint}",
        "scores_saved_for_local_replay":True,"case_rows_exported":False,"model":provenance(),
    })
    write_json(out / "source_integrity.json",{
        "weight_and_processor_files":EXACT_FILES,"checkpoint_source":"https://huggingface.co/suinleelab/monet",
        "license_source":"https://github.com/suinleelab/MONET/blob/main/LICENSE",
        "upstream_license":"CC-BY-NC-SA-4.0","usage":"local academic noncommercial research, no weight redistributed",
        "paper":"https://doi.org/10.1038/s41591-024-02887-x","official_example":"https://github.com/suinleelab/MONET#using-huggingface-clip-implementation",
    })

if __name__ == "__main__":
    main()
