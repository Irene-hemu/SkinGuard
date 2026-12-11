"""Run a controlled, three-case local development evidence-chain check."""

from collections import Counter
from copy import deepcopy
from pathlib import Path

from phase3_monet_audit import sample_development
from skinguard.data import digest, load_json, write_json
from skinguard.phase2 import initial_run
from skinguard.phase3_medical import assign_observations, inspect_case, tool_status
from skinguard.runtime import SECOND, queues
from skinguard.vision import real_cases


ROOT = Path(".runtime")
OUT = Path("phase3")
LOCK = OUT / "medical_development_lock.json"
CONCEPTS = ("irregular_border", "scale", "ulcer")
VERSIONED = (
    "src/skinguard/phase3_medical.py", "src/skinguard/phase3_monet.py", "src/skinguard/phase3_medrag.py",
    "scripts/phase3_medical_development.py", "phase3/monet/concept_registry.json",
    "phase3/monet/source_integrity.json", "phase3/medrag/manifest.json", "phase3/experiment_lock.json",
)


def main():
    sources = tool_status(ROOT)
    if not all(sources.values()):
        raise RuntimeError("Local StatPearls index and MONET weights are required")
    stable_sources = {key: sources["medrag"][key] for key in ("toc_sha256", "archive_sha256", "index_version")}
    fingerprints = {name: digest(Path(name).read_bytes()) for name in VERSIONED}
    config = {
        "split": "policy_validation", "sampling": "first three initial negatives from deterministic MONET development order",
        "intent_order": CONCEPTS, "after_concept_logical_budget": 1, "same_head": "direct-DINO",
        "intention": "engineering chain with assigned topics and fixed follow-up, not H5 efficacy",
        "external_requests": 0, "inputs": fingerprints, "retrieval": stable_sources,
    }
    if not LOCK.exists():
        write_json(LOCK, config)
    elif load_json(LOCK) != config | {"intent_order": list(CONCEPTS)}:
        raise RuntimeError("Medical development lock inputs changed")
    cases = real_cases(ROOT, "policy_validation")
    negative = [case for case in sample_development(cases, 48) if case["base"] == 0]
    private = []
    for i, (source, intent) in enumerate(zip(negative, CONCEPTS, strict=False), 1):
        pair = {}
        for name, retrieval in (("RAG", True), ("no_RAG", False)):
            run = initial_run(ROOT, cases, "Boundary", .2, .5)
            case = next(row for row in run["cases"] if row["id"] == source["id"])
            result = inspect_case(ROOT, case, intent, retrieval=retrieval)
            assign_observations(run, case, result, f"development-{i}")
            pair[name] = {"case_id": case["id"], "result": result, "rank": case["medical_inspection"],
                          "risk": case["risk"], "top_k": [row["id"] for row in queues(run)["reviews"]]}
        private.append(pair)
    path = ROOT / "phase3/medical_development/paired_examples.json"
    write_json(path, private)
    counts = {}
    for name in ("RAG", "no_RAG"):
        observations = [pair[name]["result"]["observations"] for pair in private]
        counts[name] = {
            "monet": dict(Counter(items[0]["status"] for items in observations)),
            "queries_attempted": sum(items[1]["query_attempts"] for items in observations),
            "retrieval": dict(Counter(items[1]["status"] for items in observations)),
            "returned_evidence": sum(len(items[1]["evidence"]) for items in observations),
            "verified_citations": sum(item["citation_status"] == "verified"
                                     for items in observations for item in items[1]["evidence"]),
            "dino": dict(Counter(items[2]["status"] for items in observations)),
            "logical_visual_cost": 2 * len(private),
            "physical_visual_cost": sum(item.get("physical_forwards", 0) for items in observations for item in items),
            "known_cache_hits": sum(item.get("cache_hit", False) for items in observations for item in items),
            "remote_requests": 0,
        }
    changes = sum(pair["RAG"]["top_k"] != pair["no_RAG"]["top_k"] for pair in private)
    write_json(OUT / "results/h5_development.json", {
        "status": "engineering_only", "formal_h5": "not_run", "local_cases": len(private),
        "arms": counts, "same_case_and_visual_action_by_design": True,
        "top_k_changed_between_arms": changes, "rank_change_from_local_dino": sum(
            pair["RAG"]["rank"]["before_rank"] != pair["RAG"]["rank"]["after_rank"] for pair in private),
        "labels_read": False, "verified_concepts": 0, "topics": CONCEPTS,
        "private_trace_sha256": digest(path.read_bytes()),
    })
    print(encode_summary(counts, changes))


def encode_summary(counts, changes):
    return f"Matched local evidence inspection: {counts}, top-K differences: {changes}"


if __name__ == "__main__":
    main()
