"""Re-execute all frozen review questions locally and audit retrieval independence."""
from pathlib import Path

from skinguard.data import digest, load_json, write_json
from skinguard.phase3_medrag import MedRAG


def main():
    public = Path("phase4/medical_review")
    receipt = load_json(public / "review_preparation.json")
    historical = Path("phase3/medrag/development_questions.json")
    held = public / "held_questions.json"
    if (digest(historical.read_bytes()) != receipt["historical_questions_sha256"]
            or digest(held.read_bytes()) != receipt["new_questions_sha256"]):
        raise ValueError("Question inventory changed")
    packet = Path(".runtime/phase4/medical_review/medrag/local_review_material.json")
    rows = load_json(packet)
    categories = {f"held-{i:02}": q[0] for i,q in enumerate(load_json(held)["questions"],1)}
    old_ids = {f"historical-{i:02}" for i in range(1,31)}
    if len(rows) != 50 or {r["question_id"] for r in rows} != old_ids | categories.keys():
        raise ValueError("Incomplete review packet")
    index = MedRAG()
    history, held_positive = set(), []
    attempts = refusals = 0
    for row in rows:
        query = (row["query_intent"], row["modality"])
        result = index.retrieve(*query, k=5)
        if (result["status"] != row["display_status"] or result["corpus_version"] != row["source_version"]
                or result["evidence"] != row["evidence"]):
            raise ValueError("Current evidence differs from the frozen review material")
        attempts += result["query_attempts"]
        key = (*query, result["corpus_version"], tuple(e["source_id"] for e in result["evidence"]))
        if row["question_id"] in old_ids:
            history.add(key)
        elif categories[row["question_id"]] == "positive":
            held_positive.append(key)
        elif not result["query_attempts"] and not result["evidence"]:
            refusals += 1
    sources = {(intent,version,source) for intent,_,version,ids in history for source in ids}
    held_sources = {(intent,version,source) for intent,_,version,ids in held_positive for source in ids}
    report = {"packet_sha256":digest(packet.read_bytes()),"questions":len(rows),
              "local_index_queries":attempts,"api_requests":0,"held_positive":len(held_positive),
              "held_exact_ranked_source_repeats":sum(key in history for key in held_positive),
              "historical_source_keys":len(sources),"held_source_keys":len(held_sources),
              "held_new_source_keys":len(held_sources-sources),"held_pre_search_refusals":refusals}
    write_json(public / "retrieval_overlap.json", report)
    print(report)


if __name__ == "__main__":
    main()
