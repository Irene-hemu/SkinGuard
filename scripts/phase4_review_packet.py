"""Prepare two separate unfilled MedRAG review forms and local-only evidence."""
import csv
from collections import Counter
from pathlib import Path

from skinguard.data import digest, load_json, write_json
from skinguard.phase3_medrag import INTENTS, MedRAG


def main():
    root = Path(".runtime")
    out = Path("phase4/medical_review")
    vault = root / "phase4/medical_review/medrag"
    vault.mkdir(parents=True, exist_ok=True, mode=0o700)
    flags = ["answers_question", "photo_applicable", "supports_executable_check", "overreaches",
             "citation_locatable", "correct_refusal_or_downgrade", "notes"]
    old_path = Path("phase3/medrag/development_questions.json")
    held_path = out / "held_questions.json"
    old = load_json(old_path)
    held = load_json(held_path)
    historical = ([("positive", INTENTS[intent][0], intent, "clinical_photo") for intent, _ in old["positive"]]
                  + [("unsupported", text, None, "clinical_photo") for text in old["unsupported"]]
                  + [("mismatch", INTENTS[intent][0], intent, modality)
                     for intent, modality in old["modality_mismatch"]])
    retriever = MedRAG()
    if not retriever.manifest():
        raise ValueError("Existing locked local StatPearls index is unavailable")
    info, counts = [], {}
    for prefix, questions in (("historical", historical), ("held", held["questions"])):
        counts[prefix] = Counter()
        for i, (category, question, intent, modality) in enumerate(questions, 1):
            result = retriever.retrieve(intent, modality, k=5)
            counts[prefix][category] += 1
            counts[prefix][result["status"]] += 1
            info.append({"question_id": f"{prefix}-{i:02}", "question": question, "modality": modality,
                         "query_intent": intent, "source_version": result["corpus_version"],
                         "display_status": result["status"], "evidence": result["evidence"]})
    write_json(vault / "local_review_material.json", info)
    (vault / "local_review_material.json").chmod(0o600)
    for rater in ("A", "B"):
        file = vault / f"private_{rater}" / "medrag.csv"
        file.parent.mkdir(mode=0o700, exist_ok=True)
        if file.exists():
            continue
        with file.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["question_id", "question", "modality", "source_id", "retriever_status", *flags])
            for item in info:
                sources = [e["source_id"] for e in item["evidence"]] or [""]
                for source in sources:
                    writer.writerow([item["question_id"], item["question"], item["modality"], source,
                                     item["display_status"], *("" for _ in flags)])
        file.chmod(0o600)
    previous_monet = root / "phase3/monet/annotation/policy_validation-8781a7d7f52c8dfc"
    monet = {}
    for rater in ("A", "B"):
        with (previous_monet / f"rater_{rater}.csv").open() as handle:
            records = list(csv.DictReader(handle))
        labels = [r["decision"] for r in records]
        monet[rater] = {"template_rows": len(records), "filled_labels": sum(bool(v.strip()) for v in labels)}
    write_json(out / "review_preparation.json",
               {"historical_questions_sha256": digest(old_path.read_bytes()),
                "new_questions_sha256": digest(held_path.read_bytes()),
                "index_version": retriever.manifest()["index_version"],
                "retrieval_summary": counts, "monet_template_status": monet,
                "human_medrag_submissions_evaluated": 0, "api_requests": 0,
                "review_material": "local only", "gate": "blocked_pending_two_independent_reviewers"})
    print(counts, monet, flush=True)


if __name__ == "__main__":
    main()
