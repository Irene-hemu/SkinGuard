"""Issue local independent review credentials or summarize submitted human evidence."""
import argparse
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import roc_auc_score

from skinguard.data import load_json, write_json
from skinguard.phase3_monet import run_monet
from skinguard.phase4_review import KINDS, RATERS, ReviewStore, reviewed_rag_actions
from skinguard.vision import real_cases


def paired_review(store, kind, keys):
    if any(store.receipt(rater, kind) is None for rater in RATERS):
        return None
    entries = [{tuple(row[k] for k in keys): row for row in load_json(store.submission_path(rater, kind))}
               for rater in RATERS]
    if entries[0].keys() != entries[1].keys():
        raise ValueError("The two reviewer forms have different inventories")
    return {key: (entries[0][key], entries[1][key]) for key in entries[0]}


def concept_summary(store):
    pairs = paired_review(store, "monet", ("case_token", "concept_id"))
    if pairs is None:
        return None
    cases = {row["id"]: row for row in real_cases(store.root, "policy_validation")}
    payloads = {}
    by_concept = defaultdict(list)
    for (token, concept), (left, right) in pairs.items():
        case_id = store.image_case(token)
        if case_id not in payloads:
            result = run_monet(store.root, cases[case_id])
            payloads[case_id] = {r["concept_id"]: r["raw_similarity"] for r in result.get("concepts", [])}
        by_concept[concept].append((left["decision"], right["decision"], payloads[case_id].get(concept)))
    supplied = {}
    for concept, rows in by_concept.items():
        agreed = [(int(first == "present"), score) for first, second, score in rows
                  if first == second and first in {"present", "absent"} and score is not None]
        npos = sum(y for y, _ in agreed)
        nneg = len(agreed)-npos
        auc = float(roc_auc_score(*zip(*agreed))) if npos and nneg else None
        supplied[concept] = {"n": len(rows), "exact_agreement": sum(a == b for a,b,_ in rows),
                             "usable_present": npos, "usable_absent": nneg, "auc": auc,
                             "eligible_for_held_development_validation": npos >= 5 and nneg >= 5 and auc >= .65}
    return supplied


def medrag_summary(store):
    pairs = paired_review(store, "medrag", ("question_id", "source_id"))
    if pairs is None:
        return None
    held = load_json(Path("phase4/medical_review/held_questions.json"))
    classes = {f"historical-{i:02}": "positive" if i <= 20 else "decline" for i in range(1,31)}
    classes.update({f"held-{i:02}": "positive" if row[0] == "positive" else "decline"
                    for i, row in enumerate(held["questions"], 1)})
    by_question = defaultdict(list)
    locate = []
    for (question, source), responses in pairs.items():
        if source:
            locate.append(all(r["citation_locatable"] == "yes" for r in responses))
        by_question[question].append(responses)
    metrics = {"historical": {"positive": [], "decline": []}, "held": {"positive": [], "decline": []}}
    for question, responses in by_question.items():
        category = classes[question]
        if category == "positive":
            supported = any(all(all(r[k] == "yes" for k in ("answers_question","photo_applicable",
                                                           "supports_executable_check","citation_locatable"))
                                and r["overreaches"] == "no" for r in pair) for pair in responses)
        else:
            supported = all(all(r["correct_refusal_or_downgrade"] == "yes" for r in pair) for pair in responses)
        metrics[question.split("-")[0]][category].append(supported)
    return {"questions": {role: {category: {"passed": sum(flags), "total": len(flags)}
                                  for category, flags in values.items()} for role, values in metrics.items()},
            "locatable": {"passed": sum(locate), "total": len(locate)}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--issue-review-tokens", action="store_true")
    options = parser.parse_args()
    root = Path(".runtime")
    store = ReviewStore(root)
    if options.issue_review_tokens:
        store.initialize()
        print(f"Local private credential file: {(store.vault / 'tokens.json').resolve()}")
    status = {"submissions": {kind: sum(store.receipt(rater, kind) is not None for rater in RATERS)
                              for kind in KINDS},
              "monet_agreement": concept_summary(store), "medrag_agreement": medrag_summary(store),
              "reviewed_rag_action_mappings": sum(map(len, reviewed_rag_actions(store).values())),
              "formal_enabled": False,
              "note": "Summarization does not authorize concepts, evidence mappings, or remote use."}
    write_json(Path("phase4/medical_review/submission_status.json"), status)
    print(status)


if __name__ == "__main__":
    main()
