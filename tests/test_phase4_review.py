import json

import pytest

from skinguard.phase4_review import ReviewStore
from skinguard.store import Problem


def test_review_tokens_are_isolated_and_submissions_immutable(tmp_path):
    store = ReviewStore(tmp_path)
    store.initialize()
    keys = json.loads((store.vault / "tokens.json").read_text())
    assert set(keys) == {"A", "B"} and keys["A"] != keys["B"]
    assert store.identity(keys["A"]) == "A"
    with pytest.raises(Problem):
        store.identity(keys["A"][:-1])
    assert store.receipt("A", "monet") is None
    store.write_submission("A", "monet", [{"decision": "present"}])
    assert store.receipt("B", "monet") is None
    with pytest.raises(Problem):
        store.write_submission("A", "monet", [{"decision": "absent"}])
    assert store.receipt("A", "monet")["count"] == 1


def test_validate_full_monet_csv_before_accepting_submission(tmp_path):
    store = ReviewStore(tmp_path)
    store.initialize()
    phase3 = tmp_path / "phase3/monet/annotation/policy_validation-8781a7d7f52c8dfc"
    phase3.mkdir(parents=True)
    (phase3 / "rater_A.csv").write_text("case_token,concept_id,decision,notes\nblind-1,scale,,\n")
    good = "case_token,concept_id,decision,notes\nblind-1,scale,present,reviewed\n"
    assert store.parse("A", "monet", good) == [
        {"case_token": "blind-1", "concept_id": "scale", "decision": "present", "notes": "reviewed"}]
    for bad in (good.replace("blind-1", "unknown"), good.replace("present", "likely"),
                good + "blind-1,scale,present,duplicate\n", good.replace("reviewed", "reviewed,extra")):
        with pytest.raises(Problem):
            store.parse("A", "monet", bad)


def test_action_mapping_requires_two_positive_reviews_for_same_snapshot(tmp_path):
    from skinguard.phase4_review import RAG_FIELDS, reviewed_rag_actions
    from skinguard.runtime import SECOND

    store = ReviewStore(tmp_path)
    proof = {"question_id": "held-01", "source_id": "chapter-3", "query_intent": "image_quality",
             "source_version": "archive", "material_sha256": "frozen", "modality": "clinical_photo"}
    accepted = {field: "yes" for field in RAG_FIELDS} | {"overreaches": "no", "dino_action": "yes"}
    store.write_submission("A", "medrag", [proof | accepted])
    assert reviewed_rag_actions(store) == {}
    store.write_submission("B", "medrag", [proof | accepted])
    assert reviewed_rag_actions(store) == {("chapter-3", "archive", "image_quality"): {SECOND}}
    assert reviewed_rag_actions(store, development_only=True) == {}


def test_support_requires_same_specific_tool():
    from skinguard.phase4_review import shared_reviewed_tools, RAG_POSITIVE_FIELDS
    from skinguard.runtime import SECOND

    material = {"question_id": "historical-01", "source_id": "source", "source_version": "v",
                "material_sha256": "same", "modality": "clinical_photo", "query_intent": "texture",
                "overreaches": "no"} | dict.fromkeys(RAG_POSITIVE_FIELDS, "yes")
    dino = material | {"dino_action": "yes"}
    assert shared_reviewed_tools(dino, material | {"monet_action": "yes"}) == set()
    assert shared_reviewed_tools(dino, dino) == {SECOND}


def test_action_mapping_rejects_stale_or_unapproved_checks(tmp_path):
    from skinguard.phase4_review import RAG_FIELDS, reviewed_rag_actions

    store = ReviewStore(tmp_path)
    proof = {"question_id": "held-01", "source_id": "chapter-3", "query_intent": "image_quality",
             "source_version": "archive", "material_sha256": "frozen", "modality": "clinical_photo"}
    accepted = {field: "yes" for field in RAG_FIELDS} | {"overreaches": "no", "dino_action": "yes"}
    store.write_submission("A", "medrag", [proof | accepted])
    store.write_submission("B", "medrag", [proof | accepted | {"material_sha256": "changed"}])
    assert reviewed_rag_actions(store) == {}


def test_rag_csv_binds_review_to_server_evidence_snapshot(tmp_path):
    import csv
    import io

    store = ReviewStore(tmp_path)
    vault = store.vault / "medrag"
    table = vault / "private_A/medrag.csv"
    table.parent.mkdir(parents=True)
    fields = ("answers_question", "photo_applicable", "supports_executable_check", "overreaches",
              "citation_locatable", "correct_refusal_or_downgrade", "notes")
    table.write_text("question_id,source_id," + ",".join(fields) + "\nq1,s1," + ",".join("" for _ in fields) + "\n")
    (vault / "local_review_material.json").write_text(json.dumps([
        {"question_id": "q1", "question": "check", "query_intent": "quality", "modality": "clinical_photo",
         "source_version": "version-from-server", "evidence": [{"source_id": "s1", "excerpt": "local"}]}]))
    reader = csv.DictReader(io.StringIO(store.template("A", "medrag")))
    row = next(reader)
    out = io.StringIO()
    writer = csv.DictWriter(out, reader.fieldnames)
    writer.writeheader()
    writer.writerow(row | {field: "yes" for field in (*fields[:-1], "dino_action", "monet_action")})
    accepted = store.parse("A", "medrag", out.getvalue())[0]
    assert accepted["query_intent"] == "quality" and accepted["source_version"] == "version-from-server"
    assert len(accepted["material_sha256"]) == 64 and "excerpt" not in accepted
