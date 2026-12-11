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
