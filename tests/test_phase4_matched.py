import pytest

from skinguard.phase4_matched import matched_views, select_e5


def plan(evidence):
    return {
        "hypothesis": {"query_intent": "image_limit", "allowed_check_candidates": ["a", "b"]},
        "candidates": [{"action_id": "a", "tool": "dino", "availability": "ready"},
                       {"action_id": "b", "tool": "monet", "availability": "ready"}],
        "retrieval": {"evidence": evidence},
    }


def test_arms_share_reviewed_views_except_e2_retrieval():
    candidate = plan([{"evidence_id": "ref", "source_id": "source", "source_version": "v1",
                       "review_status": "pending_two_reviewers", "excerpt": "private text"}])
    reviewed = {("source", "v1", "image_limit"): {"dino"}}
    views = matched_views(candidate, reviewed_actions=reviewed)
    assert views["E4"] == views["E5"]
    assert views["E2"] == views["E4"] | {"evidence": []}
    assert views["E4"]["evidence"] == [{"evidence_id": "ref", "allowed_action_ids": ["a"]}]
    assert "private text" not in repr(views)
    assert candidate["retrieval"]["evidence"][0]["review_status"] == "pending_two_reviewers"


def test_unreviewed_evidence_cannot_select_a_medical_action():
    candidate = plan([{"evidence_id": "ref", "source_id": "source", "source_version": "v1"}])
    views = matched_views(candidate, reviewed_actions={("source", "v0", "image_limit"): {"dino"}})
    assert views["E4"]["evidence"] == []
    assert select_e5(views["E5"], {"a": 99.0, "b": 100.0})["action_id"] == "stop"


def test_e5_selects_a_positive_reviewed_check_with_cost_normalized_voi():
    evidence = [{"evidence_id": "ref", "source_id": "source", "source_version": "v1"}]
    reviews = {("source", "v1", "image_limit"): {"dino", "monet"}}
    view = matched_views(plan(evidence), reviewed_actions=reviews)["E5"]
    assert select_e5(view, {"a": 0.01, "b": 0.1}) == {"action_id": "b", "evidence_ids": ["ref"]}
    assert select_e5(view, {"a": 0, "b": -1})["action_id"] == "stop"


def test_stale_candidates_or_voi_for_hidden_action_are_rejected():
    candidate = plan([])
    candidate["hypothesis"]["allowed_check_candidates"] = ["a"]
    with pytest.raises(ValueError, match="candidate"):
        matched_views(candidate, reviewed_actions={})
    view = matched_views(plan([]), reviewed_actions={})["E5"]
    with pytest.raises(ValueError, match="VOI"):
        select_e5(view, {"hidden": 0.1})
