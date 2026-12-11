import pytest

from skinguard.phase4_medical import allowed_checks, make_hypothesis, validate_choice
from skinguard.phase3_monet import MONET
from skinguard.runtime import SECOND


def snapshot():
    return {"id": "dev-case", "base": 0, "p": .2, "risk": .2, "logit": -1.4, "quality": {},
            "observations": {}, "excluded": []}


def test_unknown_monet_never_proposes_a_clinical_concept():
    case = snapshot()
    case["observations"][MONET] = {"status": "ok", "grade": "unknown",
                                  "concepts": [{"concept_id": "ulcer", "raw_similarity": .9}]}
    assert make_hypothesis(case).query_intent == "general_visible_morphology"
    assert "ulcer" not in repr(make_hypothesis(case))
    assert [a.tool for a in allowed_checks(case, 1)] == [SECOND]


def test_reject_stale_action_or_evidence_and_exhausted_budget():
    case = snapshot()
    actions = allowed_checks(case, 1)
    choice = {"action_id": actions[0].action_id, "evidence_ids": ["ev_current"],
              "reason": "independent score", "expected_observation": "numeric check"}
    assert validate_choice(choice, actions, {"ev_current"}) == actions[0]
    for bad in (choice | {"action_id": "arbitrary-tool"}, choice | {"evidence_ids": ["ev_old"]},
                choice | {"risk": .99}):
        with pytest.raises(ValueError):
            validate_choice(bad, actions, {"ev_current"})
    with pytest.raises(ValueError):
        validate_choice(choice, allowed_checks(case, 0), {"ev_current"})
