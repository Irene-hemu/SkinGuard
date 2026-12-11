from skinguard.phase3_policy import global_candidates, select_candidate, validate_action
from skinguard.runtime import SECOND, STABILITY


def workbench():
    cases = [
        {"id": str(i), "base": 0, "risk": i / 10, "observations": {}}
        for i in range(8)
    ]
    return {"cases": cases, "k": 3, "budget": 3, "spent": 0, "revision": 4}


def test_candidates_cover_cases_and_tools_with_one_shared_shortlist():
    run = workbench()
    options = global_candidates(run)
    assert len(options) <= 12
    assert len({item["case_id"] for item in options}) >= 3
    assert {item["tool_id"] for item in options} == {SECOND, STABILITY}
    assert all(select_candidate(options, name, 0) in options for name in ("Fixed-first", "High-risk", "Boundary", "Random"))


def test_action_from_old_revision_is_rejected():
    run = workbench()
    item = global_candidates(run)[0]
    assert validate_action(run, item["candidate_id"]) == item
    run["revision"] += 1
    assert validate_action(run, item["candidate_id"]) is None


def test_observed_actions_and_unaffordable_actions_are_hidden():
    run = workbench()
    run["spent"] = 2
    run["cases"][-1]["observations"][SECOND] = {"unexpected_secret": "not admissible"}
    options = global_candidates(run)
    assert all(item["tool_id"] == SECOND and item["case_id"] != "7" for item in options)
    assert all("unexpected_secret" not in item for item in options)
