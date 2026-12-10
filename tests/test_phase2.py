from skinguard.phase2 import limits, reserve_action, initial_run
from skinguard.runtime import SECOND, STABILITY, demo_cases


def test_low_budget_is_global_and_zero_never_executes():
    assert limits(125,.2,.5) == (25,62)
    assert limits(2,.1,0) == (1,0)
    run = initial_run(None,demo_cases(),"Boundary",.2,0)
    assert reserve_action(run,(SECOND,STABILITY)) is None
    assert run["spent"] == 0


def test_second_model_is_only_ranked_after_observation():
    from skinguard.phase2 import observed_score
    run = initial_run(None,demo_cases(),"C2",.2,.5)
    case = next(row for row in run["cases"] if row["base"] == 0)
    case["future"] = {"score":.98}
    assert observed_score(None,case,"C2") == case["p"]
    case["observations"][SECOND] = {"score":.77,"status":"ok"}
    assert observed_score(None,case,"C2") == .77


def test_boundary_reserves_once_and_rejects_duplicate():
    run = initial_run(None,demo_cases(),"Boundary",.2,.5)
    execution = reserve_action(run,(SECOND,))
    assert execution["cost"] == 1
    assert reserve_action(run,(SECOND,)) == execution
    assert run["spent"] == 1
    case = next(c for c in run["cases"] if c["id"] == execution["case_id"])
    case["observations"][SECOND] = {"status":"failed"}
    run["execution"] = None
    assert reserve_action(run,(SECOND,))["case_id"] != case["id"]
