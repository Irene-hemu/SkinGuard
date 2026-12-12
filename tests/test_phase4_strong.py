from skinguard.phase4_strong import boundary_cases, predict_score


def test_reference_tie_prefers_current_ranking_at_equal_boundary_distance():
    cases = [{"id": str(i), "base": 0, "risk": p} for i, p in enumerate((.75, .5, .25))]
    assert [row["risk"] for row in boundary_cases(cases, 2)] == [.5, .75, .25]


def test_reference_score_uses_dino_only_after_successful_observation():
    heads = {"base": {"mean":[0.], "scale":[1.], "coef":[0.], "bias":0.},
             "dino": {"mean":[0.,0.,0.], "scale":[1.,1.,1.], "coef":[0.,0.,1.], "bias":0.}}
    case = {"base":0, "logit":0., "observations":{}, "excluded":[]}
    assert predict_score(heads, case) == .5
    case["observations"]["predict_second_model"] = {"status":"ok","score": .8,"logit": 1.4}
    assert predict_score(heads, case) > .8
    case["excluded"].append("predict_second_model")
    assert predict_score(heads, case) == .5
