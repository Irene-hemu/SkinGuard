"""Synthetic leakage, failure and budget checks for matched PAD replay."""
import numpy as np
import pytest

from skinguard.phase4_development import verify_roles
from skinguard.phase6_heads import D, M, Head, fit_heads
from skinguard.phase6_policy import run
from skinguard.runtime import tie


def pool(n=12):
    return {str(i): dict(id=str(i), p=.2, logit=-1.) for i in range(n)}


def simulate(policy, budget, fetch, **kwargs):
    cases = pool()
    return run(policy, Head("base", {}), cases, dict.fromkeys(cases, True), fetch, 3, budget, **kwargs)


def test_no_hidden_cache_or_unknown_fields():
    def forbidden(*_):
        pytest.fail("read without authorized action")
    cases = pool()
    result = simulate(19, 0, forbidden)
    assert result["queue"] == sorted(cases, key=tie)[:3]
    cases["0"]["y"] = 1
    with pytest.raises(ValueError):
        run(3, Head("base", {}), cases, {}, forbidden, 3, 1)
    with pytest.raises(ValueError):
        simulate(17, 1, forbidden, training=(cases, cases))


def test_failure_cost_order_and_no_retries():
    calls = []
    def fail(c, t):
        calls.append((c, t))
    result = simulate(19, 25, fail)
    assert result["spent"] == len(set(calls)) == 24
    assert result["stop"] == "exhausted"
    assert len(result["queue"]) == 3
    for r in result["rounds"]:
        assert len({c for c, _, _ in r["actions"]}) == len(r["actions"]) <= 5
    with pytest.raises(ValueError):
        simulate(3, 2, fail, fixed=[dict(actions=[["0", D]])]*2)
    with pytest.raises(ValueError):
        simulate(19, 2, fail, fixed=[dict(actions=[["0", D], ["0", M]])])


def test_hidden_values_and_outcomes_cannot_affect_prior_actions():
    cases = pool()
    hidden = {c: {D: [.4, .1], M: [.1]*12, "y": 0} for c in cases}
    def execute():
        return run(19, Head("direct", {}), cases, dict.fromkeys(cases, True),
                   lambda c,t: hidden[c][t], 3, 11, seed=4)
    first = execute()
    for r in hidden.values():
        r["y"] = 1
    second = execute()
    assert first["rounds"] == second["rounds"] and first["queue"] == second["queue"]
    c, t, _ = first["rounds"][-1]["actions"][-1]
    hidden[c][t] = [.9, 1.] if t == D else [.8]*12
    third = execute()
    assert first["rounds"][:-1] == third["rounds"][:-1]
    assert [a[:2] for a in first["rounds"][-1]["actions"]] == [
        a[:2] for a in third["rounds"][-1]["actions"]]


def test_training_and_calibration_roles():
    left = dict(id="a", patient="a", cluster="same")
    right = dict(id="b", patient="b", cluster="same")
    for name in ("calibration", "validation", "outer"):
        with pytest.raises(ValueError):
            verify_roles({"fit": [left], name: [right]})
    cases = pool(32)
    labels = {c:int(c)%2 for c in cases}
    bank = {c:{D:[.1+int(c)/50, int(c)/10], M:[int(c)/50]*12} for c in cases}
    with pytest.raises(ValueError):
        fit_heads(cases, bank, labels | {"held": 1})
    models = fit_heads(cases, bank, labels)
    assert np.isclose(models["ref"]["D"]["mean"][1], np.mean([v[D][0] for v in bank.values()]))
    for name, params in models.items():
        head = Head(name, params)
        row, obs = cases["0"], bank["0"]
        assert head.score(row, obs) == head.score(row, dict(reversed(list(obs.items()))))
        assert head.score(row, {D:obs[D]}) == head.score(row, {D:obs[D], M:None})
        if name != "old":
            assert head.score(row, {D:None}) == row["p"]


@pytest.mark.parametrize("policy", [4, 9, 14, 22])
def test_seed_and_budget(policy):
    def fetch(c, t):
        return [.3, 0.] if t == D else [.2]*12
    one = simulate(policy, 7, fetch, seed=3)
    two = simulate(policy, 7, fetch, seed=3)
    assert one["spent"] == 7 and one["rounds"] == two["rounds"]


def test_unavailable_metadata_blocks_before_release():
    cases = pool()
    eligible = {c:c!="1" for c in cases}
    def release(c, t):
        assert t == M and c != "1"
        return [.2]*12
    r = run(11, Head("base", {}), cases, eligible, release, 3, 12)
    assert r["spent"] == 11 and r["stop"] == "exhausted"
    assert len(r["queue"]) == 3


def test_window_never_uses_unreleased_value():
    cases = pool()
    eligible = dict.fromkeys(cases, True)
    calls = []
    def release(c, t):
        assert (c,t) not in calls
        calls.append((c,t))
        return [.5, .1] if t == D else [.2]*12
    run(19, Head("direct", {}), cases, eligible, release, 3, 1)
    assert len(calls)==1 and calls[0]==(min(cases,key=tie), D)
