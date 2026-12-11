import pytest

from skinguard.phase4_development import Acquisition, evaluate, group_folds, verify_roles


def test_components_remain_disjoint_across_all_risk_folds():
    rows = [
        {"id": f"{cluster}-{i}", "patient": str(cluster), "cluster": str(cluster),
         "y": cluster % 2}
        for cluster in range(16) for i in range(2)
    ]
    outcomes = {row["id"]: row["y"] for row in rows}
    folds = group_folds(rows, outcomes)
    assert set(folds) == set(outcomes)
    assert set(folds.values()) == set(range(4))
    for cluster in range(16):
        assert folds[f"{cluster}-0"] == folds[f"{cluster}-1"]
    verify_roles({"train": rows[:16], "eval": rows[16:]})
    with pytest.raises(ValueError, match="patient"):
        verify_roles({"train": rows[:1], "eval": [dict(rows[1], cluster="other")]})


def test_budget_and_visibility_are_enforced_on_each_execution():
    def observe(case, tool):
        attempts.append((case, tool))
        return .99

    attempts = []
    session = Acquisition({"a": .1, "b": .2}, {"DINO": 1, "stable": 3}, 1, observe)
    assert session.visible("a") == (.1, {})
    with pytest.raises(ValueError):
        session.acquire("b", "stable")
    with pytest.raises(ValueError):
        session.acquire("other", "DINO")
    assert not attempts
    assert session.acquire("a", "DINO") == .99
    assert session.visible("b") == (.2, {})
    assert session.visible("a") == (.1, {"DINO": .99})
    with pytest.raises(ValueError):
        session.acquire("a", "DINO")
    assert session.spent == 1 and attempts == [("a", "DINO")]
    with pytest.raises(ValueError):
        Acquisition({"a": .1}, {"DINO": 1}, 0, observe).acquire("a", "DINO")
    assert attempts == [("a", "DINO")]


def test_independent_evaluator_matches_hand_counts():
    truth = {"a": 1, "b": 0, "c": 1, "d": 0, "e": 0}
    assert evaluate(truth, ["a"], k=1) == {
        "n": 5, "k": 1, "reviewed": 1, "initial_fn": 2, "captured_fn": 1,
        "residual_fn": 1, "capture": .5, "precision": 1.,
    }
    assert evaluate({"a": 0}, [], k=0)["capture"] is None
    with pytest.raises(ValueError):
        evaluate(truth, ["a", "a"], k=2)
