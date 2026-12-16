import numpy as np
import pytest
from skinguard.replay.base import partition, top


def test_fold_leakage():
    with pytest.raises(ValueError, match="overlap"):
        partition(3, [([0, 1], [1])])
    with pytest.raises(ValueError, match="repeat"):
        partition(2, [([0], [1]), ([0], [1])])


def test_tie_and_pool():
    assert top(np.arange(7)[::-1], np.array([9,1,1,1,1,1,1]), np.arange(7)>0).tolist() == [6,5]
    with pytest.raises(ValueError):
        top(np.arange(1), np.array([np.nan]), np.ones(1))


def test_scheduler_visibility_and_budget():
    from skinguard.replay.schedule import schedule, policy_fixed
    calls = []

    def lookup(i, mask, tool):
        calls.append((i, tool))
        return .2, .3 if tool != "M" else None

    _, spent, trace = schedule([.2]*10, lookup, 17, policy_fixed, 42)
    assert spent == len(calls) == len(set(calls)) == 17
    assert len(trace) == 4
    for slot in trace[0]["state"]["slots"]:
        assert slot["observed"] == {}
        assert set(slot) == {"slot", "initial", "risk", "observed", "available"}
    assert schedule([.1]*10, lookup, 5, lambda state: [], 42)[1] == 0


def test_scheduler_rejects_duplicate_before_lookup():
    from skinguard.replay.schedule import schedule
    with pytest.raises(ValueError, match="slot"):
        schedule([.2]*10, None, 5, lambda state: [{"slot": 1, "tool": "D"}]*2, 42)
