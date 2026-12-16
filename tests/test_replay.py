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
