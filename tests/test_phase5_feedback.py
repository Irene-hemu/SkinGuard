import pytest

from skinguard.phase5_gpt import validate
from skinguard.phase5_feedback import rule, window
from skinguard.phase4_development import Acquisition
from skinguard.phase4_window import TOOLS
from skinguard.runtime import SECOND
from skinguard.store import encode


def test_one_check_per_round_and_no_unobserved_hints():
    cases = {str(i): {"p": i / 20} for i in range(8)}
    scores = {c: row["p"] for c, row in cases.items()}
    session = Acquisition(scores,dict.fromkeys(TOOLS,1),5,lambda c,t: (.9,1.))
    view, actions, evidence = window(cases,scores,session,2,5,True,{})
    assert not evidence
    assert all("match" not in row and "dino" not in row for row in view["slots"])
    invalid = {"actions":["1M","1D","2D","3D","4D"],"stop":False,"reason":"boundary"}
    with pytest.raises(ValueError):
        validate(encode(invalid),view)
    case, tool = actions["1D"]
    assert tool == SECOND
    session.acquire(case,tool)
    masked, options, refs = window(cases,scores,session,2,4,False,{})
    assert not refs
    assert all("match" not in row for row in masked["slots"])
    assert (case,SECOND) not in options.values()
    assert validate(encode(rule(masked)),masked) == rule(masked)


def test_empty_retrieval_abstains_and_does_not_change_actions():
    scores = {str(i):i/20 for i in range(7)}
    cases = {c:{"p":s} for c,s in scores.items()}
    session = Acquisition(scores,dict.fromkeys(TOOLS,1),5,lambda c,t:(.99,2.))
    session.acquire("5",SECOND)
    masked = window(cases,scores,session,2,4,False,{})
    empty = window(cases,scores,session,2,4,True,{"contour":[],"surface":[]})
    assert masked == empty
    assert session.spent == 1
