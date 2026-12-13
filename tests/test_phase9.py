import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase9_core as core
from phase9_signal import align
from phase9_select import gate, fusion, ranks
from phase8_images import photo
from skinguard.phase9_replay import page


def test_phase9_no_transport():
    with pytest.raises(PermissionError):
        core.remote()


def test_phase9_deadline(monkeypatch):
    monkeypatch.setattr(core,"now",lambda:"9999")
    with pytest.raises(RuntimeError):
        core.check()


@pytest.mark.parametrize("kw",[dict(generations=3001),dict(sequences=16001),dict(gpu_hours=24.01)])
def test_phase9_limits(monkeypatch,kw):
    monkeypatch.setattr(core,"now",lambda:"2000")
    with pytest.raises(RuntimeError):
        core.check(**kw)


def test_phase9_bad_images_and_scores():
    for r in (dict(valid=False),dict(valid=True,split="test")):
        with pytest.raises(AssertionError):
            photo(r)
    assert align([5,1],[3,5])==3
    assert align([3,5],[5,1])==-3
    with pytest.raises(AssertionError):
        align([0,float("nan")],[2,3])


def test_phase9_derangement():
    groups = dict(a=1,b=1,c=2,d=2)
    x = core.mismatch(groups,groups)
    assert set(x)==set(x.values()) and all(groups[s]!=groups[t] for s,t in x.items())
    with pytest.raises(ValueError):
        core.mismatch("ab",groups)
    assert ranks(dict(a=1,b=1,c=2))==dict(a=.5,b=.5,c=1.)


def test_phase9_missing_signal_and_component():
    data = dict(train={"a":{"S04":1}},valid={"b":{"S04":2}})
    with pytest.raises(AssertionError):
        fusion(data,{"a":1},{},dict(a=1,b=1),"V04",.1)
    with pytest.raises(KeyError):
        fusion(data,{"a":1},{},dict(a=1,b=2),"V04",.1)


def test_phase9_no_weakening():
    rows = [dict(arm="V04",fold=f,selected=True,fn=40,n=100,real=10,noV=9,wrong=8,
                 real_ap=.4,noV_ap=.4) for f in range(4)]
    assert gate(rows,"V04")["pass_gate"]
    rows[0]["real"] = 9
    assert not gate(rows,"V04")["pass_gate"]


def test_phase9_public_replay():
    html = page()
    assert "46/81" in html and "47/81" in html and html.count("<tr>")==8
    assert ".runtime" not in html and "<img" not in html
