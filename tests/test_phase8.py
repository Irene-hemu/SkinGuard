import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase7_agent import validate
from phase7_roles import split
from phase8_core import O, R, load, order, seal
from phase8_evidence import norm, search
from phase8_gateway import synthetic
from phase8_rank import adjust, window
from phase8_tasks import decision, windows
from skinguard.phase3_stream import SSEAccumulator, StreamRejected, http_failure, retry_after_deadline
from skinguard.phase8_replay import factory


def test_components_and_label_flip():
    data={"0":dict(risk_oof={"t":{}},outer_hold={"v":{}})}
    y=dict(t=dict(cluster=1,y=1),v=dict(cluster=2,y=1))
    before=split(data,y)
    y["v"]["y"]=0
    assert split(data,y)==before
    y["v"]["cluster"]=1
    with pytest.raises(AssertionError):
        split(data,y)


@pytest.mark.parametrize("bad",["real","image","concept","derived","case list",None])
def test_no_case_transport(bad):
    with pytest.raises(PermissionError):
        synthetic(bad)


def test_stream_truncated_and_throttled():
    stream=SSEAccumulator()
    stream.feed(b'data: {"choices":[{"delta":{"content":"{}"}}]}\n\n')
    with pytest.raises(StreamRejected):
        stream.decision()
    assert http_failure(429)=="API_RATE_LIMIT"
    assert retry_after_deadline("60",10)>=70


def test_debit_cannot_be_replaced(tmp_path):
    p=tmp_path/"pair.start"
    seal(p,{"at":1})
    with pytest.raises(ValueError):
        seal(p,{"at":2})


def test_mask_missing_and_bad_citation():
    e=dict(F=[.1,0],D=[.2,0],M=None,patient="private",image="private",y=1)
    j=decision("id",e,"B",.2,[])
    assert "private" not in str(j) and '"M":null' in str(j)
    ans=dict(move="hold",support="F",counter="D",cite="none")
    assert validate(ans,j["schema"])==ans
    for bad in [dict(cite="0"),dict(move="yes"),dict(support="M"),dict(extra="patient")]:
        with pytest.raises(ValueError):
            validate(ans|bad,j["schema"])


def test_duplicates_and_modality():
    if not (Path(__file__).resolve().parents[1] / ".runtime/phase3/medrag/statpearls.sqlite").is_file():
        pytest.skip("local MedRAG sqlite absent")
    assert norm("crusted ulceration")==norm("ulcer crust")
    docs=[]
    seen=set()
    assert search("pigmented carcinoma",seen,docs)=="added"
    assert search("carcinoma pigmentation",seen,docs)=="reject"
    assert search("histology biopsy",seen,docs)=="reject"
    assert len(seen)==1


def test_closed_windows_and_budget():
    scores={str(i):i for i in range(30)}
    ids=window(scores,6)
    assert len(ids)==6
    assert order(adjust(scores,6,dict.fromkeys(ids,"hold"),True))==order(scores)
    with pytest.raises(AssertionError):
        adjust(scores,6,{"unknown":"hold"},True)
    assert order(dict.fromkeys(ids,0))==order(dict.fromkeys(reversed(ids),0))
    for mode in ("T2","T3"):
        wins=list(windows(scores,mode))
        assert {s for _,w in wins for s in w}==scores.keys()
        assert all(set(w)&set(wins[(i+1)%len(wins)][1]) for i,(_,w) in enumerate(wins))


def test_private_replay_and_no_card_leak(tmp_path):
    if not (R/"rank0.json").exists():
        pytest.skip("private receipts unavailable")
    client=TestClient(factory(tmp_path))
    assert "phase8.html" in client.get("/").text
    assert client.get("/api/phase8").status_code==200
    assert client.get("/api/phase8/3/27").status_code==404
    assert client.get("/api/phase8/3/1",headers={"origin":"https://invalid.example"}).status_code==403
    row=client.get("/api/phase8/3/1").json()
    assert set(row)=={"architecture","used","action","retained"}
    for f in range(4):
        a=load(R/f"{f}-follow.paths")
        b=load(R/f"{f+4}-follow.paths")
        assert a.keys()==b.keys()
        for j in load(R/f"{f}-mechanism.jobs"):
            if j["id"].startswith("masked"):
                assert '"context":[]' in j["messages"][0]["content"]
