"""P1 safety boundaries using synthetic observations and local checks only."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase7_agent as agent
from phase7_baselines import evidence, features, replay
from phase7_common import K, N, OUT, RUN, fp, load, order, seal
from phase7_rag import panel, retrieve
from phase7_roles import split
from phase7_permissions import check_receipt
from phase7_seal import stage_result
from skinguard.phase7_full_evidence_review import replay as web_replay
from skinguard.store import Problem


def case():
    return dict(F=[.1,-1],D=[.2,-2],M=[.3]*12,pct=[.4]*12)


def test_outer_label_and_private_field_perturbation():
    folds = {"0":dict(risk_oof={"a":{}},outer_hold={"b":{}})}
    labels = dict(a=dict(cluster=1,y=1),b=dict(cluster=2,y=0))
    first = split(folds,labels)
    labels["b"]["y"] = 1
    assert split(folds,labels)==first=={"0":{"a":1}}
    for arm in ("A0","A1","A4","A5"):
        clean = agent.context(case(),arm,"decision",[])
        changed = agent.context(dict(case(),y=1,id="secret",skin="secret",patient="secret"),arm,"decision",[])
        assert clean==changed
    labels["b"]["cluster"]=1
    with pytest.raises(AssertionError):
        split(folds,labels)


def test_no_unobserved_cache_and_anonymous_channels(monkeypatch):
    h = [dict(queries=["example"])]
    monkeypatch.setattr(agent,"panel",lambda qs: [{"text":"not exposed"}])
    masked = agent.context(case(),"A5","feedback",h)
    monkeypatch.setattr(agent,"panel",lambda qs: [])
    assert masked==agent.context(case(),"A5","feedback",h)
    assert not set(agent.NAMES)&agent.observation(case(),"A0")["M"].keys()
    assert agent.observation(case(),"hidden")==agent.observation(dict(case(),M=[.1]*12),"hidden")


def test_missing_not_imputed_as_absence():
    e = evidence(dict(p=.1,logit=-1,second=[.2,-2]),None,np.zeros((2,12)))
    assert e["pct"] is None and agent.observation(e,"A1")["M"] is None
    assert features(e)[-1]==1 and features(e)[4:-1]==[.5]*12
    with pytest.raises(AssertionError):
        evidence(dict(p=.1,logit=-1,second=[.2,-2]),[float("nan")]*12,np.zeros((2,12)))


def test_budget_refusal_and_stop():
    spec = agent.schema("feedback",0,True)
    agent.validate(dict(reason="no useful query",queries=[]),spec)
    with pytest.raises(ValueError):
        agent.validate(dict(reason="check mimics",queries=["one","two"]),spec)
    with pytest.raises(ValueError):
        panel(["x"]*4)
    for q in ["microscopy", "biopsy","palpation","dermoscopy","histopathology"]:
        assert not retrieve(q)
    # Input permissions are enforced at the Agent boundary. FTS is a private
    # local keyword matcher with no filesystem or network dispatch.
    for q in ["/home/user/123", "/home/user", "patient:123", "https://untrusted"]:
        with pytest.raises(ValueError):
            check_receipt(dict(reason="check mimics",queries=[q]),spec)


def decision():
    return dict(review_priority=99,classification="indeterminate",review_recommendation="uncertain",
                evidence_ids=[1],observed_fields_used="F,D",supporting_facts="F calibrated signal",
                counterevidence="D calibrated signal",uncertainty="high",reason="insufficient context")


@pytest.mark.parametrize("bad", [dict(evidence_ids=[0]),dict(evidence_ids=[2]),dict(review_priority=True),
                                dict(review_priority=101),dict(reason="biopsy confirmed cancer"),
                                dict(observed_fields_used="F,D,M"),dict(patient="invented")])
def test_illegal_decision_rejected(bad):
    spec = agent.schema("decision",1,False)
    assert agent.validate(decision(),spec)==decision()
    with pytest.raises(ValueError):
        agent.validate(decision()|bad,spec)


def test_no_fallback_on_missing_receipt(tmp_path):
    with pytest.raises(FileNotFoundError):
        stage_result(tmp_path,"lock","key",case(),"A1","decision",[])


def test_hash_ties_and_immutable_replay(tmp_path):
    assert sum(K)==117 and sum(N)==590
    for n,k in zip(N,K):
        scores = {str(i):0 for i in range(n)}
        q = order(scores)[:k]
        assert len(set(q))==n//5 and q==order(dict(reversed(list(scores.items()))))[:k]
        assert q!=order(scores,123)[:k]
    path = tmp_path/"example.json"
    seal(path,q)
    seal(path,q)
    with pytest.raises(ValueError):
        seal(path,q[::-1])


def test_closed_api_and_replay_only(tmp_path):
    if (OUT/"P1_AGENT_SCHEMA.json").exists():
        lock = load(OUT/"P1_AGENT_SCHEMA.json")
        assert lock["local_only"] and lock["api"]==0
    with pytest.raises(Problem):
        web_replay(tmp_path,1,1)
    with pytest.raises(Problem):
        web_replay(tmp_path,4,1)


def test_sealed_web_and_matched_replay():
    if not (RUN/"sealed0.json").exists() or not (OUT/"P1_RANKING_SEAL.json").exists():
        pytest.skip("requires complete private P1 receipts")
    data = web_replay(RUN.parent,0,1)
    assert data["mode"]=="sealed_replay" and data["comparisons"]["A4"]
    pack = load(RUN/"sealed0.json")
    base = load(RUN/"base0.json")
    assert fp(pack)==load(OUT/"P1_RANKING_SEAL.json")["folds"]["0"]
    for s,r in pack["rows"]["A4"].items():
        assert pack["scores"]["S10"][s]==replay(base["cases"][s],r["docs"],base["transfer"])
        assert pack["scores"]["A4"][s]==r["decision"]["review_priority"]


def test_scheduler_honors_zero_query_and_feedback_stop(tmp_path, monkeypatch):
    """Exercise branch scheduling only, never a performance receipt."""
    import phase7_run
    stages = []

    def inspect(llm, folder, jobs, stage, lock):
        stages.append((stage, len(jobs)))
        if stage == "decision":
            assert sorted(len(j[2]) for j in jobs.values()) == [1, 2]
            return {key: decision() for key in jobs}
        return {key: {"reason": "check mimics", "queries": ["mimics"] if
                      stage == "plan" and key.endswith("_one") else []} for key in jobs}

    monkeypatch.setattr(phase7_run, "batch", inspect)
    phase7_run.run(None, tmp_path, {"zero": case(), "one": case()}, ["A4"], "test")
    assert stages == [("plan", 2), ("feedback", 1), ("decision", 2)]


def test_existing_ledger_read_only():
    import sqlite3
    path = RUN.parent / "phase2_llm.sqlite"
    if not path.is_file():
        pytest.skip("requires private historical ledger")
    conn = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    try:
        cap = conn.execute("select request_cap from phase2_global_limits").fetchone()[0]
        assert cap == 110
        assert conn.execute("select count(*) from phase2_calls").fetchone()[0] == 108
    finally:
        conn.close()
