"""Read-only independent ranking, input, ledger and conditional inference audit."""
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from phase7_common import RUN, P0, filehash, fp, load, K, N, SEED
from phase7_roles import cohort, split
from phase8_core import O, R
from phase8_evaluate import evaluate
from phase8_gateway import synthetic
from phase8_report import costs, mechanism
from phase8_select import evaluate as inner
from phase8_seal import build


def read(name):
    with (O/f"P8_{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def compare(name,rows):
    old=read(name)
    for a,b in zip(old,rows,strict=True):
        assert all(a[k]==("" if v is None else str(v)) for k,v in b.items()),name


def audit_receipts():
    totals=Counter()
    for path in R.glob("*.jobs"):
        jobs=load(path)
        assert fp(jobs)==load(path.with_suffix(".done"))
        assert len({j["id"] for j in jobs})==len(jobs)
        for i in range(0,len(jobs),64):
            chunk=jobs[i:i+64]
            rec=load(R/f"{path.stem}.{i}.receipt")
            assert rec["hash"]==fp(chunk)
            for j,row in zip(chunk,rec["rows"],strict=True):
                assert j["id"]==row["id"] and min(row["tokens"])>0
                totals[row["finish"]]+=1
                if row["finish"]=="length":
                    if path.stem!="7-repair":
                        retry=load(R/(path.stem+"-retry.jobs"))
                        assert j["id"] in {x["id"] for x in retry}
                    continue
                ans=json.loads(row["raw"])
                assert set(ans)==set(j["schema"]["required"])
                for k,v in ans.items():
                    rule=j["schema"]["properties"][k]
                    if "enum" in rule:
                        assert v in rule["enum"]
                    if rule["type"]=="integer":
                        assert type(v)==int and rule["minimum"]<=v<=rule["maximum"]
    assert totals=={"stop":17814,"length":22}
    assert load(O/"P8_AGENT_SCHEMA.json")["jobs"]==fp({p.name:filehash(p) for p in R.glob("*.jobs")})
    assert load(O/"P8_RANKING_SEAL.json")["receipts"]==fp({p.name:filehash(p) for p in R.glob("*.receipt")})
    print("Receipt integrity",dict(totals))


def independent():
    old=[]
    packs=[]
    for f in range(4):
        d=load(R/f"rank{f}.json")
        assert build(f)==d
        packs.append(d)
        old.extend(load(RUN/f"sealed{f}.json")["rows"]["A4"].values())
        base=d["scores"]["S04"]
        tie=lambda s:hashlib.sha256(f'[{SEED},"{s}"]'.encode()).hexdigest()
        sort=lambda x:sorted(x,key=lambda s:(-x[s],tie(s)))
        original=sort(base)
        width=N[f]//10
        k=K[f]
        win=original[k-width:k+width]
        assert win==d["window"]
        for arm in ("B","C","anon","named"):
            limited=(arm=="C" or arm in ("anon","named") and d["selected"]=="C")
            ids=win if limited else original
            answers=d["runs"]["anon" if arm=="anon" else "named"]
            vals={s:sum(v<=base[s] for v in base.values())/len(base)+
                  {"up":.05,"down":-.05,"hold":0}[answers[s]["move"]] for s in ids}
            q=(original[:k-width]+sort(vals)[:width]) if limited else sort(vals)[:k]
            assert q==d["queues"][arm]
        for arm,scores in d["scores"].items():
            assert scores.keys()==base.keys() and len(scores)==N[f]
            assert sort(scores)[:k]==d["queues"][arm]
    assert sum(x["decision"]["review_priority"]==20 for x in old)==541
    assert sum(x["decision"]["reason"]=="M unreliable" for x in old)==587
    assert all(x["decision"]["review_recommendation"]=="review" for x in old)
    assert sum(x["queries"][-1] in x["queries"][:-1] for x in old)==550
    truth=cohort()
    folds=load(".runtime/phase4/nested_predictions.json")["folds"]
    fits=split(folds,truth)
    data=load(P0/"inner.json")
    for f,y in fits.items():
        assert y==load(RUN/f"fit{f}.json")
        changed={s:v if s in y else dict(v,y=1-v["y"]) for s,v in truth.items()}
        assert split({f:folds[f]},changed)[f]==y
        split({k:v for k,v in data.items() if k.startswith(f+"-")},{s:truth[s] for s in y})
    keyed={hashlib.sha256(f'["phase7","{s}"]'.encode()).hexdigest()[:16]:v for s,v in truth.items()}
    rng=np.random.default_rng(SEED)
    w={}
    for d in packs:
        ids=d["scores"]["S04"]
        groups=sorted({keyed[s]["cluster"] for s in ids})
        n=len(groups)
        counts=rng.multinomial(n,[1/n]*n,size=2200)
        for s in ids:
            if keyed[s]["y"]:
                w[s]=counts[:,groups.index(keyed[s]["cluster"])]
    assert len(w)==81
    q={}
    draws={}
    for row in read("SUMMARY"):
        a=row["arm"]
        q[a]=set().union(*(d["queues"][a] for d in packs))
        assert len(q[a])==117 and len(q[a]&w.keys())==int(row["hits"])
        draws[a]=sum(w[s] for s in q[a] if s in w)
        for col,metric in [("ap",average_precision_score),("auc",roc_auc_score)]:
            value=0
            for d in packs:
                x=d["scores"][a]
                value+=len(x)*metric([int(s in w) for s in x],list(x.values()))
            assert abs(value/590-float(row[col]))<1e-10
    for row in read("PAIRWISE"):
        a,b=row["arm"],row["ref"]
        lo,hi=np.percentile((draws[a]-draws[b])*100/sum(w.values()),[2.5,97.5])
        assert np.allclose([lo,hi],[float(row["low"]),float(row["high"])])
    print("Labels isolated, historical failures, four seals, 590 queues, 81 FN, AP/AUROC and 2200 draws per pair verified")


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    frozen=load(O/"P8_FROZEN.json")
    lock=load(O/"P8_PROTOCOL_LOCK.json")
    for hashes in [frozen["files"],lock["prior"],load("reports/phase7_p1/P1_FROZEN.json")["files"]]:
        assert all(filehash(p)==h for p,h in hashes.items())
    assert all(filehash(Path("scripts")/p)==h for p,h in lock["scripts"].items())
    with sqlite3.connect("file:.runtime/phase2_llm.sqlite?immutable=1&mode=ro",uri=True) as con:
        assert con.execute("select count(*) from phase2_calls").fetchone()[0]==108
    for kind,expected in [("pair","B"),("color","blue")]:
        rec=load(R/f"{kind}.end")
        assert load(R/f"{kind}.start")["hash"]==fp(synthetic(kind))
        assert rec["model_actual"]=="gpt-6-luna" and rec["stream_complete"]
        assert json.loads(rec["answer"])["answer"]==expected
    audit_receipts()
    rows=[r for f in range(4) for r in inner(f)]
    assert fp(rows)==load(O/"P8_SELECTION_LOCK.json")["inner"]
    compare("INNER",rows)
    independent()
    for name,records in evaluate(False).items():
        compare(name,records)
    compare("COSTS",costs())
    compare("EVIDENCE_ABLATION",mechanism())
    print("Frozen files",len(frozen["files"]),"old ledger 108, synthetic gateway 2, G3 STOP, no E4")


if __name__=="__main__":
    main()
