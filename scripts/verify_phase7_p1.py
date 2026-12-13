"""Read-only P1 audit. No encoder, LLM or network. Run with -B, never -O."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from phase7_common import OUT, RUN, P0, K, N, SEED, REG, fp, filehash, load
from phase7_rag import db, retrieve, verify_doc
from phase7_seal import MAIN, EXTRA, audit_fold


def rows(name):
    with (OUT/f"P1_{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def independent_slot(c):
    return hashlib.sha256(f'["phase7","{c}"]'.encode()).hexdigest()[:16]


def ranked(scores,seed=20261213):
    return sorted(scores,key=lambda c:(-scores[c],hashlib.sha256(f'[{seed},"{c}"]'.encode()).digest()))


def verify():
    if not __debug__:
        raise RuntimeError("Assertions required")
    freeze = load(OUT/"P1_FROZEN.json")
    for path,h in freeze["files"].items():
        assert filehash(path)==h,path
    for folder,h in freeze["receipts"].items():
        assert fp({p.name:filehash(p) for p in sorted((RUN/folder).glob("*.json"))})==h
    for name in ("PROTOCOL_LOCK","AGENT_SCHEMA"):
        assert all(filehash(p)==h for p,h in load(OUT/f"P1_{name}.json")["files"].items())
    lock=load(OUT/"P1_AGENT_SCHEMA.json")
    proof=load(OUT/"P1_RANKING_SEAL.json")
    assert proof["agent"]==fp(lock) and lock["local_only"] and lock["api"]==0
    anchors=load(OUT/"P1_QUESTIONS.json")
    old=load("phase3/medrag/development_benchmark.json")["positive"]
    sets={tuple(s["source_id"] for s in r["sources"]) for r in old}
    assert len(anchors)==len({q["query"] for q in anchors})==30
    for q in anchors:
        docs=retrieve(q["query"])
        ids=tuple(d["id"] for d in docs)
        assert all(verify_doc(d) for d in docs)
        if q["anchors"]:
            assert set(ids).intersection(q["anchors"]) and ids not in sets
        else:
            assert not docs
    assert db().execute("select count(*),count(distinct chapter_id) from passages").fetchone()[:]==(1694,176)
    print("G3 30/30 navigation and control checks, all chapters local")
    folds=load(".runtime/phase4/nested_predictions.json")["folds"]
    bank=load(P0/"bank.json")
    eligible=load(P0/"eligible.json")
    dimensions={r["id"]:r["dimensions"] for r in load(".runtime/data/runtime.json")}
    choice=load(OUT/"P1_SELECTION_LOCK.json")
    packs=[]
    exposures=0
    for f in range(4):
        data=folds[str(f)]
        base=load(RUN/f"base{f}.json")
        train=data["risk_oof"]
        assert train.keys()==load(RUN/f"fit{f}.json").keys()
        assert not train.keys() & data["outer_hold"].keys()
        ref=np.array([bank[c] for c,r in train.items() if not r["base"] and bank[c] is not None])
        for c,r in data["outer_hold"].items():
            s=independent_slot(c)
            if r["base"]:
                assert s not in base["cases"]
                continue
            e=base["cases"][s]
            assert e["F"]==[r["p"],r["logit"]] and e["D"]==r["second"]
            assert e["M"]==bank[c] and eligible[c]==(min(dimensions[c])>=224)==(e["M"] is not None)
            if e["M"] is not None:
                assert len(e["M"])==12 and np.isfinite(e["M"]).all()
                assert e["pct"]==[np.count_nonzero(x<=v)/len(x) for x,v in zip(ref.T,e["M"])]
                exposures+=1
            else:
                assert e["pct"] is None
        assert len(base["cases"])==N[f]
        selection=choice[str(f)]
        def objective(i):
            v=selection["metrics"][i]
            return (-sum(x["hits"] for x in v),-sum(x["n"]*x["ap"] for x in v)/sum(x["n"] for x in v),
                    [0,1,1,1,2,3,3,3,3,4][int(i[1:])],i)
        for key,n in (("visual",8),("independent",10)):
            assert selection[key]==min([f"S0{i}" for i in range(n)],key=objective)
        pack,stats,ab=audit_fold(f,fp(lock))
        assert fp(pack)==proof["folds"][str(f)]==fp(load(RUN/f"sealed{f}.json"))
        for r in stats:
            assert {k:str(v) for k,v in r.items()} in rows("AGENT_RUNS")
        for a in MAIN+EXTRA:
            assert len(pack["rows"][a])==N[f]
            for s,r in pack["rows"][a].items():
                assert r["decision"]["review_priority"]==pack["scores"][a][s]
                assert all(1<=i<=len(r["docs"]) for i in r["decision"]["evidence_ids"])
                if a in ("A0","A1","A5","masked","hidden","threshold"):
                    assert not r["docs"]
        for a,v in pack["scores"].items():
            if not a.startswith("B") and a!="old_Feedback":
                assert ranked(v)[:K[f]]==pack["queues"][a]
        packs.append(pack)
    assert exposures==587
    print("G0/G1/G2/G4 four fold seals, 590 D, 587 M, fitted ECDF, inner choices, 8260 receipts and rankings")
    # End of pre-label checks. Recalculate metrics from separate P0 development truth.
    truth={independent_slot(r["id"]):r for path in (P0/"data/truth").glob("*.json") for r in load(path)}
    malignant={c for c,r in truth.items() if r["y"]}
    pools=[set(p["scores"]["A4"]) for p in packs]
    assert len(truth)==1512 and len(malignant)==666 and len(set.union(*pools))==590
    assert [len(g&malignant) for g in pools]==[19,18,24,20]
    for f,data in folds.items():
        sets=[{truth[independent_slot(c)]["cluster"] for c in data[k]} for k in ("risk_oof","outer_hold")]
        assert sets[0].isdisjoint(sets[1])
    queues={a:set.union(*(set(p["queues"][a]) for p in packs)) for a in packs[0]["queues"]}
    assert len(rows("RANDOM"))==80 and len(rows("BASELINES"))==4*len(queues)
    for row in rows("BASELINES"):
        a,f=row["arm"],int(row["fold"])
        scores=packs[f]["scores"][a]
        assert int(row["hits"])==len(queues[a]&malignant&pools[f])
        x=np.array([float(v) for v in scores.values()])
        y=np.array([int(c in malignant) for c in scores])
        assert np.isclose(average_precision_score(y,x),float(row["ap"]))
        assert np.isclose(roc_auc_score(y,x),float(row["auc"]))
    for row in rows("SUMMARY"):
        q=queues[row["arm"]]
        assert len(q)==117 and len(malignant&q)==int(row["hits"])
    for row in rows("SKIN_SUMMARY"):
        g={c for c,r in truth.items() if r["group"]==row["group"]}
        q=queues[row["arm"]]
        assert len((g & malignant & set.union(*pools))-q)==int(row["residual"])
        assert len(q&g)==int(row["reviewed"])
    for row in rows("K_CURVES"):
        ids=set.union(*(set(ranked(p["scores"][row["arm"]])[:N[f]*int(row["percent"])//100]) for f,p in enumerate(packs)))
        assert (len(ids),len(ids&malignant))==(int(row["k"]),int(row["hits"]))
    rng=np.random.default_rng(20261213)
    weights={}
    for pool in pools:
        clusters=sorted({truth[c]["cluster"] for c in pool})
        n=len(clusters)
        draws=rng.multinomial(n,[1/n]*n,size=2200)
        for c in pool&malignant:
            weights[c]=draws[:,clusters.index(truth[c]["cluster"])]
    denom=sum(weights.values())
    estimates={a:sum((weights[c] for c in q&malignant),np.zeros(2200)) for a,q in queues.items()}
    for r in rows("PAIRWISE"):
        a,b=r["arm"],r["ref"]
        ci=np.percentile(100*(estimates[a]-estimates[b])/denom,[2.5,97.5])
        assert np.allclose(ci,[float(r["low"]),float(r["high"])])
        assert len((queues[a]-queues[b])&malignant)==int(r["gain"])
        assert len((queues[b]-queues[a])&malignant)==int(r["lost"])
    print("G5 independent queue hits, AP/AUROC, curves, strata, 2200 paired draws per comparison")
    assert all(int(r["remote"])==int(r["physical"])==0 for r in rows("COSTS"))
    assert sum(int(r["calls"]) for r in rows("AGENT_RUNS") if r["arm"] in MAIN)==5900
    print("G6 frozen files",len(freeze["files"]),"verified, zero remote inference")


if __name__=="__main__":
    verify()
