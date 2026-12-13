"""Outcome boundary. Conditional inference on sealed whole-fold queues only."""
import numpy as np
from phase7_roles import cohort
from phase8_select import metrics
from phase9_core import *


def evaluate(write=False):
    lock = load(O/"P9_SELECTION_LOCK.json")
    packs = [load(R/f"full{f}.json") for f in range(4)]
    assert list(map(fp,packs))==lock["all_queues"]
    assert lock["protocol"]==filehash(O/"P9_PROTOCOL_LOCK.json")
    truth = {slot(c):r for c,r in cohort().items()}
    mal = {s for s,r in truth.items() if r["y"]}
    pools = [set(d["scores"]["V01"]) for d in packs]
    neg = set.union(*pools)
    assert (len(truth),len(mal),len(neg),len(mal-neg),len(truth.keys()-neg))==(1512,666,590,585,922)
    assert list(map(len,pools))==N and [len(p&mal) for p in pools]==[19,18,24,20]
    rng = np.random.default_rng(SEED)
    weight = {}
    for p in pools:
        groups = sorted({truth[s]["cluster"] for s in p})
        n = len(groups)
        draws = rng.multinomial(n,np.full(n,1/n),size=2200)
        for s in p&mal:
            weight[s] = draws[:,groups.index(truth[s]["cluster"])]
    denom = sum(weight.values())
    assert min(denom)>0
    queues = {}
    rows,summary,curves,groups,pairs = [],[],[],[],[]
    for a in lock["arms"]:
        arm,q = [],set()
        for f,d in enumerate(packs):
            x = d["scores"][a]
            assert x.keys()==pools[f] and order(x)==d["queues"][a]
            q.update(d["queues"][a][:K[f]])
            m = metrics(a,{s:int(s in mal) for s in x},x,K[f],d["scores"]["V01"])
            arm.append(dict(fold=f,capture=m["hits"]/m["fn"],precision=m["hits"]/K[f],**m))
        rows.extend(arm)
        assert len(q)==117
        queues[a] = q
        h = len(q&mal)
        summary.append(dict(arm=a,n=590,fn=81,k=117,hits=h,precision=h/117,capture=h/81,residual=81-h,
                 covered=585+h,coverage=(585+h)/666,routed=1039,burden=1039/1512,
                 ap=np.average([r["ap"] for r in arm],weights=N),auc=np.average([r["auc"] for r in arm],weights=N),
                 ties=sum(r["ties"] for r in arm),stable=sum(r["stable"] for r in arm)))
        for pct in (10,15,20,25,30):
            pick = set.union(*(set(d["queues"][a][:N[f]*pct//100]) for f,d in enumerate(packs)))
            curves.append(dict(arm=a,percent=pct,k=len(pick),hits=len(pick&mal),capture=len(pick&mal)/81))
        for g in sorted({r["group"] for r in truth.values()}):
            ids = {s for s in truth if truth[s]["group"]==g}
            m = len(ids&mal)
            res = len((ids&neg&mal)-q)
            groups.append(dict(arm=a,group=g,n=len(ids),malignant=m,negative=len(ids&neg),fn=len(ids&neg&mal),
                 reviewed=len(ids&q),routed=len(ids-neg)+len(ids&q),residual=res,residual_rate=res/m if m else None))
    comparisons = [(a,b) for a in queues for b in ("V01","V00") if a!=b]
    comparisons += [("V04","V06"),("V04","V07"),("V03","V03_wrong")]
    comparisons += [(a,a+k) for a in ("V05","V08a","V08b") for k in ("_noV","_wrong") if a in queues]
    for a,b in comparisons:
        left,right = queues[a],queues[b]
        plus,minus = (left-right)&mal,(right-left)&mal
        delta = sum((weight[s] for s in plus),np.zeros(2200))-sum((weight[s] for s in minus),np.zeros(2200))
        lo,hi = np.quantile(100*delta/denom,[.025,.975])
        pairs.append(dict(arm=a,ref=b,gain=len(plus),loss=len(minus),overlap=len(left&right),
                    delta_pp=100*(len(plus)-len(minus))/81,low=lo,high=hi,
                    **{f"fold{f}":len(p&plus)-len(p&minus) for f,p in enumerate(pools)}))
    out = dict(FUSION=summary,FOLDS=rows,K_CURVES=curves,SKIN_SUMMARY=groups,PAIRWISE=pairs)
    if write:
        seal(R/"captures.json",{a:sorted(q&mal) for a,q in queues.items()})
        for name,records in out.items():
            table(name,records)
    return out


if __name__=="__main__":
    check()
    evaluate(True)
