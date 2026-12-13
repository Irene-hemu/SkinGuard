"""Outcomes accessible only in this separate evaluator after queue seals."""
import numpy as np
from phase7_roles import cohort
from phase7_baselines import slot
from phase7_common import filehash
from phase8_core import R,O,fp,load,order,K,N,SEED
from phase8_select import metrics,table


def evaluate(write=True):
    proof=load(O/"P8_RANKING_SEAL.json")
    packs=[load(R/f"rank{f}.json") for f in range(4)]
    assert proof["hashes"]==list(map(fp,packs))
    assert proof["protocol"]==filehash(O/"P8_PROTOCOL_LOCK.json") and proof["selection"]==filehash(O/"P8_SELECTION_LOCK.json")
    truth={slot(c):r for c,r in cohort().items()}
    y={c:r["y"] for c,r in truth.items()}
    pools=[set(d["scores"]["S04"]) for d in packs]
    neg=set.union(*pools)
    mal={c for c in y if y[c]}
    assert len(y)==1512 and len(mal)==666 and len(neg)==590 and [len(p&mal) for p in pools]==[19,18,24,20]
    rows,summary,curves,groups,pairs,coverage=[],[],[],[],[],[]
    rng=np.random.default_rng(SEED)
    weight={}
    for f,p in enumerate(pools):
        clusters=sorted({truth[s]["cluster"] for s in p})
        n=len(clusters)
        draws=rng.multinomial(n,np.full(n,1/n),size=2200)
        for s in p&mal:
            weight[s]=draws[:,clusters.index(truth[s]["cluster"])]
        d=packs[f]
        win=set(d["window"])
        for a in ("B","C","named","anon"):
            ids=win if a=="C" or (a in ("named","anon") and d["selected"]=="C") else p
            mv=d["runs"]["anon" if a=="anon" else "named"]
            q=set(d["queues"][a])
            base=set(d["queues"]["S04"])
            coverage.append(dict(fold=f,arm=a,used=len(ids),available=len(mv),fn=len(ids&mal),
                            opportunity=len((ids&mal)-base),entered=len(q-base),benign_entered=len((q-base)-mal),
                            benign_left=len((base-q)-mal),**{m:sum(mv[s]["move"]==m for s in ids) for m in ("up","down","hold")}))
    denom=sum(weight.values())
    assert min(denom)>0
    queues={}
    for a in packs[0]["scores"]:
        q=set()
        arm=[]
        for f,d in enumerate(packs):
            x=d["scores"][a]
            assert d["queues"][a]==order(x)[:K[f]]
            q.update(d["queues"][a])
            arm.append(dict(fold=f,**metrics(a,{s:y[s] for s in x},x,K[f],d["scores"]["S04"])))
        rows.extend(arm)
        assert len(q)==117
        queues[a]=q
        h=len(q&mal)
        summary.append(dict(arm=a,n=590,fn=81,k=117,hits=h,precision=h/117,capture=h/81,residual=81-h,
                 covered=585+h,coverage=(585+h)/666,routed=1039,burden=1039/1512,
                 ap=np.average([r["ap"] for r in arm],weights=N),auc=np.average([r["auc"] for r in arm],weights=N),
                 ties=sum(r["ties"] for r in arm),stable=sum(r["stable"] for r in arm)))
        for pct in (10,15,20,25,30):
            pick=set.union(*(set(order(d["scores"][a])[:N[f]*pct//100]) for f,d in enumerate(packs)))
            curves.append(dict(arm=a,percent=pct,k=len(pick),hits=len(pick&mal),capture=len(pick&mal)/81))
        for g in sorted({r["group"] for r in truth.values()}):
            ids={s for s in y if truth[s]["group"]==g}
            m=len(ids&mal)
            res=len((ids&neg&mal)-q)
            groups.append(dict(arm=a,group=g,n=len(ids),malignant=m,negative=len(ids&neg),fn=len(ids&neg&mal),
                 reviewed=len(ids&q),routed=len(ids-neg)+len(ids&q),residual=res,residual_rate=res/m if m else None))
    comparisons=[(a,"S04") for a in queues if a!="S04"]+[
        ("T0","A1"),("T1","T0"),("I2","T1"),("B","B-rule"),("C","C-rule"),("C","C-random"),
        ("named","anon"),("named","S_nonLLM"),("named","S_visual"),("named","S10"),("A4","masked")]
    for a,b in comparisons:
        left,right=queues[a],queues[b]
        plus,minus=(left-right)&mal,(right-left)&mal
        delta=sum((weight[s] for s in plus),np.zeros(2200))-sum((weight[s] for s in minus),np.zeros(2200))
        lo,hi=np.quantile(100*delta/denom,[.025,.975])
        pairs.append(dict(arm=a,ref=b,gain=len(plus),loss=len(minus),overlap=len(left&right),
                    delta_pp=100*(len(plus)-len(minus))/81,low=lo,high=hi,
                    **{f"fold{f}":len(p&plus)-len(p&minus) for f,p in enumerate(pools)}))
    output=dict(SUMMARY=summary,PAIRWISE=pairs,K_CURVES=curves,SKIN_SUMMARY=groups,RANK_DIAGNOSTICS=rows,
                CANDIDATES=coverage)
    if write:
        for name,records in output.items():
            table(name,records)
    return output


if __name__=="__main__":
    evaluate()
