"""Conditional paired resampling of fixed P1 queues, matching P0 clusters."""
import numpy as np
from phase7_common import SEED,RUN,seal,table


def comparisons(pools,truth,queues,packs):
    rng = np.random.default_rng(SEED)
    weights = {}
    for pool in pools:
        groups = sorted({truth[c]["cluster"] for c in pool})
        n = len(groups)
        counts = rng.multinomial(n,np.full(n,1/n),size=2200)
        for c in pool:
            if truth[c]["y"]:
                weights[c] = counts[:,groups.index(truth[c]["cluster"])]
    denom = sum(weights.values())
    assert len(weights)==81 and min(denom)>0
    pairs = [("A4",a) for a in queues if a!="A4"]
    pairs += [("A2","A1"),("A2","A3"),("A1","A0"),("A1","hidden"),("A1","shift"),
              ("A2","threshold"),("S05","S04"),("S09","S08"),("S10","S09")]
    targets = {"S_nonLLM":5,"A5":5,"S10":3}
    rows,details = [],{}
    for arm,ref in pairs:
        a,b = queues[arm],queues[ref]
        gain,loss = (a-b)&weights.keys(),(b-a)&weights.keys()
        details[arm+"-"+ref] = dict(gain=sorted(gain),loss=sorted(loss))
        delta = sum((weights[c] for c in gain),np.zeros(2200))-sum((weights[c] for c in loss),np.zeros(2200))
        lo,hi = np.quantile(100*delta/denom,[.025,.975])
        net = len(gain)-len(loss)
        target = targets.get(ref) if arm=="A4" else None
        changed = sum(p["scores"][arm][s]!=p["scores"][ref][s] for p in packs for s in p["scores"][arm])
        rows.append(dict(arm=arm,ref=ref,hits=len(a&weights.keys()),ref_hits=len(b&weights.keys()),
                         gain=len(gain),lost=len(loss),net=net,delta_pp=100*net/81,low=lo,high=hi,
                         overlap=len(a&b),score_changes=changed,target=target,met=net>=target if target else None,
                         **{f"fold{f}":len(gain&pool)-len(loss&pool) for f,pool in enumerate(pools)}))
    seal(RUN/"pairs.json",details)
    table("PAIRWISE",rows)
    table("MATCHED_COMPARISONS",[r for r in rows if r["target"] or r["ref"] in
                                 ("A0","A1","A2","A3","threshold","masked","S_visual","B25","old_Feedback")] )
