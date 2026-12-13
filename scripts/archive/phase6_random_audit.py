"""Repeated policies on the same cohort: resample components, never seeds as patients."""
from collections import defaultdict
import numpy as np
from skinguard.data import load_json

from phase6_evaluate import save
from phase6_history import PRIVATE, ROOT, LOCK_NAME
from phase6_prepare import inputs
from phase6_select import states
from phase6_traces import sealed


def main():
    cohort = inputs(ROOT,load_json(PRIVATE/"protocol"/LOCK_NAME))
    pools, totals = {}, defaultdict(lambda:defaultdict(lambda:np.zeros(3)))
    seed_totals = defaultdict(lambda:defaultdict(lambda:np.zeros(3)))
    for entry,r,cases,_,choice in sealed():
        f,p,seed = entry["fold"],entry["policy"],entry["seed"]
        if entry["track"]!="B" or seed is None or entry["name"]!=choice:
            continue
        pools[f] = set(cases)
        for c,state in states(r).items():
            item = cohort[c]
            obs = np.array([1,r["scores"][c],item["y"]])
            totals[p,state][f,item["cluster"]] += obs
            seed_totals[p,state][seed] += obs
    rng = np.random.default_rng(20261213)
    draws = {}
    for f,pool in pools.items():
        ids = sorted({cohort[c]["cluster"] for c in pool})
        draws[f] = ids,rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=2200)
    rows = []
    for key, data in totals.items():
        a = np.zeros((2200,3))
        for f,(ids,w) in draws.items():
            a += w@np.array([data[f,g] for g in ids])
        n,p,y = sum(data.values())
        valid = a[:,0]>0
        lo,hi = np.quantile((a[valid,1]-a[valid,2])/a[valid,0],[.025,.975])
        gaps = [(u-v)/m for m,u,v in seed_totals[key].values()]
        rows.append(dict(policy=key[0],state=key[1],seeds=len(gaps),mean_n=n/20,mean_events=y/20,
                         gap=(p-y)/n,lo=lo,hi=hi,positive=sum(x>0 for x in gaps),negative=sum(x<0 for x in gaps)))
    save("RANDOM_CALIBRATION",rows)


if __name__ == "__main__":
    main()
