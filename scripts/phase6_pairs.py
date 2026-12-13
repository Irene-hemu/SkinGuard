"""Paired comparisons at fixed queues and feedback divergence accounting."""
from collections import defaultdict
from itertools import zip_longest

import numpy as np

from phase6_evaluate import save
from phase6_history import ROOT, PRIVATE, LOCK_NAME
from phase6_prepare import inputs
from phase6_traces import sealed
from skinguard.data import load_json
from skinguard.phase6_heads import D, M


def bootstrap(cohort, pools):
    rng = np.random.default_rng(20261213)
    weights = {}
    for f in sorted(pools):
        clusters = sorted({cohort[c]["cluster"] for c in pools[f]})
        n = len(clusters)
        counts = rng.multinomial(n, np.full(n,1/n), size=2200)
        for c in pools[f]:
            if cohort[c]["y"]:
                weights[c] = counts[:,clusters.index(cohort[c]["cluster"])]
    denom = sum(weights.values())
    assert len(weights)==81
    return weights, denom


def pairs(queues, cohort, pools):
    w, denom = bootstrap(cohort,pools)
    valid = denom>0
    rows = []
    def compare(key, ref):
        a, b = queues[key], queues[ref]
        found, previous = a & w.keys(), b & w.keys()
        gain, loss = found-previous, previous-found
        delta = sum((w[c] for c in gain),np.zeros(2200))-sum((w[c] for c in loss),np.zeros(2200))
        ci = np.quantile(100*delta[valid]/denom[valid],[.025,.975])
        rows.append(dict(track=key[0],policy=key[1],head=key[2],seed=key[3],ref_track=ref[0],
                         ref_policy=ref[1],ref_head=ref[2],ref_seed=ref[3],FN=81,K=117,
                         captured=len(found),reference=len(previous),new=len(gain),lost=len(loss),
                         common=len(found&previous),overlap=len(a&b),delta_pp=100*(len(gain)-len(loss))/81,
                         low=ci[0],high=ci[1],valid=int(valid.sum()),
                         **{f"fold{f}":len(gain&pool)-len(loss&pool) for f,pool in pools.items()}))
    for key in queues:
        track,p,h,s = key
        if h!="old":
            compare(key,(track,p,"old",s))
        if h=="H*" and track=="B":
            compare(key,("B",0,"H*",None))
            if p not in (0,6):
                compare(("B",6,"H*",None),key)
    save("PAIRWISE",rows)


def actions(result):
    return [[(c,t) for c,t,_ in r["actions"]] for r in result["rounds"]]


def main():
    cohort = inputs(ROOT,load_json(PRIVATE/"protocol"/LOCK_NAME))
    pools, queues, selected, old, fixed = {}, defaultdict(set), {}, {}, {}
    for rec,r,cases,_,choice in sealed():
        f,t,p,h,s = (rec[k] for k in ("fold","track","policy","name","seed"))
        if t=="curve":
            continue
        pools[f] = set(cases)
        queues[t,p,h,s].update(r["queue"])
        if h==choice:
            queues[t,p,"H*",s].update(r["queue"])
        if t=="B" and h==choice:
            selected[f,p,s] = r
        if t=="B" and h=="old":
            old[f,p,s] = r
        if t=="A" and h==choice:
            fixed[f,p,s] = r
    queues = {k:v for k,v in queues.items() if len(v)==117}
    pairs(queues,cohort,pools)
    history = load_json(PRIVATE/"history.json")
    branches, prompts = [], []
    for key, r in selected.items():
        f,p,s = key
        base = old[key]
        ref = fixed.get(key)
        a,b = actions(r),actions(base)
        divergence = next((i for i,(x,y) in enumerate(zip_longest(a,b),1) if x!=y),None)
        def positives(run):
            return {c for c in run["queue"] if cohort[c]["y"]}
        found, previous = positives(r), positives(base)
        x,y = set(sum(a,[])),set(sum(b,[]))
        overlap = len(x&y)
        differences = [j for j,(u,v) in enumerate(zip_longest(r["rounds"],base["rounds"]),1)
                       if u is None or v is None or u.get("slots")!=v.get("slots")]
        branches.append(dict(fold=f,policy=p,seed=s,first_round=divergence,
                             first_window=differences[0] if differences else None,
                             shared_actions=overlap,only_selected=len(x-y),only_old=len(y-x),
                             old_D=sum(t==D for c,t in y),selected_D=sum(t==D for c,t in x),
                             old_M=sum(t==M for c,t in y),selected_M=sum(t==M for c,t in x),
                             old=len(previous),fixed=len(positives(ref)) if ref else None,
                             selected=len(found),new=len(found-previous),lost=len(previous-found),
                             lost_changed_tools=sum({t for i,t in x if i==c}!={t for i,t in y if i==c}
                                                    for c in previous-found),
                             history_equal=([list(pair) for pair in sum(b,[])] ==
                                            [a[:2] for a in history[f][{6:"R1_boundary",19:"empty"}[p]]["trace"]])
                                            if p in (6,19) else None))
        if p==20:
            for name, runs in (("old",old),("H*",selected)):
                left,right = runs[key],runs[f,21,s]
                prompts.append(dict(fold=f,head=name,rounds=len(left["rounds"]),
                                    same_queue=left["queue"]==right["queue"],queries=right["queries"],
                                    flags=sum(len(step["marked"]) for step in left["rounds"]),
                                    **{field:all(a and b and a[field]==b[field] for a,b in
                                        zip_longest(left["rounds"],right["rounds"]))
                                       for field in ("slots","marked","actions","updates")}))
    save("DIVERGENCE",branches)
    save("PROMPTS",prompts)


if __name__ == "__main__":
    main()
