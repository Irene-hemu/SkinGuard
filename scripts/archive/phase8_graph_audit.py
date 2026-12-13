"""Descriptive controls for fixed inner graphs. No selection."""
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

from phase8_core import R, fp, load, SEED, order
from phase8_rank import graph
from phase8_retry import collect
from phase8_select import metrics, table
from phase8_tasks import label, windows


def audit():
    rows=[]
    for f in range(4):
        modes=["T2","T3","reshuffle"]
        runs={m:collect(label(f,m)) for m in modes}
        for j,d in load(R/f"inner{f}.json").items():
            cases=d["cases"]
            truth=load(R/f"inner{f}-{j}.truth")
            k=len(cases)//5
            for mode in modes:
                replies=defaultdict(dict)
                for key,ids in windows(cases,mode):
                    replies["LLM"][key]=runs[mode][j+"_"+key]
                    for rule,values in [
                        ("FD",d["scores"]["S02"]),
                        ("position",{s:-i for i,s in enumerate(ids)}),
                        ("random",{s:fp([SEED,"graph",s]) for s in ids})]:
                        pos=sorted(ids,key=lambda s:values[s],reverse=True)
                        ranks={chr(i+65):pos.index(s)+1 for i,s in enumerate(ids)}
                        replies[rule][key]={"first":"A" if ranks["A"]==1 else "B"} if mode=="T2" else ranks
                for rule,ans in replies.items():
                    scores,agree=graph(cases,mode,ans)
                    extra={}
                    if mode=="T3" and rule=="LLM":
                        other,_=graph(cases,"reshuffle",{key:runs["reshuffle"][j+"_"+key]
                                                        for key,_ in windows(cases,"reshuffle")})
                        extra=dict(regroup_overlap=len(set(order(scores)[:k])&set(order(other)[:k])),
                                   regroup_rho=spearmanr([scores[s] for s in cases],[other[s] for s in cases]).statistic)
                    rows.append(dict(fold=f,inner=j,mode=mode,reverse=agree,**extra,
                                     **metrics(rule,truth,scores,k,d["scores"]["S04"])))
    return rows


if __name__=="__main__":
    rows=audit()
    table("GRAPH_CONTROLS",rows)
    for m in ["T2","T3"]:
        subset=[r for r in rows if r["mode"]==m and r["arm"]=="LLM"]
        print(m,np.mean([r["reverse"] for r in subset]),sum(r.get("regroup_overlap",0) for r in subset))
