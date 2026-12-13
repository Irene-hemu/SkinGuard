"""Prespecified queue transformations. No truth access."""
import numpy as np
from phase7_agent import validate
from phase8_core import fp,order,SEED,load,R,results
from phase8_tasks import ranks,windows

MOVES={"up":1,"hold":0,"down":-1}


def read_run(name):
    out=results(name)
    for j in load(R/(name+".jobs")):
        validate(out[j["id"]],j["schema"])
    return out


def window(scores,k):
    w=len(scores)//10
    assert w<=k and k+w<=len(scores)
    return order(scores)[k-w:k+w]


def adjust(scores,k,moves,selective):
    base=order(scores)
    ref=ranks(scores)
    ids=window(scores,k) if selective else base
    assert moves.keys()==set(ids)
    corrected={s:ref[s]+.05*MOVES[moves[s]] for s in ids}
    if not selective:
        return corrected
    # Protect prefix and tail, preserve ties inside window.
    return {s:(3+ref[s] if i<k-len(ids)//2 else corrected[s] if s in corrected else ref[s]-3)
            for i,s in enumerate(base)}


def hybrid(data,k,moves):
    scores=data["scores"]
    r=ranks(scores["S04"])
    fd=ranks(scores["S02"])
    rule={s:"up" if fd[s]-r[s]>.2 else "down" if r[s]-fd[s]>.2 else "hold" for s in r}
    win=window(scores["S04"],k)
    random={s:list(MOVES)[int(fp([SEED,"random",s]),16)%3] for s in win}
    out={}
    for name,d in [("B",moves),("B-rule",rule),("C",moves),("C-rule",rule),("C-random",random)]:
        selective=name[0]=="C"
        out[name]=adjust(scores["S04"],k,{s:d[s] for s in win} if selective else d,selective)
    return out


def graph(cases,mode,answers):
    votes={s:[] for s in cases}
    decisions={}
    for key,w in windows(cases,mode):
        a=answers[key]
        if mode=="T2":
            rank=[int(a["first"]!=x) for x in "AB"]
        else:
            rank=[a[chr(65+i)] for i in range(8)]
        decisions[key]=dict(zip(w,rank))
        for s,i in zip(w,rank):
            votes[s].append((sum(j>i for j in rank)+.5*(rank.count(i)-1))/(len(w)-1))
    agree=[]
    for key,d in decisions.items():
        if key.endswith("-1"):
            other=decisions[key[:-1]+"0"]
            agree.extend(int(np.sign(d[s]-d[t])==np.sign(other[s]-other[t])) for s in d for t in d if s<t)
    return {s:float(np.mean(x)) for s,x in votes.items()},float(np.mean(agree)) if agree else None


def diagnostics(scores,k):
    from scipy.stats import spearmanr,kendalltau
    a=order(scores)
    b=order(scores,SEED+1)
    cut=scores[a[k-1]]
    ties=sum(scores[s]==cut for s in a[:k]) if scores[a[k]]==cut else 0
    alt={s:i for i,s in enumerate(b)}
    x,y=range(len(a)),[alt[s] for s in a]
    return dict(levels=len(set(scores.values())),largest=max(list(scores.values()).count(v) for v in set(scores.values())),
                ties=ties,stable=len(set(a[:k])&set(b[:k])),rho=float(spearmanr(x,y).statistic),
                tau=float(kendalltau(x,y).statistic))
