"""Legal inner selection only."""
import csv
from collections import Counter
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from phase8_core import R,O,load,seal,fp,order,SEED
from phase8_rank import graph,hybrid,diagnostics,MOVES,window
from phase8_tasks import label
from phase8_retry import collect


def table(name,rows):
    with (O/f"P8_{name}.csv").open("w") as stream:
        w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def metrics(a,y,x,k,ref):
    assert x.keys()==y.keys()==ref.keys()
    q=set(order(x)[:k])
    old=set(order(ref)[:k])
    h=sum(y[c] for c in q)
    t=[y[c] for c in x]
    return dict(arm=a,n=len(y),fn=sum(t),k=k,hits=h,gain=sum(y[c] for c in q-old),
                loss=sum(y[c] for c in old-q),changed=len(q-old),
                ap=float(average_precision_score(t,list(x.values()))),auc=float(roc_auc_score(t,list(x.values()))),
                **diagnostics(x,k))


def evaluate(f):
    modes=["B","T2","T3","reshuffle","V0","V1","V2","V3","V4","V5"]
    answers={mode:collect(label(f,mode)) for mode in modes}
    assert all(answers.values())
    rows=[]
    for j,d in load(R/f"inner{f}.json").items():
        y=load(R/f"inner{f}-{j}.truth")
        k=len(y)//5
        ref=d["scores"]["S04"]
        scores={a:d["scores"][a] for a in ("S04","S06","S09","S02")}
        details={}
        for mode,all_rows in answers.items():
            ans={key.split("_")[1]:v for key,v in all_rows.items() if key.startswith(j+"_")}
            if mode=="B":
                mv={s:v["move"] for s,v in ans.items()}
                scores.update(hybrid(d,k,mv))
                for a,ids in [("B",ref),("C",window(ref,k))]:
                    details[a]={m:sum(mv[s]==m for s in ids) for m in MOVES}
            elif mode in ("T2","T3","reshuffle"):
                scores[mode],agree=graph(d["cases"],mode,ans)
                details[mode]=dict(reverse=agree)
            else:
                scores[mode]={s:v["priority"] for s,v in ans.items()}
        for a,x in scores.items():
            rows.append(dict(fold=f,inner=j,**metrics(a,y,x,k,ref),**details.get(a,{})))
    return rows


def aggregate(rows):
    out=[]
    for f in range(4):
        group=[r for r in rows if r["fold"]==f]
        for a in sorted({r["arm"] for r in group}):
            sub=[r for r in group if r["arm"]==a]
            sums={k:sum(r.get(k,0) for r in sub) for k in "n fn k hits gain loss changed ties stable up down hold".split()}
            delta=(sums["gain"]-sums["loss"])/sums["fn"]
            valid=delta>=-.025 and sums["changed"]>0 and sums["ties"]<=.2*sums["k"] and min(sums["up"],sums["down"])>0
            out.append(dict(fold=f,arm=a,**sums,delta=delta,
                            ap=float(np.average([r["ap"] for r in sub],weights=[r["n"] for r in sub])),
                            eligible=valid))
    return out


def select():
    probe=collect("7-Bprobe")
    a=[[MOVES[probe[f"{i}-{j}-{k}"]["move"]] for j in range(2) for k in range(2)] for i in range(24)]
    correct=sum(x<y and z>w for x,y,z,w in a)
    reverse=sum(x==w and y==z for x,y,z,w in a)
    rows=[r for f in range(4) for r in evaluate(f)]
    summary=aggregate(rows)
    table("INNER",rows)
    table("ARCHITECTURES",summary)
    selected=[]
    for f in range(4):
        opts=[r for r in summary if r["fold"]==f and r["eligible"]]
        winner=max(opts,key=lambda r:(r["hits"],r["ap"],r["stable"],r["arm"]=="C"),default=None)
        selected.append(winner["arm"] if winner else None)
    lock=dict(B_probe=[correct,reverse],inner=fp(rows),selected=selected,
              proceed=bool(all(selected) and correct>=20 and reverse>=21))
    seal(O/"P8_SELECTION_LOCK.json",lock)
    print(lock)


if __name__=="__main__":
    select()
