"""Outcomes are opened here only after all four fold ranking seals verify."""
import csv
from collections import Counter
from itertools import chain
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from phase7_common import RUN,OUT,N,K,SEED,load,fp,order,table,seal
from phase7_baselines import slot
from phase7_roles import cohort
from phase7_pairs_support import comparisons
from phase7_seal import MAIN, EXTRA, historical


def open_sealed():
    proof = load(OUT/"P1_RANKING_SEAL.json")
    packs = [load(RUN/f"sealed{f}.json") for f in range(4)]
    assert proof["folds"]=={str(f):fp(p) for f,p in enumerate(packs)}
    assert proof["agent"]==fp(load(OUT/"P1_AGENT_SCHEMA.json"))
    return packs


def rate(a,b):
    return a/b if b else None


def classification(rows,truth,q):
    counts = Counter()
    for s,r in rows.items():
        obj = r["decision"]
        label = obj["classification"]
        recommend = obj["review_recommendation"]
        y = truth[s]["y"]
        if label=="indeterminate":
            counts["abstain_pos" if y else "abstain_neg"]+=1
        elif label=="suspected_malignant":
            counts["tp" if y else "fp"]+=1
            counts["suspect_below50"]+=int(obj["review_priority"]<50)
        else:
            counts["fn" if y else "tn"]+=1
        counts["review_out"]+=int(recommend=="review" and s not in q)
        counts["no_review_in"]+=int(recommend=="no_review" and s in q)
        counts["uncertain"]+=int(recommend=="uncertain")
    return {k:counts[k] for k in "tp fp tn fn abstain_pos abstain_neg suspect_below50 review_out no_review_in uncertain".split()}


def class_rates(row):
    return dict(row,sensitivity=rate(row["tp"],row["tp"]+row["fn"]),
                specificity=rate(row["tn"],row["tn"]+row["fp"]),
                abstention=(row["abstain_pos"]+row["abstain_neg"])/row["n"])


def costs():
    stats = list(csv.DictReader((OUT/"P1_AGENT_RUNS.csv").open()))
    selections = load(OUT/"P1_SELECTION_LOCK.json")
    rows = []
    for f in range(4):
        base = load(RUN/f"base{f}.json")
        n,m = N[f],sum(e["M"] is not None for e in base["cases"].values())
        agents = {r["arm"]:r for r in stats if int(r["fold"])==f}
        for a in [*base["scores"],"S10","S10_union",*agents]:
            i = selections[str(f)][{"S_visual":"visual","S_nonLLM":"independent"}[a]] if a in ("S_visual","S_nonLLM") else a
            d0,m0 = (0,0) if i=="S00" or i.startswith("S11") else (0,m) if i=="S04" else (n,0) if i in ("S01","S02","S03") else (n,m)
            r = agents.get(a,{})
            shared = "A4 plan + feedback" if a.startswith("S10") or a=="masked" else ""
            q = sum(len(r["queries"]) for r in base["panels"].values()) if i=="S09" else int(r.get("queries",0))
            rows.append(dict(fold=f,arm=a,D=n,M=m,logical=n+m,cache=n+m,physical=0,
                             cpu_estimate=.115*n+1.303*m,standalone_D=d0,standalone_M=m0,
                             queries=q,shared=shared,calls=r.get("calls",0),input=r.get("input_tokens",0),
                             output=r.get("generated",0),batch_seconds_share=r.get("seconds_share",0),remote=0))
        for a,rec in historical(f):
            actions = [action for step in rec["rounds"] for action in step["actions"]]
            dm = sum(t=="run_monet" for _,t,_ in actions)
            dd = len(actions)-dm
            assert len(actions)==rec["spent"]
            rows.append(dict(fold=f,arm=a,D=dd,M=dm,logical=dd+dm,cache=dd+dm,physical=0,
                             cpu_estimate=.115*dd+1.303*dm,standalone_D=dd,standalone_M=dm,
                             queries=0,shared="",calls=0,input=0,output=0,batch_seconds_share=0,remote=0))
    table("COSTS",rows)


def main():
    packs = open_sealed()
    truth = {slot(c):r for c,r in cohort().items()}
    assert len(truth)==1512 and sum(r["y"] for r in truth.values())==666
    pools = [set(p["scores"]["S00"]) for p in packs]
    assert len(set.union(*pools))==590
    assert [sum(truth[s]["y"] for s in pool) for pool in pools]==[19,18,24,20]
    malignant = {s for s,r in truth.items() if r["y"]}
    neg = set.union(*pools)
    arms = sorted(packs[0]["queues"])
    curves,metrics,summary,skin,classes,ties = [],[],[],[],[],[]
    queues = {}
    for a in arms:
        queues[a] = q = set(chain.from_iterable(p["queues"][a] for p in packs))
        assert len(q)==117
        arm_rows = []
        class_rows = []
        for f,p in enumerate(packs):
            s = p["scores"][a]
            y = [truth[c]["y"] for c in s]
            v = [float(x) for x in s.values()]
            h = len(q & pools[f] & malignant)
            arm_rows.append(dict(arm=a,fold=f,n=N[f],fn=sum(y),k=K[f],hits=h,
                                 capture=h/sum(y),precision=h/K[f],residual=sum(y)-h,
                                 ap=average_precision_score(y,v),auc=roc_auc_score(y,v)))
            if a in p["rows"]:
                class_rows.append(dict(n=N[f],**classification(p["rows"][a],truth,q)))
                classes.append(dict(arm=a,fold=f,**class_rates(class_rows[-1])))
                counts = Counter(v)
                boundary = sorted(v,reverse=True)[K[f]-1]
                ties.append(dict(arm=a,fold=f,unique=len(counts),tied=sum(i for i in counts.values() if i>1),
                                 boundary=boundary,boundary_n=counts[boundary],zeros=counts[0],hundreds=counts[100],
                                 alt_hits=len(set(order(s,SEED+1)[:K[f]]) & malignant),
                                 alt_overlap=len(set(order(s,SEED+1)[:K[f]]) & q)))
        metrics.extend(arm_rows)
        if class_rows:
            totals = {key:sum(r[key] for r in class_rows) for key in class_rows[0]}
            classes.append(dict(arm=a,fold="all",**class_rates(totals)))
        h = len(q&malignant)
        summary.append(dict(arm=a,n=590,fn=81,k=117,hits=h,capture=h/81,precision=h/117,residual=81-h,
                            covered=585+h,coverage=(585+h)/666,routed=1039,burden=1039/1512,
                            ap=sum(r["ap"]*r["n"] for r in arm_rows)/590,auc=sum(r["auc"]*r["n"] for r in arm_rows)/590))
        for group in sorted({r["group"] for r in truth.values()}):
            g = {c for c,r in truth.items() if r["group"]==group}
            residual = len((g & neg & malignant)-q)
            skin.append(dict(arm=a,group=group,n=len(g),malignant=len(g&malignant),negative=len(g&neg),
                             reviewed=len(g&q),residual=residual,residual_rate=rate(residual,len(g&malignant)),
                             review_rate=rate(len(g&q),len(g&neg)),routed=len(g-neg)+len(g&q),
                             routing_rate=(len(g-neg)+len(g&q))/len(g)))
        if a.startswith("B") or a=="old_Feedback":
            continue
        for pct in (10,15,20,25,30):
            picked = set(chain.from_iterable(order(p["scores"][a])[:N[f]*pct//100] for f,p in enumerate(packs)))
            if pct==20:
                assert picked==q
            curves.append(dict(arm=a,percent=pct,k=len(picked),hits=len(picked&malignant),capture=len(picked&malignant)/81))
    hits = {r["arm"]:r["hits"] for r in summary}
    assert [hits[k] for k in ("B00","B06","B19","old_Feedback","B24","B25","B26")]==[22,38,39,41,36,44,40]
    for name,rows in (("BASELINES",metrics),("SUMMARY",summary),("SKIN_SUMMARY",skin),("K_CURVES",curves),
                      ("RANDOM",[r for r in metrics if r["arm"].startswith("S11")]),("CLASSIFICATION",classes),("TIES",ties)):
        table(name,rows)
    comparisons(pools,truth,queues,packs)
    costs()
    print({a:h for a,h in hits.items() if not a.startswith("S11")})


if __name__=="__main__":
    main()
