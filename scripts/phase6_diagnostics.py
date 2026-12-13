"""Explain changed rankings and check an independent repeat of each frozen run."""
from collections import Counter
from itertools import zip_longest

from phase6_evaluate import save, risk
from phase6_history import PRIVATE, ROOT, LOCK_NAME
from phase6_prepare import inputs
from phase6_select import states
from phase6_traces import sealed
from skinguard.data import load_json
from skinguard.phase4_value import order
from skinguard.phase6_heads import Head


def replay_check():
    n = 0
    for a,b in zip_longest(sealed(),sealed(PRIVATE/"check1")):
        x,r,*rest = a
        y,s,*other = b
        x.pop("sha")
        y.pop("sha")
        r.pop("seconds")
        s.pop("seconds")
        assert x == y and r == s and rest == other
        n += 1
    return n


def main():
    n = replay_check()
    cohort = inputs(ROOT,load_json(PRIVATE/"protocol"/LOCK_NAME))
    ref, rows, empty = {}, [], []
    for entry,r,cases,models,choice in sealed():
        f,p,s = entry["fold"],entry["policy"],entry["seed"]
        if entry["track"]!="B":
            continue
        if entry["name"]=="old":
            ref[f,p,s] = r
        if entry["name"]!=choice:
            continue
        old = ref[f,p,s]
        if p==0:
            head = Head(choice,models[choice])
            base = {c:head.score(row,{}) for c,row in cases.items()}
            assert order(base)==order(r["scores"])
            empty.append(dict(fold=f,choice=choice,queue_changes=0,n=len(cases),
                              **risk([cohort[c]["y"] for c in base],list(base.values()))))
        origin, final = states(old), states(r)
        for sign, ids in (("lost",set(old["queue"])-set(r["queue"])),
                          ("new",set(r["queue"])-set(old["queue"]))):
            count = Counter((origin[c],final[c],cohort[c]["y"]) for c in ids)
            for (before,after,y),qty in sorted(count.items()):
                rows.append(dict(fold=f,policy=p,seed=s,event=sign,before=before,after=after,y=y,n=qty))
    save("SWITCHES",rows)
    save("MONOTONE_R0",empty)
    print("reproduced",n)


if __name__ == "__main__":
    main()
