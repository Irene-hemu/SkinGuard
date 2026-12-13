"""Construct inner prediction inputs only from role-specific caches."""
import numpy as np
from phase7_baselines import fit_predict, slot, Head
from phase7_common import RUN, P0
from phase8_core import R, load, seal


def prepare():
    inner=load(P0/"inner.json")
    bank=load(P0/"bank.json")
    for f in range(4):
        y=load(RUN/f"fit{f}.json")
        bundle={}
        for j in range(4):
            key=f"{f}-{j}"
            data=inner[key]
            fit=data["risk_oof"]
            assert fit.keys() == y.keys()-data["outer_hold"].keys()
            head=Head("old",load(P0/f"selection/{key}.json")["params"]["old"])
            scores,cases,_=fit_predict(data,{c:y[c] for c in fit},bank,head)
            truth={slot(c):y[c] for c,r in data["outer_hold"].items() if not r["base"]}
            assert truth.keys()==cases.keys()
            bundle[j]=dict(scores=scores,cases=cases)
            seal(R/f"inner{f}-{j}.truth",truth)
        seal(R/f"inner{f}.json",bundle)
        print(f,flush=True)


if __name__=="__main__":
    prepare()
