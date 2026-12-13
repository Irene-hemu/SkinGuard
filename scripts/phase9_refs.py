"""Stacker references. No validation labels enter any upstream fit."""
import numpy as np
from scipy.special import expit
from phase7_baselines import evidence, features, linear
from phase9_core import *


def predict(train, valid, labels, bank):
    assert train.keys()==labels.keys() and not train.keys() & valid.keys()
    ref = np.array([bank[c] for c in train if bank[c] is not None])
    def x(c,r,name):
        if name=="S06":
            return features(evidence(r,bank[c],ref))
        return [r["logit"],*(bank[c] or [])]
    models = {}
    for name in ("S04","S06"):
        for missing in ([False,True] if name=="S04" else [False]):
            ids = [c for c in train if name=="S06" or (bank[c] is None)==missing]
            if missing:
                ids = list(train)
            models[name+str(missing)] = linear([[train[c]["logit"]] if missing else x(c,train[c],name)
                                                for c in ids],[labels[c] for c in ids],1 if name=="S04" else .1)
    def score(c,r,name):
        model = models[name+str(name=="S04" and bank[c] is None)]
        return float(expit(np.dot(x(c,r,name),model["beta"])+model["bias"]))
    return {slot(c):{a:score(c,r,a) for a in ("S04","S06")} for c,r in valid.items()},models


def build(f,y,bank,inner):
    fitted = {}
    outer_train = {}
    groups = load(R/"components.json")
    def clusters(ids):
        return {groups[slot(c)] for c in ids}
    for j in range(4):
        key = f"{f}-{j}"
        data = inner[key]
        train = data["risk_oof"]
        hold = data["outer_hold"]
        assert train.keys()==y.keys()-hold.keys() and not clusters(train)&clusters(hold)
        oof = {}
        heads = {}
        for i in range(4):
            deep = load(R/f"deep-{key}-{i}.json")
            ids = {c for c,v in data["inner_fold_by_id"].items() if v==i}
            assert deep["split"].keys()==train.keys()-ids and not clusters(ids)&clusters(deep["split"])
            assert deep["train"].keys()<=deep["split"].keys()
            valid = {c:train[c] for c in ids if not train[c]["base"]}
            scores,heads[i] = predict(deep["train"],valid,{c:y[c] for c in deep["train"]},bank)
            oof.update(scores)
        assert set(oof)=={slot(c) for c,r in train.items() if not r["base"]}
        valid = {c:r for c,r in hold.items() if not r["base"]}
        neg = {c:r for c,r in train.items() if not r["base"]}
        val,heads["final"] = predict(neg,valid,{c:y[c] for c in neg},bank)
        assert not val.keys() & outer_train.keys()
        outer_train.update(val)
        fitted[key] = dict(train=oof,valid=val,params={str(k):v for k,v in heads.items()})
    base = load(RUN/f"base{f}.json")["scores"]
    fitted[str(f)] = dict(train=outer_train,valid={s:{a:base[a][s] for a in ("S04","S06")} for s in base["S04"]})
    return fitted


if __name__=="__main__":
    check()
    inner = load(P0/"inner.json")
    bank = load(P0/"bank.json")|load(R/"extra.json")
    for f in range(4):
        seal(R/f"refs{f}.json",build(f,load(RUN/f"fit{f}.json"),bank,inner))
