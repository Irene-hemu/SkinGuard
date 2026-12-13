"""Nested full-observation comparisons. No evaluation labels in this process."""
import re
from functools import lru_cache
import numpy as np
from scipy.special import expit
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score
from skinguard.phase6_heads import D, M, Head, linear
from phase7_common import (P0, OUT, REG, NAMES, RUN, K, N, SEED, SEEDS, load, fp,
                           order, table, seal, filehash)
from phase7_rag import TERMS, STATIC, db, fixed, panel, verify_doc, GENERIC

IDS = [f"S{i:02}" for i in range(10)]


def slot(c):
    return fp(["phase7",c])[:16]


def evidence(r, m, ref):
    assert len(r["second"]) == 2
    f,d = [r["p"],r["logit"]], r["second"]
    assert all(0<=x[0]<=1 and np.isfinite(x).all() for x in (f,d))
    pct = None
    if m is not None:
        assert len(m)==12 and np.isfinite(m).all() and np.max(np.abs(m))<=1
        pct = (ref<=m).mean(axis=0).tolist()
    return dict(F=f,D=d,M=m,pct=pct,modality="clinical_photo",semantic_status="assumed_for_development")


def mentions(text):
    words = set(re.findall("[a-z]+", text.lower()))
    return np.array([bool(words.intersection(term.split())) for term in TERMS],float)


@lru_cache(None)
def static():
    return [dict(title=t,text=" ".join(r[0] for r in db().execute(
        "select content from passages where title=? and heading='History and Physical'",(t,)))) for t in STATIC]


def features(e, docs=None):
    # Missing channels use fold median rank with a separate missing indicator.
    pct = np.array(e["pct"] if e["pct"] is not None else [.5]*12)
    x = [*e["F"],*e["D"],*pct,int(e["M"] is None)]
    if docs is None:
        return x
    hits = np.zeros((2,12))
    for doc in docs:
        oncology = bool(re.search("melanoma|carcinoma|skin cancer",doc["title"],re.I))
        hits[int(oncology)] += mentions(doc["text"])
    support = hits * (pct-.5) / max(len(docs),1)
    return x + [int(not docs), *support.ravel(), float(np.minimum(*hits).sum())]


def replay(e, docs, params):
    return float(expit(np.dot(features(e,docs),params["beta"])+params["bias"]))


def fit_predict(data, y, bank, head):
    train, valid = [{c:r for c,r in data[k].items() if not r["base"]} for k in ("risk_oof","outer_hold")]
    assert y.keys()==data["risk_oof"].keys() and not y.keys() & valid.keys()
    ref = np.array([bank[c] for c in train if bank[c] is not None])
    cases = {c:evidence(r,bank[c],ref) for c,r in (train|valid).items()}
    panels = {c:panel(fixed(e)) for c,e in cases.items()}
    pred = {i:{} for i in IDS}
    for c,r in valid.items():
        p, d = r["p"],r["second"]
        scores = [p,d[0],(p+d[0])/2,head.score(r,{D:d}),head.score(r,{M:bank[c]}),
                  head.score(r,{M:bank[c],D:d})]
        for i,s in enumerate(scores):
            pred[IDS[i]][slot(c)] = s
    target = [y[c] for c in train]
    for i in (6,7,8,9):
        def design(rows):
            return np.array([features(cases[c],static() if i==8 else panels[c] if i==9 else None) for c in rows])
        x,z = design(train),design(valid)
        if i==7:
            clf = GradientBoostingClassifier(n_estimators=40,max_depth=2,learning_rate=.05,min_samples_leaf=15,random_state=SEED)
            values = clf.fit(x,target).predict_proba(z)[:,1]
        else:
            params = linear(x,target,.1)
            values = expit(z @ params["beta"]+params["bias"])
        pred[IDS[i]] = {slot(c):float(s) for c,s in zip(valid,values,strict=True)}
    return pred,{slot(c):cases[c] for c in valid},params


def choose(f, inner, y, bank, choice):
    metrics = {i:[] for i in IDS}
    for j in range(4):
        key = f"{f}-{j}"
        data = inner[key]
        head = Head(choice,load(P0/f"selection/{key}.json")["params"][choice])
        pred,_,_ = fit_predict(data,{c:y[c] for c in data["risk_oof"]},bank,head)
        truth = {slot(c):y[c] for c,r in data["outer_hold"].items() if not r["base"]}
        for i,s in pred.items():
            assert truth.keys()==s.keys()
            hits = sum(truth[c] for c in order(s)[:len(s)//5])
            ap = average_precision_score([truth[c] for c in s],list(s.values()))
            metrics[i].append(dict(n=len(s),hits=hits,ap=float(ap)))
    def rank(i):
        rows = metrics[i]
        return (-sum(r["hits"] for r in rows),-np.average([r["ap"] for r in rows],weights=[r["n"] for r in rows]),
                [0,1,1,1,2,3,3,3,3,4][int(i[1:])],int(i[1:]),i)
    return dict(metrics=metrics,visual=min(IDS[:8],key=rank),independent=min(IDS,key=rank))


def main():
    lock = load(OUT/"P1_PROTOCOL_LOCK.json")
    assert all(filehash(p)==v for p,v in lock["files"].items())
    registry = load(REG)
    assert registry["modality"]=="clinical_photo" and [r["id"] for r in registry["concepts"]]==NAMES
    assert all(d["text"] for d in static())
    bank,inner = load(P0/"bank.json"),load(P0/"inner.json")
    eligible = load(P0/"eligible.json")
    folds = load(".runtime/phase4/nested_predictions.json")["folds"]
    choices = load("phase6/P0/selection_lock.json")["folds"]
    selection = {}
    for f in folds:
        y = load(RUN/f"fit{f}.json")
        selection[f] = choose(f,inner,y,bank,choices[f]["choice"])
        print(f,selection[f]["visual"],selection[f]["independent"],flush=True)
    seal(OUT/"P1_SELECTION_LOCK.json",selection)
    audit = []
    for f,data in folds.items():
        root = P0/"run1"/f
        choice = choices[f]["choice"]
        head = Head(choice,load(root/"heads.json")[choice])
        y = load(RUN/f"fit{f}.json")
        pred,cases,params = fit_predict(data,y,bank,head)
        assert len(cases)==N[int(f)] and cases.keys()=={slot(c) for c in load(root/"public.json")}
        for c in load(root/"public.json"):
            assert eligible[c]==(bank[c] is not None)
        for j in (3,4,5):
            historic = load(root/f"full-{j+21}-{choice}-100-None.json")["scores"]
            assert all(abs(pred[IDS[j]][slot(c)]-s)<1e-10 for c,s in historic.items())
        for seed in SEEDS:
            pred[f"S11_{seed}"] = {s:int(fp([seed,s]),16) for s in cases}
        for key,name in [("visual","S_visual"),("independent","S_nonLLM")]:
            pred[name] = pred[selection[f][key]]
        docs = {s:dict(queries=fixed(e),docs=panel(fixed(e))) for s,e in cases.items()}
        assert all(verify_doc(d) for row in docs.values() for d in row["docs"])
        assert all(abs(replay(cases[s],r["docs"],params)-pred["S09"][s])<1e-10 for s,r in docs.items())
        m = [e["M"] for e in cases.values() if e["M"] is not None]
        out = dict(cases=cases, scores=pred, panels=docs, transfer=params)
        seal(RUN/f"base{f}.json",out)
        audit.append(dict(fold=f,N=len(cases),K=K[int(f)],D=len(cases),M=len(m),size_missing=len(cases)-len(m),
                          cached=len(cases)+len(m),physical=0,cosine_min=np.min(m),cosine_max=np.max(m),
                          sha256=fp(out)))
    assert sum(r["M"] for r in audit)==587
    table("OBSERVATION_MANIFEST",audit)


if __name__=="__main__":
    main()
