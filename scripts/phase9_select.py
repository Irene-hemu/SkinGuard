"""No outer outcome loader. Train fixed alternatives on fold-local roles only."""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from phase7_baselines import linear
from phase9_core import *

FAMILIES = {"V04":("S04","L"),"V05":("S06","L"),"V08a":("S04","R"),"V08b":("S06","R")}
GRID = {"L":[.1,1.],"R":[.1,.25,.5]}


def ranks(x):
    return dict(zip(x,(rankdata(list(x.values()))/len(x)).tolist()))


def fusion(data,y,v,groups,a,t):
    base,kind = FAMILIES[a]
    train,valid = data["train"],data["valid"]
    assert train.keys()<=y.keys() and not train.keys()&valid.keys()
    assert not {groups[s] for s in train}&{groups[s] for s in valid}
    scores,params = {},{}
    for m in ("real","noV","wrong"):
        def design(pool):
            ix = mismatch(pool,groups) if m=="wrong" else {s:s for s in pool}
            return {s:[r[base]]+([] if m=="noV" else [v[ix[s]]]) for s,r in pool.items()}
        z = design(valid)
        if kind=="L":
            x = design(train)
            p = linear(list(x.values()),[y[s] for s in x],t)
            params[m] = p
            scores[m] = {s:float(np.dot(row,p["beta"])+p["bias"]) for s,row in z.items()}
        else:
            b = ranks({s:r[0] for s,r in z.items()})
            w = ranks({s:r[-1] for s,r in z.items()})
            scores[m] = b if m=="noV" else {s:(1-t)*b[s]+t*w[s] for s in z}
    return scores,params


def metric(x,y):
    k = len(x)//5
    return sum(y[s] for s in order(x)[:k]),float(average_precision_score([y[s] for s in x],list(x.values())))


def splitfit(f,labels,v,groups):
    refs = load(R/f"refs{f}.json")
    y = {slot(c):b for c,b in labels.items()}
    assert not refs[str(f)]["valid"].keys()&y.keys()
    history,params,chosen = [],{},{}
    for a,(_,kind) in FAMILIES.items():
        options = {}
        for t in GRID[kind]:
            sub = []
            for j in range(4):
                key = f"{f}-{j}"
                data = refs[key]
                x = data["valid"]
                scores,p = fusion(data,{s:y[s] for s in data["train"]},v,groups,a,t)
                params[f"{key}/{a}/{t}"] = p
                row = dict(fold=f,inner=j,arm=a,param=t,n=len(x),fn=sum(y[s] for s in x),k=len(x)//5)
                for m,z in scores.items():
                    row[m],row[m+"_ap"] = metric(z,y)
                sub.append(row)
            options[t] = sub
        def sortkey(t):
            rows = options[t]
            return (-sum(r["real"] for r in rows),-sum(r["real_ap"]*r["n"] for r in rows),
                    -min((r["real"]-r["noV"])/max(r["fn"],1) for r in rows),t)
        chosen[a] = min(options,key=sortkey)
        history.extend(dict(r,selected=t==chosen[a]) for t,rows in options.items() for r in rows)
    return history,params,chosen


def gate(rows,a):
    rows = [r for r in rows if r["arm"]==a and r["selected"]]
    def total(k,rs=rows):
        return sum(r[k] for r in rs)
    delta = []
    for f in range(4):
        sub = [r for r in rows if r["fold"]==f]
        delta.append((total("real",sub)-total("noV",sub))/total("fn",sub))
    change = (total("real")-total("noV"))/total("fn")
    ap = sum((r["real_ap"]-r["noV_ap"])*r["n"] for r in rows)/total("n")
    ok = change>=.025 and sum(d>=0 for d in delta)>=3 and min(delta)>=-.025 and total("real")>total("wrong") and ap>=-.02
    return dict(pass_gate=ok,delta=delta,capture_change=change,ap_change=ap,
                **{k:total(k) for k in ("fn","real","noV","wrong","n")})


def queues(f,chosen,y,v,groups,primary):
    raw = load(RUN/f"base{f}.json")["scores"]
    scores = {a:raw[b] for a,b in zip(("V00","V01","V02_S06","V02_S07","V02_DM"),("S_nonLLM","S04","S06","S07","S05"))}
    scores["V03"] = {s:v[s] for s in raw["S04"]}
    data = load(R/f"refs{f}.json")[str(f)]
    x,params = fusion(data,{slot(c):b for c,b in y.items()},v,groups,primary,chosen[primary])
    scores.update({primary:x["real"],"V06":x["noV"],"V07":x["wrong"]})
    b,d = ranks(raw["S04"]),ranks(raw["S02"])
    moves = {s:1 if d[s]-b[s]>.2 else -1 if b[s]-d[s]>.2 else 0 for s in b}
    scores["G01"] = {s:b[s]+.05*moves[s] for s in b}
    for seed in range(20):
        random = {}
        for win in load(R/"windows.json"):
            if win[0] in b:
                for s,t in zip(win,sorted(win,key=lambda s:fp([SEED+seed,s]))):
                    random[s] = b[s]+.05*moves[t]
        scores[f"G02_{seed}"] = random
    assert all(x.keys()==b.keys() for x in scores.values())
    return dict(scores=scores,queues={k:order(x) for k,x in scores.items()},params=params)


def main():
    check()
    v,groups = load(R/"signal.json"),load(R/"components.json")
    rows,chosen = [],[]
    for f in range(4):
        history,params,choice = splitfit(f,load(RUN/f"fit{f}.json"),v,groups)
        seal(R/f"params{f}.json",params)
        rows.extend(history)
        chosen.append(choice)
    gates = {a:gate(rows,a) for a in FAMILIES}
    selected = next((a for a in gates if gates[a]["pass_gate"]),None)
    primary = selected or "V04"
    print(gates)
    table("INNER",rows)
    packs = []
    for f in range(4):
        pack = queues(f,chosen[f],load(RUN/f"fit{f}.json"),v,groups,primary)
        seal(R/f"rank{f}.json",pack)
        packs.append(fp(pack))
    seal(O/"P9_SELECTION_LOCK.json",dict(at=now(),protocol=filehash(O/"P9_PROTOCOL_LOCK.json"),
         chosen=chosen,gates=gates,primary=primary,diagnostic=selected is None,hashes=packs,
         inner=filehash(O/"P9_INNER.csv"),windows=filehash(R/"windows.json"),signal=filehash(R/"signal.json"),
         scripts={p.name:filehash(p) for p in Path("scripts").glob("phase9_*.py")},
         refs=[filehash(R/f"refs{f}.json") for f in range(4)],GPT="BLOCKED",G02="rule action matched only"))


if __name__=="__main__":
    main()
