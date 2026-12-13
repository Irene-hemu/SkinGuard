"""CPU read-only verification. Never runs a generator or creates a receipt."""
import base64
import hashlib
from datetime import timedelta
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score,roc_auc_score
from phase7_roles import cohort,split
from phase9_core import *
from phase9_refs import build
from phase9_seal import expanded,splitfit,gate,FAMILIES
from phase9_evaluate import evaluate
from phase9_audit import rag,costs,audit


def read(name):
    with (O/f"P9_{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def compare(name,rows):
    old = read(name)
    assert len(rows)==len(old)
    for x,y in zip(rows,old):
        for k,v in x.items():
            if isinstance(v,float):
                assert np.isclose(v,float(y[k]),atol=1e-11,rtol=1e-10),(name,k)
            else:
                assert y[k]==("" if v is None else str(v)),(name,k)


def signal():
    v,rows,_ = audit()
    compare("VISUAL_SIGNAL",rows)
    compare("COSTS",costs())
    assert v==load(R/"signal.json")
    images = load(R/"images.json")
    groups = load(R/"components.json")
    seen = {}
    for s,r in images.items():
        path = R/(s+".jpg")
        assert filehash(path)==r["jpeg"]
        with Image.open(path) as im:
            assert not im.getexif() and list(im.size)==r["size"] and max(im.size)<=512
            assert sha(im.convert("RGB").tobytes())==r["pixels"]
        assert seen.setdefault(r["pixels"],groups[s])==groups[s]
    assert len(seen)==1506
    for f in range(4):
        for j in load(P8/f"{f}-I2.jobs"):
            url = j["messages"][0]["content"][0]["image_url"]["url"]
            assert sha(base64.b64decode(url.split(",")[1]))==images[j["id"]]["jpeg"]
    panel = load(R/"panel.json")
    assert panel==mismatch(panel,groups)
    assert len(list(R.glob("*.meta")))==4
    count = 0
    for p in R.glob("*.started"):
        r = load(p.with_suffix(".out"))
        assert int(p.read_text())==len(r["logits"])
        count += len(r["logits"])
        for j,(kind,s) in enumerate(r["tasks"]):
            if kind=="real":
                x,y = r["logits"][2*j:2*j+2]
                assert v[s]==(x[0]+y[1]-x[1]-y[0])*.5
    assert count==3172 and sum(load(p)["seconds"] for p in R.glob("*.end"))<24*3600
    print("G1 1512 photos, 590 I2 byte matches, 1506 pixel hashes, 3172 raw A/B sequences and 24 controls")


def roles(lock):
    truth = cohort()
    folds = load(".runtime/phase4/nested_predictions.json")["folds"]
    inner = load(P0/"inner.json")
    bank = load(P0/"bank.json")|load(R/"extra.json")
    groups = load(R/"components.json")
    assert {slot(c):fp(r["cluster"]) for c,r in truth.items()}==groups
    single = [0,0]
    v = load(R/"signal.json")
    rows = []
    for p in R.glob("deep-*.json"):
        data = load(p)
        membership = {}
        for c,j in data["split"].items():
            assert membership.setdefault(truth[c]["cluster"],j)==j
        assert set(membership.values())==set(range(4))
    assert len(list(R.glob("deep-*.json")))==64
    for f in range(4):
        key = str(f)
        changed = {c:dict(r,y=1-r["y"]) if c in folds[key]["outer_hold"] else r for c,r in truth.items()}
        y = split({key:folds[key]},changed)[key]
        assert y==load(RUN/f"fit{f}.json")
        refs = build(f,y,bank,inner)
        assert refs==load(R/f"refs{f}.json")
        old = load(P8/f"inner{f}.json")
        for j in range(4):
            ids = refs[f"{f}-{j}"]["valid"]
            target = {slot(c):b for c,b in y.items()}
            for i,ix in enumerate(({s:s for s in ids},mismatch(ids,groups))):
                single[i] += sum(target[s] for s in order({s:v[t] for s,t in ix.items()})[:len(ids)//5])
            for s,z in ids.items():
                assert all(abs(t-old[str(j)]["scores"][a][s])<1e-10 for a,t in z.items())
        history,params,chosen = splitfit(f,y,load(R/"signal.json"),groups)
        assert params==load(R/f"params{f}.json") and chosen==lock["chosen"][f]
        rows.extend(history)
        assert expanded(f,lock,y)==load(R/f"full{f}.json")
    print("V standalone inner hits vs wrong, repeated FN occurrences",single)
    compare("INNER",rows)
    assert {a:gate(rows,a) for a in FAMILIES}==lock["gates"]
    assert next(a for a in FAMILIES if lock["gates"][a]["pass_gate"])==lock["primary"]=="V04"
    print("G2 flipped held labels, 64 deeper splits, 16 inner pools, 4 training-only fits and all queues reproduced")


def independent(lock):
    truth = {slot(c):r for c,r in cohort().items()}
    rng = np.random.default_rng(20261213)
    weights,picked,ap,auc = {},{},{},{}
    windows = []
    for f,k in enumerate([29,30,32,26]):
        pack = load(R/f"full{f}.json")
        x = pack["scores"]
        keys = sorted(x["V01"],key=lambda s:fp([9,s]))
        wins = [keys[i:i+10] for i in range(0,len(keys),10)]
        windows.extend(wins)
        base = load(RUN/f"base{f}.json")["scores"]
        for name,old in zip(("V00","V01","V02_S06","V02_S07","V02_DM"),("S_nonLLM","S04","S06","S07","S05")):
            assert x[name]==base[old]
        clusters = sorted({truth[s]["cluster"] for s in keys})
        n = len(clusters)
        draw = rng.multinomial(n,[1/n]*n,size=2200)
        for s in keys:
            if truth[s]["y"]:
                weights[s] = draw[:,clusters.index(truth[s]["cluster"])]
        for win in wins:
            directions = []
            for a in ["G01"]+[f"G02_{i}" for i in range(20)]:
                moves = []
                for s in win:
                    pct = (1+sum((z<x["V01"][s])+(z<=x["V01"][s]) for z in x["V01"].values()))/(2*len(keys))
                    step = (x[a][s]-pct)*20
                    assert abs(round(step)-step)<1e-9 and abs(round(step))<=1
                    moves.append(round(step))
                directions.append(sorted(moves))
            assert all(v==directions[0] for v in directions)
        for a,z in x.items():
            assert z.keys()==x["V01"].keys()
            idx = sorted(z,key=lambda s:(-z[s],hashlib.sha256(f'[20261213,"{s}"]'.encode()).hexdigest()))
            assert idx==pack["queues"][a]
            picked.setdefault(a,set()).update(idx[:k])
            y = [truth[s]["y"] for s in keys]
            values = [z[s] for s in keys]
            ap[a] = ap.get(a,0)+len(keys)*average_precision_score(y,values)
            auc[a] = auc.get(a,0)+len(keys)*roc_auc_score(y,values)
    assert windows==load(R/"windows.json") and len(windows)==60
    assert len({s for win in windows for s in win})==590
    assert len(weights)==81
    captures = load(R/"captures.json")
    draws = {}
    for row in read("FUSION"):
        a = row["arm"]
        q = picked[a]
        assert len(q)==117 and sorted(q&weights.keys())==captures[a] and len(captures[a])==int(row["hits"])
        assert np.allclose([ap[a]/590,auc[a]/590],[float(row["ap"]),float(row["auc"])])
        draws[a] = sum(weights[s] for s in captures[a])
    for row in read("PAIRWISE"):
        a,b = row["arm"],row["ref"]
        limits = np.percentile((draws[a]-draws[b])*100/sum(weights.values()),[2.5,97.5])
        assert np.allclose(limits,[float(row["low"]),float(row["high"])])
    assert [len(captures[a]) for a in ("V00","V01","V04","V06","V07","V05")]==[41,44,46,44,44,47]
    assert read("API_LEDGER")[0]["attempts"]=="0"
    assert rag()==dict(identical=0,repeat_rejected=28,verified_cards=168)
    for name,rows in evaluate().items():
        compare(name,rows)
    print("G3-G5 60 windows, 20 rule randomizations, zero API, 168 historical cards,",
          len(picked),"queues, AP/AUROC, component draws 2200, curves and groups")


def verify():
    if not __debug__:
        raise RuntimeError("enable assertions")
    d = load(O/"P9_DEADLINE.json")
    lock = load(O/"P9_SELECTION_LOCK.json")
    protocol = load(O/"P9_PROTOCOL_LOCK.json")
    assert protocol["deadline"]==filehash(O/"P9_DEADLINE.json")
    assert filehash(next(Path("phase9").glob("*Implementation*")))==d["spec"]
    t = datetime.fromisoformat(d["T0"])
    assert datetime.fromisoformat(d["deadline"])==t+timedelta(hours=6)
    assert datetime.fromisoformat(d["stop_experiments"])==t+timedelta(hours=5.5)
    assert d["T0"]<protocol["time"]<lock["at"]<lock["sealed"]<d["stop_experiments"]
    assert all(load(p)["at"]<lock["at"] for p in R.glob("*.out"))
    assert all(filehash(p)==h for p,h in protocol["prior"].items())
    assert lock["windows"]==filehash(R/"windows.json") and lock["signal"]==filehash(R/"signal.json")
    assert lock["inner"]==filehash(O/"P9_INNER.csv") and lock["seal_code"]==filehash("scripts/phase9_seal.py")
    assert all(lock[k]==v for k,v in load(O/"P9_PRIMARY_LOCK.json").items())
    assert all(filehash(R/f"refs{f}.json")==h for f,h in enumerate(lock["refs"]))
    assert all(load(p)["script"]==filehash("scripts/phase9_gpu.py") for p in R.glob("*.meta"))
    assert all(filehash(p)==h for p,h in load(OLD/"P8_PROTOCOL_LOCK.json")["prior"].items())
    assert all(filehash(Path("scripts")/p)==h for p,h in lock["scripts"].items())
    assert all(filehash(MODEL/p)==h for p,h in protocol["weights"].items())
    signal()
    roles(lock)
    independent(lock)
    frozen = load(O/"P9_FROZEN.json")
    assert frozen["closed"]<d["deadline"] and frozen["status"]=="P9_STOP_REDIRECT_NEGATIVE_OR_INCONCLUSIVE"
    for p,h in frozen["files"].items():
        assert filehash(p)==h,p
    assert frozen["private"]==private()
    print("G6 sealed",len(frozen["files"]),"files and private manifest verified")


def private():
    return fp({p.name:filehash(p) for p in sorted(R.iterdir()) if p.suffix in
               {".json",".out",".started",".meta",".end",".time"}})


if __name__=="__main__":
    verify()
