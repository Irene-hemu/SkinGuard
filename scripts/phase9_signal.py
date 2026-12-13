from collections import Counter, defaultdict
import numpy as np
from phase8_rank import diagnostics
from phase9_core import *


def align(a,b):
    assert np.isfinite([a,b]).all()
    return ((a[0]-a[1])+(b[1]-b[0]))/2


def audit():
    index = load(R/"images.json")
    panel = load(R/"panel.json")
    scores = defaultdict(dict)
    sides = []
    costs = []
    for g in range(4):
        meta = load(R/f"gpu{g}.meta")
        assert meta["ids"]==[32,33] and all(t in p for t,p in zip(TEXT,meta["prompts"]))
        rows = [load(p) for p in sorted(R.glob(f"gpu{g}-*.out"))]
        for row in rows:
            assert 2*len(row["tasks"])==len(row["logits"])==len(row["tokens"])
            for j,(kind,s) in enumerate(row["tasks"]):
                a,b = row["logits"][2*j:2*j+2]
                assert s not in scores[kind]
                scores[kind][s] = align(a,b)
                if kind=="real":
                    sides.append((a[0]-a[1],b[1]-b[0]))
        costs.append(dict(source=f"gpu{g}",sequences=sum(len(r["tokens"]) for r in rows),
                         tokens=sum(sum(r["tokens"]) for r in rows),peak_bytes=max(r["peak"] for r in rows),
                         forward_seconds=sum(r["seconds"] for r in rows),worker_seconds=load(R/f"gpu{g}.end")["seconds"]))
    v = scores["real"]
    assert len(v)==1512 and v.keys()==index.keys() and len(panel)==24
    assert sum(r["sequences"] for r in costs)==3172
    diff = {k:[abs(v[s]-scores[k][s]) for s in panel] for k in ("gray","wrong","repeat")}
    assert max(diff["repeat"])<=1 and min(np.median(diff[k]) for k in ("gray","wrong"))>.1
    assert max(abs(v[panel[s]]-scores["wrong"][s]) for s in panel)<=1
    rows = [dict(scope="all",n=len(v),levels=len(set(v.values())),largest=max(Counter(v.values()).values()),
                 median_gray=np.median(diff["gray"]),median_wrong=np.median(diff["wrong"]),max_repeat=max(diff["repeat"]),
                 order_corr=np.corrcoef(np.array(sides).T)[0,1],solid=scores["solid"]["test"],shape=scores["shape"]["test"],
                 exif=sum(x["exif"] for x in index.values()),text_edges=sum(x["text_or_marks"] for x in index.values()),
                 lines=sum(x["line"] for x in index.values()),median_border_sd=np.median([x["background"] for x in index.values()]))]
    for f in range(4):
        x = {s:v[s] for s in load(RUN/f"base{f}.json")["cases"]}
        rows.append(dict(scope=f,n=len(x),**diagnostics(x,K[f])))
    assert sum(r["ties"] for r in rows[1:])<=.2*117
    return v,rows,costs


if __name__=="__main__":
    check()
    v,rows,costs = audit()
    seal(R/"signal.json",v)
    table("VISUAL_SIGNAL",rows)
    print(rows)
