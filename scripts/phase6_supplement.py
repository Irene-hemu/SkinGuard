"""Post-seal diagnostic tables for equal referrals, strata and calibration."""
import csv
from collections import defaultdict
from statistics import mean

from phase6_evaluate import save, REPORT, PRIVATE


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def table(name):
    return read(REPORT / ("P0_"+name+".csv"))


def grouped(rows, keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def main():
    workflow = read(PRIVATE / "protocol/results/full_workflow_comparison.csv")
    full = {}
    for (name,), rows in grouped(workflow,["policy"]).items():
        if name.startswith("full_"):
            full[name] = [sum(int(r[k]) for r in rows) for k in
                          ("cases","malignant","routed","covered","logical_visual_forwards")]
    for r in table("BASELINES_SUMMARY"):
        if r["head"]=="H*" and r["track"]=="B" and not r["seed"]:
            n,y,k,*_ = full["full_EfficientNet"]
            assert n-int(r["N"])+int(r["K"])==k
            full[r["strategy"]] = [n,y,k,y-int(r["remaining_FN"]),n+int(r["spent"])]
    save("WORKFLOW",[dict(strategy=k,cases=n,malignant=y,routed=q,covered=h,coverage=h/y,logical=b)
                     for k,(n,y,q,h,b) in full.items()])
    strata = []
    for (name,seed,group),rows in grouped(table("SKIN"),["strategy","seed","group"]).items():
        y,n,k,fn = [sum(int(r[t]) for r in rows) for t in ("malignant","negative","reviewed","residual")]
        strata.append(dict(strategy=name,seed=seed,group=group,malignant=y,negative=n,reviewed=k,
                           residual=fn,residual_rate=fn/y if y else None,review_rate=k/n if n else None))
    save("SKIN_SUMMARY",strata)
    arms = []
    for (track,p,h,pct),rows in grouped(table("BASELINES_SUMMARY"),
                                        ["track","strategy","head","percent"]).items():
        if h!="H*":
            continue
        stats = {k:mean(float(r[k]) for r in rows) for k in
                 ("captured","capture_rate","precision","D_attempt","M_attempt","spent","weighted_seconds")}
        arms.append(dict(track=track,strategy=p,percent=pct,runs=len(rows),FN=81,K=117,**stats))
    save("MATCHED",arms)
    cal = table("RISK_CALIBRATION")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="510" viewBox="0 0 920 510">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" fill="#193145" font-size="14">',
           '<text x="35" y="32" font-size="19">PAD development · reliability by predicted risk bin</text>',
           '<text x="35" y="490">Observed fraction (vertical) vs mean predicted risk (horizontal) · circle area tracks bin size</text>']
    for j,p in enumerate(["B06","B19"]):
        x = 65+445*j
        svg.append(f'<text x="{x}" y="67">{p} dynamic · H* (blue) and historical (orange)</text>')
        for b in range(6):
            u,v=x+70*b,435-70*b
            svg.append(f'<path stroke="#dbe2e9" d="M{x} {v}h350 M{u} 85v350"/>')
            svg.append(f'<text x="{x-37}" y="{v+4}">{b/5:.1f}</text><text x="{u-10}" y="458">{b/5:.1f}</text>')
        svg.append(f'<path stroke="#667784" stroke-dasharray="5 4" d="M{x} 435l350 -350"/>')
        for head,color in [("old","#d16919"),("H*","#0075c2")]:
            for r in cal:
                if (r["track"],r["strategy"],r["head"],r["state"])!=("B",p,head,"all"):
                    continue
                if r["bin"]=="-1" or not int(r["n"]):
                    continue
                cx,cy=x+350*float(r["mean_p"]),435-350*float(r["rate"])
                radius=max(3,int(r["n"])**.5*.6)
                svg.append(f'<circle cx="{cx}" cy="{cy}" r="{radius}" stroke="{color}" fill="{color}" fill-opacity=".28"><title>{head} n={r["n"]}</title></circle>')
    (REPORT/"reliability.svg").write_text("\n".join(svg+["</g></svg>"]))


if __name__ == "__main__":
    main()
