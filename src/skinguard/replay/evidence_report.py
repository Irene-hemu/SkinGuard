"""Aggregate joint-decision results and audit request order, costs and rankings."""
from collections import Counter
import json
from pathlib import Path
import random
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .base import ROOT, dataset, require, sha, top
from .evidence import OUT, TAILS
from .gateway import digest, RETURNED
from .report import table
from .stats import compare, fuse, quality, ranking, tie_keys

REPORT = Path("reports/replay/joint")


def load(path):
    return json.loads(path.read_text())


def audit():
    pilot = load(OUT/"pilot.json")
    old = load(ROOT/"formal/values.json")
    changes = sum(old[i] != r for i, r in pilot["P"].items())
    entries = sorted(load(ROOT/"references.json"), key=lambda e: not e["pilot"])
    require(Counter(e["fold"] for e in entries[:20]) == {i:4 for i in range(1,6)}, "folds")
    order = []
    for e in entries:
        groups = "PNE"
        ops = [(g, a) for g in groups for a in TAILS]
        random.Random(digest([42, e, "joint"])).shuffle(ops)
        order.extend(ops)
    db = sqlite3.connect(f"file:{OUT}/ledger.sqlite?mode=ro", uri=True)
    archive = db.execute("select count(*) from sqlite_master where name='outages'").fetchone()[0]
    union = " union all select * from outages" if archive else ""
    rows = pd.read_sql_query("select * from attempts" + union + " order by started", db)
    require(rows.status.isin([200,429,-1,408,500,502,503,504]).all(), "status")
    good = rows.loc[rows.status == 200]
    require(all(load_resp and json.loads(load_resp)["model"] == RETURNED for load_resp in good.response),
            "backend drift")
    require(len(order) == len(good) == good.key.nunique() == rows.key.nunique()
            and rows.key.value_counts().max() <= 12, "incomplete ledger")
    require(list(good.arm) == [a for _, a in order], "request order")
    rows["group"] = rows.key.map(dict(zip(good.key, [g for g, _ in order])))
    rows["success"] = rows.status == 200
    rows["limited"] = rows.status == 429
    stats = rows.groupby(["group","arm"]).agg(
        attempts=("id","size"), successes=("success","sum"), limited=("limited","sum"),
        tokens=("tokens","sum"), seconds=("elapsed","sum"), cost=("cost","sum")).reset_index()
    table(REPORT, "cost", stats)
    summary = dict(revision=load(OUT/"run.json")["revision"], pilot_changed=changes,
                   requests=len(good), attempts=len(rows), statuses=rows.status.value_counts().to_dict(),
                   tokens=int(rows.tokens.sum()), missing_usage=int(good.tokens.isna().sum()),
                   seconds=float(rows.started.iloc[-1]+rows.elapsed.iloc[-1]-rows.started.iloc[0]),
                   hashes={k:sha(OUT/k) for k in ("run.json","pilot.json","values.json")})
    (REPORT/"manifest.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(summary)


def uniform_hits(scores, labels, seats):
    """Post hoc diagnostic. Uniform sampling without replacement at the cutoff."""
    threshold = np.sort(scores)[-seats]
    tied = scores == threshold
    above = scores > threshold
    return labels[above].sum() + (seats - above.sum()) * labels[tied].mean()


def compute(results):
    df, _, folds, fold, pool = dataset()
    ids, y, tone = (df[k].to_numpy() for k in ("DDI_ID","y","skin_str"))
    keys = tie_keys(ids[pool])
    tools = np.load(ROOT/"tools.npz")
    old = np.load(ROOT/"formal/visual.npz")
    arms = {k:old[k] for k in ("B1mirror","C1","D1","C2E")}
    flags = []
    for group in "PNE":
        cases = [results[group][str(i)] for i in range(len(df))]
        for k, label in [("B1mirror","B"), ("C1","C"), ("B1","Bsingle"),
                         ("C1single","Csingle"), ("hard","hard")]:
            arms[group+label] = np.array([r["scores"][k] for r in cases], dtype=float)
        for a in TAILS:
            v = [r["detail"][a] for r in cases]
            flags.append(dict(group=group, arm=a, count=len(v), zeros=sum(t["value"]==0 for t in v),
                              **{k:sum(t.get(k,False) for t in v) for k in ["abstain","censored","other"]}))
    table(REPORT, "flags", flags)
    pairs = [("PB","B1mirror"), ("PC","C1"), ("PC","PB"), ("EB","NB"), ("EC","NC")]
    for g, base, prior in [("N","D0","D1"), ("E","E0","C2E")]:
        arms[base] = tools[base]
        b,c,ml,ib = g+"B",g+"C",g+"ML",g+"IB"
        arms[ml] = fuse(arms[base], arms["PC"], y, folds)[0]
        arms[ib] = fuse(arms[base], arms["PB"], y, folds)[0]
        pairs.extend([(b,"PB"),(c,"PC"),(c,b),(ml,b),(ml,c),(b,base),(c,base),
                      (ml,base),(ml,ib),(ib,b),(ml,prior),(g+"Bsingle","PBsingle"),
                      (g+"Csingle","PCsingle"),(g+"Csingle",g+"Bsingle")])
    rows, strata, selections = [], [], {}
    for k, s in arms.items():
        selected = top(ids,s,pool)
        selections[k] = set(selected)
        ranked = ranking(s[pool], y[pool], ids[pool], keys)
        independent = df.loc[pool,["DDI_ID","y"]].assign(score=s[pool]).sort_values(
            ["score","DDI_ID"], ascending=[False,True]).head(93)
        require(list(independent.DDI_ID)==list(ids[selected]) and independent.y.sum()==ranked["hits"],
                "ranking mismatch")
        rows.append(dict(arm=k, uniform_hits=uniform_hits(s[pool], y[pool], 93), **ranked, **quality(s,y,fold),
                         rho_D0=spearmanr(s[pool],tools["D0"][pool]).statistic,
                         rho_E0=spearmanr(s[pool],tools["E0"][pool]).statistic))
        for t in sorted(set(tone)):
            sel = selected[tone[selected]==t]
            strata.append(dict(arm=k, tone=t, missed=y[pool & (tone==t)].sum(),
                               seats=len(sel), hits=y[sel].sum()))
    table(REPORT, "metrics", rows)
    table(REPORT, "tone", strata)
    draws = np.random.default_rng(42).integers(pool.sum(),size=(2000,pool.sum()))
    rows = []
    for a,b in pairs:
        r = compare(arms[a][pool],arms[b][pool],y[pool],ids[pool],draws)
        both = selections[a] & selections[b]
        require(y[list(both)].sum() == r["common"], "paired mismatch")
        rows.append(dict(left=a,right=b, **r, seats_common=len(both)))
    table(REPORT, "paired", rows)
    return arms


if __name__ == "__main__":
    REPORT.mkdir(parents=True,exist_ok=True)
    audit()
    compute(load(OUT/"values.json"))
    from matplotlib.font_manager import FontProperties
    import matplotlib.pyplot as plt
    pairs = pd.read_csv(REPORT/"paired.csv").set_index(["left","right"])
    names = ["整数加入数值证据", "连续分加入数值证据", "共同输入下连续分减整数",
             "机器学习融合减联合整数", "机器学习融合减联合连续分", "机器学习融合减数值基准"]
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",size=12)
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(13,5.4))
    lim = max(abs(pairs.low).max(),abs(pairs.high).max())+2
    for ax,g,title in zip(axes,"NE",["ResNet50 与 ViT", "再加入 DINOv2 与 MONET"]):
        ax.axvline(0,color="#aab5bc",ls="--")
        ax.set_xlim(-lim,lim)
        ax.set_ylim(5.5,-.7)
        ax.set_yticks(range(6),names,fontproperties=font)
        ax.set_title(title,fontproperties=font,pad=14)
        ax.spines[["right","top","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.grid(axis="x",color="#eef0f1")
        b,c,m = g+"B",g+"C",g+"ML"
        for j,p in enumerate([(b,"PB"),(c,"PC"),(c,b),(m,b),(m,c),(m,"D0" if g=="N" else "E0")]):
            r = pairs.loc[p]
            color = "#00766d" if j<3 else "#ac501f"
            ax.plot([r.low,r.high],[j,j],color=color,lw=2)
            ax.scatter(r.delta,j,s=70,color=color,zorder=5)
            ax.text(r.delta,j-.19,f"{r.delta:+.0f}  [{r.low:g}, {r.high:g}]",ha="center",color=color)
    fig.suptitle("93 个复核名额下的挽回数差值与 95% 配对区间",fontproperties=font,fontsize=17)
    fig.tight_layout()
    fig.savefig(REPORT/"comparison.png",dpi=155)
