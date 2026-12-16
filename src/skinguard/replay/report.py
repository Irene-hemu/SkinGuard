"""Export only cohort-level statistics. Never export predictions or request bodies."""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .base import ROOT, dataset, dmy, require, top
from .stats import compare, quality, ranking, tie_keys


def table(out, name, records):
    pd.DataFrame(records).to_csv(out / (name + ".csv"), index=False, float_format="%.8g")


def summarize(out, df, fold, pool, scheduled, visual, spent):
    out.mkdir(parents=True, exist_ok=True)
    ids = df.DDI_ID.to_numpy()[pool]
    y = df.y.to_numpy()
    tones = df.skin_str.to_numpy()
    keys = tie_keys(ids)
    arms = {**scheduled, **visual}
    rows, strata = [], []
    for name, scores in arms.items():
        mask = pool if name in scheduled else np.ones(len(df),bool)
        count = 0
        if name == "A4":
            count = 3*len(ids)
        elif name.startswith("A+"):
            count = len(ids)
        elif name == "A3" or name.endswith("_matched"):
            count = spent
        elif name.startswith(("A1_","A2")):
            count = 232
        result = ranking(scores[pool],y[pool],ids,keys)
        rows.append(dict(arm=name,metric_n=int(mask.sum()),checks=count,**result,
                         **quality(scores[mask], y[mask], fold[mask])))
        selected = top(df.DDI_ID.to_numpy(),scores,pool)
        for t in sorted(set(tones)):
            group = tones == t
            chosen = selected[group[selected]]
            strata.append(dict(arm=name,tone=t,pool_n=int(sum(group & pool)),missed=int(y[group & pool].sum()),
                               seats=len(chosen),hits=int(y[chosen].sum()),
                               auroc=dmy.roc_auc_score(y[group & mask],scores[group & mask]),
                               auprc=dmy.average_precision_score(y[group & mask],scores[group & mask])))
    table(out,"metrics",rows)
    table(out,"tone",strata)
    pairs = [(a,"A0") for a in ("A+V","A+D","A+M","A4","A2")]
    pairs += [("E0","D0"),("A3","A2"),("A3","A2_matched"),("C1","B1mirror"),("C1","hard"),
              ("C1single","B1"),("B1","D0"),("C1","D0"),("D1","B2"),("D1","D0"),("D1","C1"),
              ("C2E","B2E"),("C2E","E0"),("C2E","C1")]
    draws = np.random.default_rng(42).integers(len(ids),size=(2000,len(ids)))
    paired = [dict(left=a,right=b,**compare(arms[a][pool],arms[b][pool],y[pool],ids,draws))
              for a,b in pairs if a in arms and b in arms]
    table(out,"paired",paired)
    random = [r["hits"] for r in rows if r["arm"].startswith("A1_") and not r["arm"].endswith("_matched")]
    require(len(random) == 30,"incomplete random controls")
    figure(out, paired, random)


def figure(out, paired, random):
    plt = dmy.plt
    fig,(ax,bx) = plt.subplots(1,2,figsize=(11,6),gridspec_kw={"width_ratios":[1.7,1]},layout="constrained")
    y = np.arange(len(paired))
    ax.axvline(0,color="#8395a0",ls="--")
    for i,r in enumerate(paired):
        ax.plot([r["low"],r["high"]],[i,i],lw=2,color="#5f99a1")
        ax.scatter(r["delta"],i,color="#12385d",zorder=2)
    ax.set_yticks(y,[r["left"]+" - "+r["right"] for r in paired])
    ax.invert_yaxis()
    ax.set_xlabel("Additional recoveries at 93 slots")
    ax.set_title("Paired differences | 95% bootstrap intervals")
    counts, freq = np.unique(random,return_counts=True)
    bx.bar(counts,freq,color="#367d78")
    bx.set_title("Random policy | 30 seeds")
    bx.set_xlabel("Recovered cases")
    bx.set_ylabel("Seeds")
    for panel in [ax,bx]:
        panel.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"paired.png",dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("offline","formal"))
    stage = parser.parse_args().stage
    df, _, _, fold, pool = dataset()
    directory = ROOT / stage
    out = Path("reports/replay") / stage
    if stage == "offline":
        scheduled = dict(np.load(ROOT/"controls.npz"))
        tools = np.load(ROOT/"tools.npz")
        visual = {k:tools[k] for k in ("D0","E0")}
        spent = 0
    else:
        scheduled = dict(np.load(directory/"scheduled.npz"))
        visual = dict(np.load(directory/"visual.npz"))
        spent = sum(json.loads((directory/"actions.json").read_text())["spent"])
        require("A3" in scheduled and len(visual)==12, "partial experiment")
        db = sqlite3.connect(f"file:{directory}/ledger.sqlite?mode=ro",uri=True)
        ledger = pd.read_sql_query("""SELECT arm, count(*) attempts, sum(status=200) successes,
            sum(tokens) tokens, sum(tokens IS NULL) unknown_usage, sum(elapsed) seconds,
            sum(cost) cost FROM attempts GROUP BY arm""",db)
        require(all(ledger.loc[ledger.arm==arm,"successes"].tolist()==[651] for arm in ("B+","B-","C+","C-")),
                "missing calls")
        out.mkdir(parents=True,exist_ok=True)
        ledger.to_csv(out/"cost.csv",index=False)
        values = json.loads((directory/"values.json").read_text())
        require(len(values)==651,"incomplete readouts")
        table(out,"flags",[dict(direction=a, **{k:sum(v["detail"][a][k] for v in values.values())
              for k in ("other","abstain","censored")}) for a in ("C+","C-")])
    summarize(out,df,fold,pool,scheduled,visual,spent)


if __name__ == "__main__":
    main()
