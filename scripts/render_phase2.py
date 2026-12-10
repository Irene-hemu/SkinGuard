"""Aggregate-only research figures for the Phase 2 report."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2_experiment import recipe_key,csv_file
from skinguard.data import load_json
from skinguard.runtime import SECOND,STABILITY

ROOT=Path(".runtime")
OUT=Path("phase2")
FIG=OUT/"figures"
PALETTE=["#286D81","#E77D62","#4C906C","#8470A3","#C99A37"]


def load_csv(path):
    with path.open(newline="",encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save(figure,name):
    figure.savefig(FIG/(name+".png"),dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(figure)


def budget_curves():
    data=load_csv(OUT/"results/budget_curves.csv")
    fig,ax=plt.subplots(figsize=(7.6,4.25),layout="constrained")
    names=("Random","Fixed-first","Boundary","High-risk","C6")
    for name,color in zip(names,PALETTE):
        series=sorted((float(r["multiplier"]),int(r["captured_fn"])) for r in data if
            r["policy"]==name and r["ratio"]=="0.2" and r["tools"]==SECOND and r["seed"]=="0")
        ax.plot(*zip(*series),label="Learned legacy" if name=="C6" else name,color=color,marker="o",lw=1.8)
    ax.axhline(4,color="#83888e",linestyle="--",label="Base-score rank")
    ax.set(title="PAD exploratory · fixed top-25 review queue",xlabel="Budget / initial negatives",
           ylabel="Captured original FN (out of 15)",xticks=[0,.25,.5,1,2],ylim=(0,12))
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.17)
    ax.legend(ncol=2,frameon=False)
    save(fig,"pad_budget_curve")


def ddi_burden():
    rows=load_csv(OUT/"ddi/group_metrics.csv")
    groups=["I–II","III–IV","V–VI"]
    table={(r["policy"],r["group"]):r for r in rows
           if r["policy"] in {"B1","C2"} and r["multiplier"]=="1.0"}
    idx=np.arange(3)
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for policy,offset,color in [("B1",-.18,PALETTE[0]),("C2",.18,PALETTE[1])]:
        for ax,field in zip(axes,("residual_all","review_rate")):
            ax.bar(idx+offset,[float(table[policy,g][field])*100 for g in groups],.35,label=policy,color=color)
    for ax,title in zip(axes,("Residual FN / malignant (%)","Additional review / initial negatives (%)")):
        ax.set(xticks=idx,xticklabels=groups,title=title)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle("DDI exploratory · 24 shared review slots · image-level summaries")
    save(fig,"ddi_group_burden")


def calibration():
    archive=load_json(OUT/"results/receipts.json")
    y={r["id"]:r["y"] for r in load_json(ROOT/"data/truth/internal_test.json")}
    fig,ax=plt.subplots(figsize=(5.2,4.6),layout="constrained")
    rows=[]
    for strategy,color in zip(("C0","C2","C6"),PALETTE):
        recipe=[strategy,.2,.5,[SECOND,STABILITY],0]
        record=load_json(ROOT/"phase2/sealed"/archive["lock_sha256"]/(recipe_key(recipe)+".json"))
        cases=[c for c in record["run"]["cases"] if c["base"]==0]
        groups=[]
        for part,indices in enumerate(np.array_split(np.argsort([r["risk"] for r in cases]),4),1):
            n=len(indices)
            avg=float(np.mean([cases[i]["risk"] for i in indices]))
            rate=float(np.mean([y[cases[i]["id"]] for i in indices]))
            groups.append((avg,rate))
            rows.append({"policy":strategy,"equal_count_bin":part,"n":n,"average_score":avg,
                         "observed_fn_share":rate,"malignant":sum(y[cases[i]["id"]] for i in indices)})
        ax.plot(*zip(*groups),marker="o",label=strategy,color=color)
    ax.plot([0,1],[0,1],linestyle="--",color="#85898e",linewidth=.8,label="Ideal probability")
    ax.set(xlim=(0,.65),ylim=(0,.65),xlabel="Mean model score in bin",ylabel="Observed malignant fraction",
           title="PAD initial negatives · four equal-count bins")
    ax.legend(frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    save(fig,"pad_risk_reliability")
    csv_file(OUT/"results/negative_reliability.csv",rows)


if __name__=="__main__":
    FIG.mkdir(exist_ok=True,parents=True)
    budget_curves()
    ddi_burden()
    calibration()
