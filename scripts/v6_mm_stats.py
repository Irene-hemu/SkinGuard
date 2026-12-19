"""Paired P0 outcomes and final automatic results at identical decisions and thresholds."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scripts.v6_p0_stats import metrics, summary, weights, transitions
from v6_mm_data import RUN, ARMS, GRID, REPORT, signals, replay, save, gray

MAIN = ARMS[:4]
PAIRS = [(a, b) for a in MAIN for b in ["C", "F", "B", "K"]] + [
    ("C", "B"),
    ("C", "K"),
    ("F", "C"),
    ("M3", "M1"),
    ("M3", "M2"),
    ("M4", "M3"),
    ("M3", "SO"),
    ("M3", "SK"),
    ("M3", "SOfixed"),
    ("M3", "SKfixed"),
    ("M4", "M1"),
    ("M4", "M2"),
]


def match(name, w):
    return name if w == 15 else name + "_" + str(w)


def tables(x, arms, traces, requests, grid):
    rows = []
    pairs = []
    routes = []
    end = []
    sweep = []
    subsets = [
        ("all", x.index),
        *[(str(f), u.index) for f, u in x.groupby("fold")],
        ("gray", x.index[gray(x.p_hard)]),
        ("card_changed", x.index[x.card_changed]),
    ]
    for subset, ids in subsets:
        y = x.loc[ids, "y"].to_numpy(bool)
        n = len(ids)
        w = weights(x.loc[ids, "fold"].values).astype(float)
        cache = {}
        extended = subset == "all"
        keys = {k for pair in PAIRS for k in pair}
        for name, a in arms.items():
            z = a.loc[ids]
            module, wt = grid[name]
            meta = dict(subset=subset, arm=name, module=module, weight=wt, n=n)
            full = name in keys or extended
            stats = metrics(y, z.p, z.pred, w if full else w[:1])
            cache[name] = stats
            raw = metrics(y, z.raw, z.raw >= x.loc[ids, "t_hard"], w[:1])
            rows.append(
                dict(
                    **meta,
                    **{k: v[0] for k, v in stats.items()},
                    **{"raw_" + k: v[0] for k, v in raw.items()},
                )
            )
            for extra in (False, True):
                t = traces[name, extra].loc[ids]
                b = traces["B", extra].loc[ids]
                good = t.positive == y
                auto = ~t.handoff
                p0 = t.pred == y
                routes.append(
                    dict(
                        **meta,
                        extra=extra,
                        requests=n * requests[name],
                        cross=t.cross.sum(),
                        up=(t.cross & t.pred).sum(),
                        down=(t.cross & ~t.pred).sum(),
                        added=t.added.sum(),
                        p1=t.p1.sum(),
                        p2=t.p2.sum(),
                        new=(t.p1 & ~b.p1).sum(),
                        cancel=(~t.p1 & b.p1).sum(),
                        handoff=t.handoff.sum(),
                        auto=auto.sum(),
                        coverage=auto.mean(),
                        auto_correct=(auto & good).sum(),
                        auto_fn=(auto & ~good & y).sum(),
                        auto_fp=(auto & ~good & ~y).sum(),
                        corrected=(~p0 & auto & good).sum(),
                        reversed=(p0 & auto & ~good).sum(),
                    )
                )

        def counts(v):
            return w @ np.asarray(v, int)

        def diff(a, b):
            row = dict(subset=subset, left=a, right=b, n=n)
            for k in cache[a]:
                summary(row, k, cache[a][k] - cache[b][k])
            moves = transitions(
                y, arms[a].loc[ids, "pred"].values, arms[b].loc[ids, "pred"].values
            )
            for k, v in moves.items():
                summary(row, k, counts(v))
            assert row["net"] == row["tp"] + row["tn"]
            summary(
                row,
                "mad",
                w @ abs(arms[a].loc[ids, "p"] - arms[b].loc[ids, "p"]).values / n,
            )
            return row, moves

        def final(a, b, h1, h2, moves):
            u = traces[a, h1].loc[ids]
            v = traces[b, h2].loc[ids]
            both = (~u.handoff & ~v.handoff).values
            row = dict(
                subset=subset,
                left=a,
                right=b,
                extra=h1,
                reference_extra=h2,
                n=n,
                common=both.sum(),
                requests=n * (requests[a] - requests[b]),
            )
            for k in ["p1", "p2", "handoff", "cross"]:
                summary(row, k, counts(u[k]) - counts(v[k]))
            for k, t in transitions(y, u.positive.values, v.positive.values).items():
                summary(row, k, counts(t * both))
            for k, flag in [
                ("retained", ~u.handoff & (u.positive == y)),
                ("lost", ~u.handoff & (u.positive != y)),
                ("unknown", u.handoff),
            ]:
                row[k] = (moves["fixed"] & flag).sum()
            assert (
                row["retained"] + row["lost"] + row["unknown"] == moves["fixed"].sum()
            )
            assert (
                row["both_right"] + row["both_wrong"] + row["fixed"] + row["harm"]
                == row["common"]
            )
            end.append(row)

        for a, b in PAIRS:
            row, moves = diff(a, b)
            pairs.append(row)
            for extra in (False, True):
                final(a, b, extra, extra, moves)
        for a in ["C", "F", *MAIN]:
            final(a, a, True, False, dict(fixed=np.zeros(n, bool)))
        if extended:
            for a in MAIN:
                for wt in GRID:
                    k = match(a, wt)
                    for b in dict.fromkeys(["C", match("C", wt), match("K", wt)]):
                        row, _ = diff(k, b)
                        sweep.append(row)
        print("stats", subset, flush=True)
    for name, records in [
        ("metrics", rows),
        ("paired", pairs),
        ("routing", routes),
        ("final", end),
        ("sweep", sweep),
    ]:
        save(name, records)
    plots(pd.DataFrame(rows), pd.DataFrame(pairs))


def plots(scores, pairs):
    s = scores[scores.subset == "all"].set_index("arm")
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, k in zip(axs.flat, ["auc", "brier", "fn", "fp"]):
        labels = ["C", *MAIN]
        z = np.array([[s.loc[match(a, wt), k] for wt in GRID] for a in labels])
        ax.imshow(
            z, cmap="YlGnBu" if k == "auc" else "YlGnBu_r", alpha=0.7, aspect="auto"
        )
        for (i, j), v in np.ndenumerate(z):
            ax.text(
                j,
                i,
                f"{v:.5f}" if k in ["auc", "brier"] else str(int(v)),
                ha="center",
                va="center",
                weight="bold" if j == 1 else "normal",
            )
        ax.set(
            xticks=range(5),
            xticklabels=GRID,
            yticks=range(5),
            yticklabels=labels,
            title=k.upper() + (" (higher better)" if k == "auc" else " (lower better)"),
            xlabel="Weight (%)",
        )
    fig.savefig(REPORT / "weights.png", dpi=160, bbox_inches="tight")
    d = pairs[(pairs.subset == "all") & (pairs.right == "C") & pairs.left.isin(MAIN)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    axes[0].bar(d.left, d.fixed, color="#00766e", label="Corrected")
    axes[0].bar(d.left, -d.harm, color="#c75437", label="New errors")
    axes[0].axhline(0, color="black", lw=0.6)
    axes[0].legend(
        frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.08)
    )
    axes[0].set_title("P0 changes vs C at 15%")
    q = pairs[
        (pairs.subset == "all") & pairs.left.isin(MAIN) & pairs.right.isin(["C", "F"])
    ]
    axes[1].errorbar(
        q.brier,
        range(len(q)),
        xerr=[q.brier - q.brier_lo, q.brier_hi - q.brier],
        fmt="o",
        color="#006b80",
        capsize=3,
    )
    axes[1].set(
        yticks=range(len(q)),
        yticklabels=q.left + " − " + q.right,
        title="Brier difference (95% CI)",
    )
    axes[1].invert_yaxis()
    axes[1].axvline(0, color="gray", lw=0.8)
    fig.savefig(REPORT / "contribution.png", dpi=160, bbox_inches="tight")


def examples(x, arms, traces):
    local = []
    anonymous = []
    ids = []
    for name in MAIN:
        a = arms[name]
        c = arms["C"]
        for label, mask in [
            ("fixed", (a.pred == x.y) & (c.pred != x.y)),
            ("harm", (a.pred != x.y) & (c.pred == x.y)),
        ]:
            # Median absolute shift for typical cases, ID breaks ties.
            ranked = abs(a.p - c.p)[mask].sort_values(kind="stable")
            if not len(ranked):
                anonymous.append(dict(arm=name, kind=label, count=0))
                continue
            i = int(ranked.index[(len(ranked) - 1) // 2])
            r = traces[name, True].loc[i]
            final = (
                "handoff"
                if r.handoff
                else ("right" if r.positive == x.y[i] else "wrong")
            )
            anonymous.append(
                dict(
                    arm=name,
                    kind=label,
                    count=len(ranked),
                    direction="up" if a.pred[i] else "down",
                    p1=bool(r.p1),
                    p2=bool(r.p2),
                    final=final,
                )
            )
            local.append(
                dict(
                    arm=name,
                    kind=label,
                    id=i,
                    y=int(x.y[i]),
                    C=c.p[i],
                    joint=a.p[i],
                    cut=x.t_hard[i],
                    signal=x[name][i],
                    V=x.V[i],
                    card=x.card[i],
                    final=r.final,
                    final_cut=r.cut,
                    handoff=bool(r.handoff),
                )
            )
            if name == "M4":
                ids.append(i)
    save("cases", anonymous)
    pd.DataFrame(local).to_csv(RUN / "cases.csv", index=False)
    (RUN / "examples.json").write_text(json.dumps(ids))


def audit_notes(x, arms, traces):
    logs = []
    for i, r in x.iterrows():
        for name in MAIN:
            d1, d2 = r[name + "0"], r[name + "1"]
            conflicts = []
            if d1 * d2 < 0:
                conflicts.append("正反方向相反")
            if d1 * d2 == 0:
                conflicts.append("至少一个方向平局")
            if (r[name] >= r.t_hard) != (r.V >= r.t_hard):
                conflicts.append("联合信号和视觉信号在阈值两侧")
            if arms[name].pred[i] != arms["C"].pred[i]:
                conflicts.append("相对纯视觉融合跨界")
            if not r.good:
                conflicts.append("低参考质量")
            text = f"参考 {r.card if name != 'M1' else '未输入知识卡'}，联合信号 {r[name]:.3f}，相对 C 的初评变化 {arms[name].p[i] - arms['C'].p[i]:+.4f}。"
            logs.append(dict(id=i, arm=name, conflicts=conflicts, summary=text))
    (RUN / "conflicts.json").write_text(json.dumps(logs, ensure_ascii=False))


if __name__ == "__main__":
    x = signals()
    arms, traces, requests, grid = replay(x)
    examples(x, arms, traces)
    audit_notes(x, arms, traces)
    tables(x, arms, traces, requests, grid)
