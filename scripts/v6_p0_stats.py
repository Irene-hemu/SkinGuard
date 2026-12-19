"""Paired strata bootstrap on fixed predictions. Tied scores share a block."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scripts.v6_p0_replay import REPORT, RUN, PAIRS, GRID, NAMES, replay, collect, gray


def weights(folds):
    rng = np.random.default_rng(42)
    out = np.ones((5001, len(folds)), dtype=np.int16)
    for f in np.unique(folds):
        i = np.flatnonzero(folds == f)
        out[1:, i] = rng.multinomial(len(i), np.ones(len(i)) / len(i), size=5000)
    return out


def metrics(y, p, pred, w):
    y = np.asarray(y, int)
    pred = np.asarray(pred, int)
    p = np.asarray(p)
    idx = np.argsort(-p)
    cuts = np.r_[np.flatnonzero(np.diff(p[idx])), len(p) - 1]
    pos = w @ y
    neg = w @ (1 - y)
    tp = w @ (pred * y)
    fp = w @ (pred * (1 - y))
    auc = []
    ap = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for block in np.array_split(w, max(1, len(w) // 250)):
            mass = block[:, idx]
            a = np.cumsum(mass * y[idx], axis=1)[:, cuts]
            b = np.cumsum(mass, axis=1)[:, cuts] - a
            da = np.diff(a, axis=1, prepend=0)
            db = np.diff(b, axis=1, prepend=0)
            auc.extend(((a - da * 0.5) * db).sum(1) / (a[:, -1] * b[:, -1]))
            ap.extend(
                np.where(
                    b[:, -1] > 0,
                    (np.nan_to_num(a / (a + b)) * da).sum(1) / a[:, -1],
                    np.nan,
                )
            )
        return dict(
            auc=np.array(auc),
            auprc=np.array(ap),
            brier=w @ ((p - y) ** 2) / w.sum(1),
            sens=tp / pos,
            spec=1 - fp / neg,
            tp=tp,
            fp=fp,
            tn=neg - fp,
            fn=pos - tp,
        )


def summary(row, k, x):
    valid = x[1:][np.isfinite(x[1:])]
    row[k] = x[0]
    if len(x) > 1:
        row[k + "_n"] = len(valid)
        row[k + "_lo"], row[k + "_hi"] = (
            np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
        )


def transitions(y, a, b):
    fixed = (a == y) & (b != y)
    harm = (a != y) & (b == y)
    return dict(
        fixed=fixed,
        harm=harm,
        net=fixed.astype(int) - harm.astype(int),
        both_right=(a == y) & (b == y),
        both_wrong=(a != y) & (b != y),
        fn_tp=fixed & y,
        fp_tn=fixed & ~y,
        tp_fn=harm & y,
        tn_fp=harm & ~y,
    )


def analyze(x, pred, trace):
    arms = {k: a.set_index("id") for k, a in pred.groupby("arm")}
    routes = {
        (k, h): a.set_index("id") for (k, h), a in trace.groupby(["arm", "extra"])
    }
    assert all(a.index.equals(x.index) for a in [*arms.values(), *routes.values()])
    scores = []
    paired = []
    routing = []
    last = []
    cases = []
    subsets = {
        "all": x.index,
        "gray": x.index[gray(x.p_hard)],
        "valid": x.dropna(subset=["V", "L"]).index,
    }
    subsets.update({str(i): a.index for i, a in x.groupby("fold")})
    for subset, ids in subsets.items():
        if not len(ids):
            continue
        y = x.loc[ids, "y"].to_numpy(bool)
        w = weights(x.loc[ids, "fold"].values)
        stats = {}
        for k, a in arms.items():
            a = a.loc[ids]
            row = dict(arm=k, subset=subset, n=len(ids))
            for field in ["p", "raw"]:
                m = metrics(
                    y,
                    a[field],
                    a[field] >= a.t_hard,
                    w if field == "p" and k in "ABCDEFG" else w[:1],
                )
                row.update(
                    {
                        ("" if field == "p" else "raw_") + key: v[0]
                        for key, v in m.items()
                    }
                )
                if field == "p":
                    stats[k] = m
            scores.append(row)
            for h in (False, True):
                r = routes[k, h].loc[ids]
                auto = ~r.handoff
                br = routes["B", h].loc[ids]
                correct = r.positive == y
                changed = (a.pred == y) & (arms["B"].loc[ids].pred != y)
                routing.append(
                    dict(
                        arm=k,
                        subset=subset,
                        extra=h,
                        n=len(ids),
                        cross=r.cross.sum(),
                        up=(r.cross & a.pred).sum(),
                        down=(r.cross & ~a.pred).sum(),
                        p1=r.p1.sum(),
                        p2=r.p2.sum(),
                        added=r.added.sum(),
                        new=(r.p1 & ~br.p1).sum(),
                        cancel=(~r.p1 & br.p1).sum(),
                        handoff=r.handoff.sum(),
                        coverage=auto.mean(),
                        auto_correct=(auto & correct).sum(),
                        auto_fn=(auto & y & ~correct).sum(),
                        auto_fp=(auto & ~y & ~correct).sum(),
                        retained=(changed & correct & auto).sum(),
                        lost=(changed & ~correct & auto).sum(),
                        unknown=(changed & ~auto).sum(),
                        requests=r.requests.sum(),
                        final_cross_vs_gray=(
                            r.positive != routes[k, False].loc[ids].positive
                        ).sum(),
                    )
                )
        for pair in PAIRS:
            k, j = pair
            a, b = arms[k].loc[ids], arms[j].loc[ids]
            info = dict(pair=pair, subset=subset, n=len(ids))
            row = info.copy()
            for metric in stats[k]:
                summary(row, metric, stats[k][metric] - stats[j][metric])
            moves = transitions(y, a.pred.values, b.pred.values)
            for key, v in moves.items():
                summary(row, key, w @ v.astype(int))
            assert row["net"] == row["tp"] + row["tn"]
            summary(row, "mad", w @ abs(a.p - b.p).values / len(ids))
            paired.append(row)
            for h in [False, True]:
                r, s = routes[k, h].loc[ids], routes[j, h].loc[ids]
                both = (~r.handoff & ~s.handoff).values
                ok = (r.positive == y).values
                end = transitions(y, r.positive.values, s.positive.values)
                row = dict(
                    **info,
                    extra=h,
                    common=both.sum(),
                    retained=(moves["fixed"] & ok & ~r.handoff).sum(),
                    lost=(moves["fixed"] & ~ok & ~r.handoff).sum(),
                    unknown=(moves["fixed"] & r.handoff).sum(),
                )
                for field, v in end.items():
                    summary(row, field, w @ (v * both).astype(int))
                for field in ["p1", "p2", "handoff", "requests"]:
                    summary(
                        row,
                        field,
                        w @ (r[field].astype(int) - s[field].astype(int)).values,
                    )
                row["checks_per_net"] = (
                    (row["p1"] + row["p2"]) / row["net"] if row["net"] > 0 else np.nan
                )
                last.append(row)
                if h and subset == "all" and pair in ["CB", "DB", "FC", "FD"]:
                    for what in ["fixed", "harm"]:
                        sample = ids[moves[what]][:1]
                        if not len(sample):
                            cases.append(dict(pair=pair, kind=what, count=0))
                        for i in sample:
                            cases.append(
                                dict(
                                    pair=pair,
                                    kind=what,
                                    count=1,
                                    id=i,
                                    y=x.y[i],
                                    **a.loc[
                                        i, ["B", "Q", "V", "L", "t_hard", "p"]
                                    ].to_dict(),
                                    before=b.p[i],
                                    delta=a.p[i] - b.p[i],
                                    p1=r.p1[i],
                                    p2=r.p2[i],
                                    final=r.final[i],
                                    cut=r.cut[i],
                                    handoff=r.handoff[i],
                                )
                            )
    pd.DataFrame(cases).to_csv(RUN / "examples.csv", index=False)
    for name, rows in [
        ("metrics", scores),
        ("paired", paired),
        ("routing", routing),
        ("final", last),
    ]:
        pd.DataFrame(rows).to_csv(
            REPORT / (name + ".csv"), index=False, float_format="%.10g"
        )
    plots(pd.DataFrame(scores), pd.DataFrame(paired))


def plots(scores, pairs):
    s = scores[scores.subset == "all"].set_index("arm")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, key in zip(axes, ["brier", "fn", "fp"]):
        z = np.array(
            [
                [s.loc[NAMES.get((v, lang), f"V{v}L{lang}"), key] for v in GRID]
                for lang in GRID
            ]
        )
        ax.imshow(z, cmap="YlOrRd", alpha=0.65)
        for (i, j), value in np.ndenumerate(z):
            ax.text(
                j,
                i,
                f"{value:.5f}" if key == "brier" else str(int(value)),
                ha="center",
                va="center",
                weight="bold" if i == j == 2 else "normal",
            )
        ax.set(
            xticks=range(4),
            xticklabels=GRID,
            yticks=range(4),
            yticklabels=GRID,
            title=key.upper() + "  (lower is better)",
            xlabel="V (%)",
            ylabel="L (%)",
        )
    fig.savefig(REPORT / "weights.png", dpi=170, bbox_inches="tight")
    d = pairs[pairs.subset == "all"].set_index("pair").loc[PAIRS[:5]]
    ax = d[["fixed", "harm"]].plot.bar(
        rot=0, color=["teal", "coral"], title="P0 paired changes | 651 images"
    )
    ax.set_xticklabels([" − ".join(p) for p in d.index])
    ax.bar_label(ax.containers[0])
    ax.bar_label(ax.containers[1])
    ax.set_ylim(0, d[["fixed", "harm"]].max().max() * 1.25)
    ax.figure.savefig(REPORT / "contribution.png", dpi=170, bbox_inches="tight")


if __name__ == "__main__":
    x = collect()
    from scripts.v6_p0_diagnostic import diagnose

    pred, trace = replay(x)
    analyze(x, pred, trace)
    diagnose(x, pred, trace)
