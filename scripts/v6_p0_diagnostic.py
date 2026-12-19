"""Exploratory prevalence substitution and paired effect of crossing alone."""

import json
import pandas as pd
from scipy.special import expit, logit
from scripts.v6_p0_stats import RUN, REPORT, metrics, weights, transitions, summary


def diagnose(x, pred, trace):
    banks = json.loads((RUN / "banks.json").read_text())
    prior = x.fold.map({f: x.loc[b["C"], "y"].mean() for f, b in enumerate(banks)})
    w = weights(x.fold.values)
    y = x.y.to_numpy(bool)
    rows = []
    for name in "CDF":
        a = pred[pred.arm == name].set_index("id")
        for k in "VL":
            if (name, k) in [("C", "L"), ("D", "V")]:
                continue
            p = expit(logit(a.raw + 0.15 * (prior - a[k])) - a.offset)
            base = metrics(y, p, p >= a.t_hard, w)
            real = metrics(y, a.p, a.pred, w)
            row = dict(arm=name, module=k)
            for field in real:
                summary(row, field, real[field] - base[field])
            for field, v in transitions(
                y, a.pred.values, (p >= a.t_hard).values
            ).items():
                summary(row, field, w @ v.astype(int))
            rows.append(row)
    pd.DataFrame(rows).to_csv(
        REPORT / "prevalence.csv", index=False, float_format="%.10g"
    )
    rows = []
    for name, g in trace.groupby("arm"):
        a = g[g.extra].set_index("id")
        b = g[~g.extra].set_index("id")
        both = ~a.handoff & ~b.handoff
        row = dict(arm=name, common=both.sum())
        for field in ["p1", "p2", "handoff"]:
            summary(
                row, field, w @ (a[field].astype(int) - b[field].astype(int)).values
            )
        for field, v in transitions(y, a.positive.values, b.positive.values).items():
            summary(row, field, w @ (v * both.values).astype(int))
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        REPORT / "crossing.csv", index=False, float_format="%.10g"
    )
