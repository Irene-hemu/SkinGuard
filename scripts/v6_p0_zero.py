"""Pure B/Q/V control from V receipts alone, then paired comparison with L=15%."""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scripts.v6_p0_prepare import RUN
from pathlib import Path
from scripts.v6_p0_stats import weights, summary, transitions, metrics, gray
from scipy.special import expit, logit


def visual_only(x):
    items = json.loads((RUN / "inputs.json").read_text())
    out = []
    for f in range(5):
        rows = []
        for r in items:
            if r["fold"] != f:
                continue
            diff = []
            for rev in (0, 1):
                receipt = json.loads(
                    (RUN / "receipts" / f"{f}_{r['id']}_V{rev}.json").read_text()
                )
                assert receipt["error"] is None
                diff.append((receipt["b"] - receipt["a"]) * (1 - 2 * rev))
            rows.append(
                dict(
                    id=r["id"],
                    B=r["B"],
                    Q=r["Q"],
                    z=np.mean(diff),
                    offset=r["offset"],
                    test=r["role"] == "E",
                )
            )
        df = pd.DataFrame(rows).set_index("id")
        c = df[~df.test]
        e = df[df.test].copy()
        assert len(c) == 80 and set(c.index).isdisjoint(e.index)
        m = LogisticRegression(C=1).fit(c[["z"]], x.loc[c.index, "y"])
        e["V"] = m.predict_proba(e[["z"]])[:, 1]
        out.append(e)
    a = pd.concat(out).sort_index()
    assert a.index.equals(x.index)
    return a


def ablate():
    x = pd.read_csv(RUN / "frozen.csv", float_precision="round_trip").set_index("id")
    pure = visual_only(x)
    p = pd.read_csv(RUN / "predictions.csv", float_precision="round_trip")
    r = pd.read_csv(RUN / "trace.csv", float_precision="round_trip")
    out = []
    for v, old, new in [
        (0, "D", "B"),
        (10, "V10L15", "V10L0"),
        (15, "F", "C"),
        (20, "V20L15", "V20L0"),
    ]:
        a = p[p.arm == new].set_index("id")
        b = p[p.arm == old].set_index("id")
        # Only frozen B/Q/V, no L or text-dependent logic.
        free = expit(
            logit((95 - v) / 100 * pure.B + 0.05 * pure.Q + v / 100 * pure.V)
            - pure.offset
        )
        np.testing.assert_allclose(free, a.p, atol=1e-14, rtol=0)
        assert ((free >= x.t_hard) == a.pred).all()
        for extra in [False, True]:
            z = r[(r.arm == new) & (r.extra == extra)].set_index("id")
            u = r[(r.arm == old) & (r.extra == extra)].set_index("id")
            p1 = gray(free) | (extra & ((free >= x.t_hard) != (x.p_hard >= x.t_hard)))
            p2 = p1 & gray(x.p_replace)
            last = free.where(~p1, x.p_replace).where(~p2, x.p_external)
            assert (p1 == z.p1).all() and (p2 == z.p2).all()
            np.testing.assert_allclose(last, z.final, atol=1e-14, rtol=0)
            assert (z.requests == 2 * int(v > 0)).all()
            for fold in ["all", *range(5)]:
                ids = x.index if fold == "all" else x.index[x.fold == fold]
                y = x.y.loc[ids].values.astype(bool)
                w = weights(x.fold.loc[ids].values)
                row = dict(V=v, subset=fold, extra=extra, n=len(ids), new=new, old=old)

                def compare(s, t, field):
                    summary(
                        row,
                        field,
                        w @ (s.loc[ids].astype(int) - t.loc[ids].astype(int)).values,
                    )

                m1 = metrics(y, free.loc[ids], a.pred.loc[ids], w)
                m0 = metrics(y, b.p.loc[ids], b.pred.loc[ids], w)
                for k in m1:
                    summary(row, k, m1[k] - m0[k])
                for k in ["requests", "p1", "p2", "handoff"]:
                    compare(z[k], u[k], k)
                both = (~z.handoff & ~u.handoff).loc[ids].values
                row["common"] = both.sum()
                for prefix, s, t, mask in [
                    ("", a.pred, b.pred, True),
                    ("end_", z.positive, u.positive, both),
                ]:
                    for k, val in transitions(
                        y, s.loc[ids].values, t.loc[ids].values
                    ).items():
                        summary(row, prefix + k, w @ (val * mask).astype(int))
                out.append(row)
    pd.DataFrame(out).to_csv(
        (
            Path("reports/v6_p0_9b/reference_zero_llm.csv")
            if RUN.name == "v6_p0"
            else Path("reports") / RUN.name / "zero_llm.csv"
        ),
        index=False,
        float_format="%.10g",
    )
    print("L-free independent formula and paths verified for all V levels")


if __name__ == "__main__":
    ablate()
