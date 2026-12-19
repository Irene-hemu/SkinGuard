"""Frozen paired P0 replay. Only the local CLI opts into the experimental branch."""

import json
from itertools import product
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from scripts.v6_p0_prepare import RUN, REPORT, sha
from scripts.v6_strict import gray

GRID = (0, 10, 15, 20)
NAMES = {
    (0, 0): "B",
    (15, 0): "C",
    (0, 15): "D",
    (15, 10): "E",
    (15, 15): "F",
    (15, 20): "G",
}
PAIRS = ["CB", "DB", "FC", "FD", "FB", "FA", "FE", "GF"]


def collect():
    manifest = json.loads((REPORT / "manifest.json").read_text())
    for path, h in manifest["hashes"].items():
        assert sha(RUN.parent.parent / path) == h
    data = pd.read_csv(RUN / "frozen.csv", float_precision="round_trip").set_index("id")
    rows = json.loads((RUN / "inputs.json").read_text())
    banks = json.loads((RUN / "banks.json").read_text())
    cost = []
    keys = set()
    for r in rows:
        bank = banks[r["fold"]]
        assert r["id"] in bank[r["role"]] and set(r["refs"]) <= set(bank["F"])
        for k in "VL":
            ds = []
            for rev in (0, 1):
                receipt = json.loads(
                    (
                        RUN / "receipts" / f"{r['fold']}_{r['id']}_{k}{rev}.json"
                    ).read_text()
                )
                assert receipt["key"] not in keys
                keys.add(receipt["key"])
                cost.append(
                    dict(
                        role=r["role"],
                        fold=r["fold"],
                        module=k,
                        seconds=receipt["seconds"],
                        requests=1 + receipt["retry"],
                        retry=receipt["retry"],
                        failed=int(bool(receipt["error"])),
                        pilot_hits=int(r["pilot"]),
                    )
                )
                if not receipt["error"]:
                    assert receipt["d"] == (receipt["a"] - receipt["b"]) * (
                        1 if rev else -1
                    )
                r[k + str(rev)] = receipt["d"]
                ds.append(receipt["d"])
            r["z" + k] = np.mean(ds) if None not in ds else np.nan
    assert len(keys) == 4204
    pd.DataFrame(cost).groupby(["module", "role", "fold"]).sum().to_csv(
        REPORT / "cost.csv"
    )
    a = pd.DataFrame(rows).set_index("id")
    stats = []
    for fold, bank in enumerate(banks):
        assert sum(map(len, bank.values())) == len(set(sum(bank.values(), []))) == 651
        u = a[a.fold == fold]
        c = u[u.role == "C"]
        e = u[u.role == "E"]
        assert (
            len(c) == 80
            and set(c.index) == set(bank["C"])
            and set(e.index) == set(bank["E"])
        )
        for k in "VL":
            z = "z" + k
            ok = c[z].dropna()
            model = LogisticRegression(C=1).fit(
                ok.to_numpy()[:, None], data.loc[ok.index, "y"]
            )
            slope = model.coef_[0, 0]
            intercept = model.intercept_[0]
            a.loc[(a.fold == fold) & (a.role == "E"), k] = expit(
                slope * e[z] + intercept
            ).values
            stats.append(
                dict(module=k, fold=fold, n=len(ok), slope=slope, intercept=intercept)
            )
    pd.DataFrame(stats).to_csv(REPORT / "calibration.csv", index=False)
    a = a[a.role == "E"].sort_index()
    assert a.index.equals(data.index) and a.fold.equals(data.fold)
    stats = []
    for k in "VL":
        u = a.dropna(subset=[k])
        assert len(u) > 0
        z = u["z" + k]
        stats.append(
            dict(
                module=k,
                valid=len(u),
                agreement=((u[k + "0"] > 0) == (u[k + "1"] > 0)).mean(),
                sd=z.std(),
                q05=z.quantile(0.05),
                median=z.median(),
                q95=z.quantile(0.95),
                saturated=(abs(z) >= np.log(99)).mean(),
                p_sd=u[k].std(),
            )
        )
    pd.DataFrame(stats).to_csv(REPORT / "signals.csv", index=False)
    return data.join(a[["B", "Q", "offset", "V", "L", "V0", "V1", "L0", "L1"]])


def fuse(b, q, v, lang, wv, wl):
    for x in (b, q, v, lang):
        if not np.all((np.isnan(x)) | ((x >= 0) & (x <= 1))):
            raise ValueError("range")
    if not np.all(np.isfinite(b)) or not np.all(np.isfinite(q)):
        raise ValueError("missing base")
    return (
        (0.95 - wv - wl) * b
        + 0.05 * q
        + wv * np.where(np.isnan(v), b, v)
        + wl * np.where(np.isnan(lang), b, lang)
    )


def decide(x, v=0, lang=0, enabled=False, old_weight=0.02):
    s = fuse(
        x.B, x.Q, x.V, x.L, v / 100 if enabled else 0, lang / 100 if enabled else 0
    )
    p = expit(logit(s) - x.offset)
    if not enabled:
        alt = (0.95 - old_weight) * x.B + 0.05 * x.Q + old_weight * x.old / 100
        candidate = expit(logit(alt) - x.offset)
        admit = (
            (x.old != 50)
            & (x.quality >= 0.4)
            & ((candidate >= x.t_hard) == (p >= x.t_hard))
            & (gray(candidate) == gray(p))
        )
        return s.where(~admit, alt), p.where(~admit, candidate), admit
    return s, p, False


def route(p, base, t, extra):
    cross = (p >= t) != (base >= t)
    return cross, gray(p) | (extra & cross)


def replay(x):
    base = x.p_hard
    t = x.t_hard
    old = []
    for w in [2, 10, 15, 20]:
        _, p, admit = decide(x, old_weight=w / 100)
        old.append(
            dict(
                weight=w,
                neutral=(x.old == 50).sum(),
                accepted=admit.sum(),
                changed=((p >= t) != (base >= t)).sum(),
                brier=((p - x.y) ** 2).mean(),
            )
        )
    pd.DataFrame(old).to_csv(REPORT / "old.csv", index=False)
    tab = []
    traces = []
    for v, lang in [(-1, -1), *product(GRID, repeat=2)]:
        name = NAMES.get((v, lang), "A" if v < 0 else f"V{v}L{lang}")
        s, p, accepted = decide(x, v, lang, enabled=name != "A")
        if name == "B":
            np.testing.assert_allclose(p, base, atol=1e-13, rtol=0)
        if name == "A":
            assert p.equals(decide(x, 15, 15)[1])
            assert ((p >= t) == (base >= t)).all() and (gray(p) == gray(base)).all()
        a = x[["fold", "y", "B", "Q", "V", "L", "offset", "t_hard"]].copy()
        a["arm"] = name
        a["wv"] = max(0, v) * x.V.notna()
        a["wl"] = lang * x.L.notna() if name != "A" else accepted * 2
        a["wb"] = 95 - a.wv - a.wl
        a["fallback"] = np.select(
            [
                (v > 0) & x.V.isna() & (lang > 0) & x.L.isna(),
                (v > 0) & x.V.isna(),
                (lang > 0) & x.L.isna(),
            ],
            ["both", "V", "L"],
            "",
        )
        assert (a.wb >= 0).all() and p.between(0, 1).all()
        a["raw"], a["p"], a["pred"] = s, p, p >= t
        tab.append(a)
        for extra in [False, True]:
            cross, p1 = route(p, base, t, extra and name != "A")
            p2 = p1 & gray(x.p_replace)
            hand = p2 & gray(x.p_external)
            final = p.where(~p1, x.p_replace).where(~p2, x.p_external)
            cut = t.where(~p1, x.t_replace).where(~p2, x.t_external)
            traces.append(
                pd.DataFrame(
                    dict(
                        arm=name,
                        fold=x.fold,
                        extra=extra,
                        cross=cross,
                        p1=p1,
                        p2=p2,
                        handoff=hand,
                        final=final,
                        cut=cut,
                        positive=final >= cut,
                        added=p1 & ~gray(p),
                        requests=2 * int(v > 0) + 2 * int(lang != 0)
                        if name != "A"
                        else 1,
                    )
                )
            )
    pred = pd.concat(tab).reset_index()
    trace = pd.concat(traces).reset_index()
    assert len(pred) == 11067 and not pred.duplicated(["id", "arm"]).any()
    assert len(trace) == 22134 and not trace.duplicated(["id", "arm", "extra"]).any()
    pred.to_csv(RUN / "predictions.csv", index=False)
    trace.to_csv(RUN / "trace.csv", index=False)
    return pred, trace
