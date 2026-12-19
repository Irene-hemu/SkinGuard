"""Recover baseline and joint signals, with disjoint calibration and threshold data."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from v6_mm_input import (
    BASE,
    REPORT,
    RUN,
    ARMS,
    GRID,
    card,
    cards,
    message,
    key,
    digest,
    sha,
)
from scripts.v6_p0_replay import gray, route


def save(name, records):
    pd.DataFrame(records).to_csv(
        REPORT / (name + ".csv"), index=False, float_format="%.10g"
    )


def read_base():
    manifest = json.loads((REPORT / "manifest.json").read_text())
    for path, h in manifest["input_sha"].items():
        assert sha(path) == h
    rows = json.loads((RUN / "inputs.json").read_text())
    assert digest(rows) == manifest["fingerprint"]
    banks = json.loads((BASE / "banks.json").read_text())
    x = pd.read_csv(BASE / "frozen.csv", float_precision="round_trip").set_index("id")
    return x, rows, banks


def signals():
    x, rows, banks = read_base()
    library = cards()
    costs = []
    values = []
    seen = set()
    for r in rows:
        f, i = r["fold"], r["id"]
        assert i in banks[f][r["role"]] and set(r["refs"]) <= set(banks[f]["F"])
        row = dict(
            fold=f,
            id=i,
            role=r["role"],
            B=r["B"],
            Q=r["Q"],
            offset=r["offset"],
            card=card(r),
            card_changed=r["shuffled_card"] != card(r),
            obs_changed=r["shuffled_obs"] != r["obs"],
        )
        for name in ["V", "L", *ARMS]:
            ds = []
            for rev in (0, 1):
                if name in ["V", "L"]:
                    receipt = json.loads(
                        (BASE / "receipts" / f"{f}_{i}_{name}{rev}.json").read_text()
                    )
                    assert not receipt["error"]
                else:
                    k = key(r, message(r, name, rev, library))
                    receipt = json.loads((RUN / "cache" / (k + ".json")).read_text())
                    assert receipt["key"] == k and receipt["rev"] == rev
                    row[name + "top" + str(rev)] = receipt["top"]
                    costs.append(
                        dict(
                            module=name,
                            role=r["role"],
                            fold=f,
                            logical=1,
                            computed=int(k not in seen),
                            cache=int(k in seen),
                            seconds=receipt["seconds"] if k not in seen else 0,
                            standalone_seconds=receipt["seconds"],
                            tokens=receipt["tokens"],
                            nonletter=int(receipt["top"] not in [32, 33]),
                        )
                    )
                    seen.add(k)
                assert receipt["d"] == (receipt["a"] - receipt["b"]) * (
                    1 if rev else -1
                )
                ds.append(receipt["d"])
                row[name + str(rev)] = receipt["d"]
            row["z" + name] = np.mean(ds)
        values.append(row)
    assert len(seen) == json.loads((REPORT / "manifest.json").read_text())["directions"]
    pd.DataFrame(costs).groupby(["module", "role", "fold"]).sum().to_csv(
        REPORT / "cost.csv"
    )
    data = pd.DataFrame(values)
    assert not data.duplicated(["id", "fold"]).any()
    data.to_csv(RUN / "signals.csv", index=False)
    calibrations = []
    diagnostics = []
    result = []
    for f, bank in enumerate(banks):
        part = data[data.fold == f].set_index("id")
        c = part[part.role == "C"]
        e = part[part.role == "E"].copy()
        assert (
            set(c.index) == set(bank["C"])
            and len(c) == 80
            and set(e.index) == set(bank["E"])
        )
        assert set(c.index).isdisjoint(e.index)
        y = x.loc[c.index, "y"].values
        e["K"] = y.mean()
        for name in ["V", "L", *ARMS]:
            z = "z" + name
            fit = LogisticRegression(C=1).fit(c[[z]].values, y)
            a, b = fit.coef_[0, 0], fit.intercept_[0]
            e[name] = expit(a * e[z] + b)
            if name == "M3":
                for k in ["SO", "SK"]:
                    e[k + "fixed"] = expit(a * e["z" + k] + b)
            calibrations.append(
                dict(
                    module=name,
                    fold=f,
                    n=len(c),
                    prior=y.mean(),
                    slope=a,
                    intercept=b,
                    train_z_sd=c[z].std(),
                    test_sd=e[name].std(),
                )
            )
        result.append(e)
    z = pd.concat(result).sort_index()
    assert z.index.equals(x.index) and z.fold.equals(x.fold)
    assert (z.loc[~z.card_changed, "zSK"] == z.loc[~z.card_changed, "zM3"]).all()
    for f, u in [("all", z), *z.groupby("fold")]:
        for k in ["V", "L", *ARMS]:
            a, b = u[k + "0"], u[k + "1"]
            raw = u["z" + k]
            diagnostics.append(
                dict(
                    module=k,
                    fold=f,
                    n=len(u),
                    mean=raw.mean(),
                    sd=raw.std(),
                    q05=raw.quantile(0.05),
                    median=raw.median(),
                    q95=raw.quantile(0.95),
                    unique=raw.nunique(),
                    letter_B_bias=((a - b) / 2).mean(),
                    topB_forward=(u[k + "top0"] == 33).mean() if k in ARMS else np.nan,
                    topB_reverse=(u[k + "top1"] == 33).mean() if k in ARMS else np.nan,
                    agreement=((a > 0) == (b > 0)).mean(),
                    strict_agree=(a * b > 0).mean(),
                    tie=((a == 0) | (b == 0)).sum(),
                    saturated=(raw.abs() >= np.log(99)).mean(),
                    cal_mean=u[k].mean(),
                    cal_sd=u[k].std(),
                    distance_prior=(u[k] - u.K).abs().mean(),
                    raw_auc=roc_auc_score(x.loc[u.index, "y"], raw),
                    cal_auc=roc_auc_score(x.loc[u.index, "y"], u[k]),
                    raw_mad_V=(raw - u.zV).abs().mean(),
                )
            )
    save("calibration", calibrations)
    save("signals", diagnostics)
    save(
        "shuffle",
        [
            dict(
                fold=f,
                role=role,
                n=len(u),
                G02=sum(u.card == "G02"),
                changed_cards=u.card_changed.sum(),
                changed_observations=u.obs_changed.sum(),
                changed_SO_score=(u.zSO != u.zM3).sum(),
                changed_SK_score=(u.zSK != u.zM3).sum(),
            )
            for (f, role), u in data.groupby(["fold", "role"])
        ],
    )
    z.to_csv(RUN / "calibrated.csv")
    return x.join(z.drop(columns=["fold"]))


def paths(x, p, extra):
    cross, p1 = route(p, x.p_hard, x.t_hard, extra)
    p2 = p1 & gray(x.p_replace)
    hand = p2 & gray(x.p_external)
    final = p.where(~p1, x.p_replace).where(~p2, x.p_external)
    cut = x.t_hard.where(~p1, x.t_replace).where(~p2, x.t_external)
    return pd.DataFrame(
        dict(
            fold=x.fold,
            p=p,
            pred=p >= x.t_hard,
            cross=cross,
            p1=p1,
            p2=p2,
            handoff=hand,
            final=final,
            cut=cut,
            positive=final >= cut,
            added=p1 & ~gray(p),
        )
    )


def replay(x):
    original = pd.read_csv(BASE / "predictions.csv", float_precision="round_trip")
    hist = pd.read_csv(BASE / "trace.csv", float_precision="round_trip")
    arms = {}
    traces = {}
    requests = {}
    grid = {"B": ("V", 0), "F": ("V", 15)}
    for k in ["V", *ARMS, "K", "SOfixed", "SKfixed"]:
        for w in GRID if not k.endswith("fixed") else [15]:
            name = "C" if k == "V" else k
            grid[name if w == 15 else f"{name}_{w}"] = (k, w)
    for name, (k, w) in grid.items():
        extra = 0.15 if name == "F" else 0
        s = (0.95 - w / 100 - extra) * x.B + 0.05 * x.Q
        if w:
            s = s + w / 100 * x[k]
        if name == "F":
            s = s + extra * x.L
        p = expit(logit(s) - x.offset)
        assert s.between(0, 1).all() and p.between(0, 1).all()
        arms[name] = pd.DataFrame(dict(fold=x.fold, p=p, pred=p >= x.t_hard, raw=s))
        requests[name] = 4 if name == "F" else (0 if name == "B" or k == "K" else 2)
        if name in ["B", "C", "F"]:
            gold = original[original.arm == name].set_index("id")
            assert gold.index.equals(x.index)
            for col in ["V", "L", "p"]:
                np.testing.assert_allclose(
                    gold[col], p if col == "p" else x[col], atol=1e-14, rtol=0
                )
        for enabled in [True, False]:
            t = paths(x, p, enabled)
            traces[name, enabled] = t
            if name in ["B", "C", "F"]:
                old = hist[(hist.arm == name) & (hist.extra == enabled)].set_index("id")
                for field in ["cross", "p1", "p2", "handoff", "positive", "added"]:
                    assert old[field].equals(t[field])
                np.testing.assert_allclose(old.final, t.final, atol=1e-14, rtol=0)
    pd.concat(arms, names=["arm", "id"]).to_csv(RUN / "predictions.csv")
    pd.concat(traces, names=["arm", "extra", "id"]).to_csv(RUN / "trace.csv")
    return arms, traces, requests, grid
