"""Audit frozen inputs, calibration separation, predictions, paths and aggregate tables."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from v6_mm_input import (
    ARMS,
    BASE,
    RUN,
    REPORT,
    REV,
    cards,
    card,
    message,
    key,
    sha,
)
from v6_mm_data import read_base


def inputs():
    x, items, banks = read_base()
    original = json.loads((BASE / "inputs.json").read_text())
    library = cards()
    identity = {}
    cfg = json.loads((REPORT / "manifest.json").read_text())
    assert cfg["code"] == sha(Path(__file__).with_name("v6_mm_input.py"))
    assert cfg["model"].endswith(REV)
    for i, r in enumerate(items):
        f = r["fold"]
        for field in ["obs", "card"]:
            src = r[field + "_from"]
            assert src != r["id"] and src in banks[f][r["role"]]
        assert r["obs"] == next(z["obs"] for z in items if z["id"] == r["id"])
        assert [x.loc[j, "y"] for j in r["refs"]] == [1, 0, 1, 0]
        assert r["refs"] == original[i]["refs"]
        for arm in ARMS:
            for direction in range(2):
                m = message(r, arm, direction, library)
                text = m[0]["content"][-1]["text"]
                assert ("平均红绿差" in text) == (arm != "M2")
                assert ("知识卡G" in text) == (arm != "M1")
                assert ("模型分歧" in text) == (arm == "M4")
                assert not any(
                    w in text
                    for w in [
                        "恶性预测",
                        "皮肤分组",
                        "fold",
                        "DDI",
                        "阳性率",
                        "概率",
                        "ResNet",
                        "ViT",
                        "标签",
                    ]
                )
                if arm != "M1":
                    expected = (
                        r["shuffled_card"]
                        if arm == "SK"
                        else ("G02" if r["obs"]["red"] > 40 else "G01")
                    )
                    assert (
                        library[expected]["compare"] in text
                        and library[expected]["question"] in text
                    )
                if arm != "M2":
                    obs = r["shuffled_obs"] if arm == "SO" else r["obs"]
                    assert f"平均红绿差{obs['red']}，" in text
                k = key(r, m)
                identity[k] = (r["fold"], r["id"])
    assert len(identity) == cfg["directions"]
    for fold in range(5):
        for role in "CE":
            sub = [r for r in items if r["fold"] == fold and r["role"] == role]
            lookup = {r["id"]: r for r in sub}
            assert set(lookup) == set(banks[fold][role])
            for r in sub:
                assert r["shuffled_obs"] == lookup[r["obs_from"]]["obs"]
                assert r["shuffled_card"] == card(lookup[r["card_from"]])
            for k in ["obs_from", "card_from"]:
                assert len({r[k] for r in sub}) == len(sub)
    return x, banks


def audit():
    x, banks = inputs()
    raw = pd.read_csv(RUN / "signals.csv", float_precision="round_trip")
    scored = pd.read_csv(
        RUN / "calibrated.csv", float_precision="round_trip"
    ).set_index("id")
    for f, b in enumerate(banks):
        part = raw[raw.fold == f].set_index("id")
        assert set(part.index) == set(b["C"] + b["E"]) and set(b["C"]).isdisjoint(
            b["E"]
        )
        c, e = b["C"], b["E"]
        for arm in ["V", "L", *ARMS]:
            z = (part[arm + "0"] + part[arm + "1"]) / 2
            model = LogisticRegression(C=1).fit(z.loc[c].values[:, None], x.loc[c, "y"])
            p = model.predict_proba(z.loc[e].values[:, None])[:, 1]
            np.testing.assert_allclose(p, scored.loc[e, arm], atol=1e-13, rtol=0)
        np.testing.assert_allclose(scored.loc[e, "K"], x.loc[c, "y"].mean())
    pred = pd.read_csv(RUN / "predictions.csv", float_precision="round_trip")
    trace = pd.read_csv(RUN / "trace.csv", float_precision="round_trip")
    assert len(pred) == 44 * 651 and len(trace) == 2 * len(pred)
    assert (
        not pred.duplicated(["id", "arm"]).any()
        and not trace.duplicated(["id", "arm", "extra"]).any()
    )
    table = pd.read_csv(REPORT / "metrics.csv")
    assert len(table) == 44 * 8
    for arm, u in pred.groupby("arm"):
        a = u.set_index("id")
        assert a.index.equals(x.index)
        name, _, wt = arm.partition("_")
        weight = int(wt or 15)
        if arm == "B":
            s = 0.95 * scored.B + 0.05 * scored.Q
        elif arm == "F":
            s = 0.65 * scored.B + 0.05 * scored.Q + 0.15 * scored.V + 0.15 * scored.L
        else:
            s = (
                (95 - weight) * scored.B
                + 5 * scored.Q
                + weight * scored["V" if name == "C" else name]
            ) / 100
        independent = expit(logit(s) - scored.offset)
        np.testing.assert_allclose(a.p, independent, atol=1e-13, rtol=0)
        assert (a.pred == (independent >= x.t_hard)).all()
        for extra in [True, False]:
            t = trace[(trace.arm == arm) & (trace.extra == extra)].set_index("id")
            assert t.p.equals(a.p)
            need = independent.between(0.35, 0.65) | (
                extra & ((x.p_hard >= x.t_hard) != a.pred)
            )
            second = need & x.p_replace.between(0.35, 0.65)
            assert (t.p1 == need).all() and (t.p2 == second).all()
            assert (t.handoff == (second & x.p_external.between(0.35, 0.65))).all()
            np.testing.assert_allclose(
                t.final,
                np.select(
                    [second, need], [x.p_external, x.p_replace], default=independent
                ),
                atol=1e-13,
                rtol=0,
            )
            assert (
                t.positive
                == (
                    t.final
                    >= np.select(
                        [second, need], [x.t_external, x.t_replace], default=x.t_hard
                    )
                )
            ).all()
        for _, row in table[table.arm == arm].iterrows():
            sub = row["subset"]
            ids = {
                "all": x.index,
                "gray": x.index[x.p_hard.between(0.35, 0.65)],
                "card_changed": x.index[scored.card_changed],
            }.get(sub)
            if ids is None:
                ids = x.index[x.fold == int(sub)]
            y = x.y.loc[ids]
            p = a.p.loc[ids]
            assert len(ids) == row.n
            np.testing.assert_allclose(
                [row.auc, row.auprc, row.brier],
                [
                    roc_auc_score(y, p),
                    average_precision_score(y, p),
                    brier_score_loss(y, p),
                ],
                atol=1e-9,
                rtol=0,
            )
            assert row.fn == sum((y == 1) & ~a.pred.loc[ids]) and row.fp == sum(
                (y == 0) & a.pred.loc[ids]
            )
    for file in ["paired", "sweep", "final"]:
        d = pd.read_csv(REPORT / (file + ".csv"))
        assert (d.net == d.fixed - d.harm).all() and (d.net_n == 5000).all()
        assert (d.fixed == d.fn_tp + d.fp_tn).all() and (
            d.harm == d.tp_fn + d.tn_fp
        ).all()
    # Independent first principles check of fold-conditioned bootstrap intervals.
    arm_p = pred.pivot(index="id", columns="arm", values="p")
    assert arm_p.index.equals(x.index)
    rng = np.random.default_rng(42)
    mult = np.zeros((5000, len(x)), dtype=np.int32)
    for f in range(5):
        indices = np.flatnonzero(x.fold.values == f)
        n = len(indices)
        mult[:, indices] = rng.multinomial(n, np.full(n, 1 / n), size=5000)
        assert (mult[:, indices].sum(axis=1) == n).all()
    pair = pd.read_csv(REPORT / "paired.csv")
    for _, r in pair[pair.subset == "all"].iterrows():
        left, right = arm_p[r.left], arm_p[r.right]
        dl = ((left >= x.t_hard) == x.y).astype(int)
        dr = ((right >= x.t_hard) == x.y).astype(int)
        for k, v in [
            ("net", dl - dr),
            ("brier", ((left - x.y) ** 2 - (right - x.y) ** 2) / len(x)),
        ]:
            low, high = np.quantile(mult @ v.values, [0.025, 0.975])
            np.testing.assert_allclose(
                [low, high], [r[k + "_lo"], r[k + "_hi"]], atol=1e-9, rtol=0
            )
    details = json.loads((RUN / "conflicts.json").read_text())
    assert len(details) == 4 * 651
    costs = pd.read_csv(REPORT / "cost.csv")
    assert costs.logical.sum() == 6 * 1051 * 2 and costs.computed.sum() == 11218
    print(
        "verified calibration, all P0 scores, both paths, 352 metric rows, paired identities and costs"
    )


if __name__ == "__main__":
    import sys

    if "--inputs" in sys.argv:
        inputs()
        print("frozen labels excluded, arm fields and derangements verified")
    else:
        audit()
