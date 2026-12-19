"""Reconstruct F/C/D/E and test the roles of each scoring stage."""

from pathlib import Path
from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from skinguard.replay.base import ROOT, dataset, dmy
from scripts.v6_increment import predict, panel
from scripts.v6_route import REPORT


def threshold(y, s):
    candidates = []
    for cut in np.r_[np.unique(s), np.nextafter(s.max(), np.inf)]:
        tn = sum(s[y == 0] < cut)
        if tn >= 0.8 * sum(y == 0):
            candidates.append((sum(s[y == 1] >= cut), tn, cut))
    return max(candidates)[2]


def fair(raw, tone, c, y, mode):
    group = tone.argmax(1)
    neg = c[y[c] == 0]
    common = np.quantile(raw[neg], 0.8)
    delta = np.zeros(3)
    for g in range(3):
        subset = neg[group[neg] == g]
        if len(subset) >= 10:
            delta[g] = np.quantile(raw[subset], 0.8) - common
    if mode == "none":
        return raw
    return raw - (tone @ delta if mode == "soft" else delta[group])


def gray(p):
    return (p >= 0.35) & (p <= 0.65)


def evaluate(data):
    rows = []
    y = data.y.values
    for name in data.columns:
        if not name.startswith("p_"):
            continue
        p = data[name].values
        positive = p >= data["t_" + name[2:]].values
        sens = [
            positive[(y == 1) & (data.tone == g)].mean()
            for g in sorted(data.tone.unique())
        ]
        rows.append(
            dict(
                arm=name[2:],
                auc=roc_auc_score(y, p),
                brier=np.mean((p - y) ** 2),
                correct=sum(positive == y),
                fn=sum(~positive & (y == 1)),
                fp=sum(positive & (y == 0)),
                light=sens[0],
                medium=sens[1],
                dark=sens[2],
                gap=max(sens) - min(sens),
            )
        )
    pd.DataFrame(rows).to_csv(REPORT / "strict.csv", index=False)


def main(p0_export=None):
    df, _, folds, _, _ = dataset()
    y = df.y.to_numpy()
    labels = df.skin_tone.to_numpy()
    strata = df.y.astype(str) + "_" + df.skin_str
    ids = df.DDI_ID.values
    images = np.load(".runtime/v6_images.npz")
    emb = np.load(ROOT / "dmy.npz")
    assert np.array_equal(ids, images["ids"]) and np.array_equal(ids, emb["ddi_ids"])
    base = dmy.combined_norm_vecs(emb, np.arange(len(y)))
    sim = base @ base.T
    full = images["full"]
    second = full @ full.T
    bank = images["external"]
    pad_similarity = full @ bank.T
    pad_label = images["labels"]
    pad_score = predict(
        np.vstack([bank, full]),
        np.r_[pad_label, y],
        np.arange(len(bank)),
        len(bank) + np.arange(len(ids)),
        0.001,
    )
    pad_pairs = [panel(row, pad_label, np.arange(len(bank))) for row in pad_similarity]
    from scripts.v6_optics import optics

    optical = pd.DataFrame([optics(int(i)) for i in ids])
    tone_x = np.column_stack([base, optical.ita / 50])
    grids = np.array(
        [
            v
            for v in product([0.45, 0.475, 0.5, 0.525, 0.55], repeat=3)
            if abs(sum(v) - 1.5) < 1e-7
        ]
    )
    results, weights, edits = [], [], []
    for fold, (train, e) in enumerate(folds):
        rest, d = train_test_split(
            train, test_size=80, random_state=42, stratify=strata.iloc[train]
        )
        f, c = train_test_split(
            rest, test_size=80, random_state=42, stratify=strata.iloc[rest]
        )
        assert np.array_equal(np.sort(np.r_[f, c, d, e]), np.arange(len(y)))
        inner = StratifiedKFold(4, shuffle=True, random_state=42)
        parts = [(f[u], f[v]) for u, v in inner.split(f, strata.iloc[f])]
        x = pd.DataFrame(index=np.arange(len(y)))
        tone = np.zeros((len(y), 3))
        replacements = {}
        for u, v in parts + [(f, np.r_[c, d, e])]:
            assert not np.intersect1d(u, v).size
            counts = strata.iloc[u].value_counts()
            w = len(u) / len(counts) / strata.iloc[u].map(counts).values
            for key in [
                "resnet_tta",
                "vit_tta",
                "resnet_raw",
                "vit_raw",
                "full",
                "center",
            ]:
                source = images if key in images else emb
                x.loc[v, key] = predict(
                    source[key], y, u, v, 0.001, w if "tta" in key else None
                )
                if "tta" in key:
                    x.loc[v, key + "_plain"] = predict(source[key], y, u, v, 0.001)
            scaler = StandardScaler().fit(tone_x[u])
            model = LogisticRegression(C=0.05, max_iter=2000).fit(
                scaler.transform(tone_x[u]), labels[u]
            )
            tone[v] = model.predict_proba(scaler.transform(tone_x[v]))
            for i in v:
                refs, gap, quality, top = panel(sim[i], y, u)
                natural, g2, q2, _ = panel(second[i], y, u)
                fresh = panel(second[i], y, u, refs)[1]
                x.loc[i, ["gap", "quality", "top", "natural", "fresh", "q2"]] = (
                    gap,
                    quality,
                    top,
                    g2,
                    fresh,
                    q2,
                )
                if i in e:
                    excluded = refs[np.argmax(sim[i, refs])]
                    changed, new_gap, new_quality, _ = panel(sim[i], y, u, [excluded])
                    assert (
                        excluded not in changed and len(set(refs) & set(changed)) == 3
                    )
                    replacements[i] = (refs, excluded, changed, new_gap, new_quality)
        x["pad_score"] = pad_score
        x["pad_gap"] = [a[1] for a in pad_pairs]
        x["pad_quality"] = [a[2] for a in pad_pairs]
        r, v = expit(x.resnet_tta.values), expit(x.vit_tta.values)
        blends = v[:, None] + (r - v)[:, None] * (tone @ grids.T)
        chosen = np.argmin(np.mean((blends[f] - y[f, None]) ** 2, axis=0))
        weights.append([fold, *grids[chosen]])
        x["conflict"] = abs(r - v)
        out = pd.DataFrame(
            dict(
                id=ids[e],
                fold=fold,
                y=y[e],
                tone=labels[e],
                quality=x.quality.values[e],
                conflict=x.conflict.values[e],
            )
        )

        def save(name, raw, mode="hard"):
            calibrated = expit(fair(raw, tone, c, y, mode))
            cut = threshold(y[d], calibrated[d])
            out["p_" + name] = calibrated[e]
            out["t_" + name] = cut
            return calibrated

        def fit(cols, weight=None):
            return predict(x[cols].values, y, f, np.arange(len(y)), 0.1, weight)

        def platt(p):
            return expit(
                predict(
                    logit(np.clip(p, 1e-8, 1 - 1e-8))[:, None],
                    y,
                    f,
                    np.arange(len(y)),
                    0.1,
                )
            )

        q_scaler = StandardScaler().fit(x.gap.values[f, None])
        q_model = LogisticRegression(C=1).fit(
            q_scaler.transform(x.gap.values[f, None]), y[f]
        )

        def qvalue(gap):
            return q_model.predict_proba(q_scaler.transform(gap[:, None]))[:, 1]

        q = qvalue(x.gap.values)
        limit = np.quantile(x.quality.values[f], 0.15)
        good = x.quality.values >= limit
        out["good"] = good[e]
        b = platt(blends[:, chosen])
        initial = 0.95 * b + 0.05 * q
        plain = (expit(x.resnet_tta_plain.values) + expit(x.vit_tta_plain.values)) / 2
        for name, p in [("plain", plain), ("weighted", (r + v) / 2)]:
            save(name, logit(0.95 * platt(p) + 0.05 * q))
        for mode in ["none", "soft", "hard"]:
            save(mode, logit(initial), mode)
        if p0_export is not None:
            p0_export(
                fold,
                ids,
                f,
                c,
                d,
                e,
                sim,
                y,
                optical,
                x,
                b,
                q,
                good,
                logit(initial) - fair(logit(initial), tone, c, y, "hard"),
            )
        save("no_q", logit(b))
        p0 = save("gate", logit(np.where(good, initial, b)))
        edited = x.gap.values.copy()
        edited[e] = [replacements[i][3] for i in e]
        valid = np.array([replacements[i][4] >= limit for i in e])
        changed = initial.copy()
        changed[e] = np.where(valid, 0.95 * b[e] + 0.05 * qvalue(edited[e]), b[e])
        changed[~good & ~np.isin(np.arange(len(y)), e)] = b[
            ~good & ~np.isin(np.arange(len(y)), e)
        ]
        new = save("edited", logit(changed))
        for i in e:
            old, excluded, revised, _, _ = replacements[i]
            edits.append(
                dict(
                    target=int(ids[i]),
                    old=ids[old].tolist(),
                    exclude=int(ids[excluded]),
                    revised=ids[revised].tolist(),
                    before=p0[i],
                    after=new[i],
                )
            )
        stack = ["resnet_tta", "vit_tta", "resnet_raw", "vit_raw"]
        prior = ["resnet_tta", "vit_tta", "gap", "conflict", "quality"]
        accumulated = prior + ["full", "natural"]
        save("switch_only", fit(stack))
        save("replace", fit(stack + ["full", "fresh"]))
        save("prior", fit(prior))
        save("fresh", fit(prior + ["full", "fresh"]))
        save("inherit", fit(accumulated))
        local = accumulated + ["center"]
        out["pad_ok"] = x.pad_quality.values[e] >= np.quantile(
            x.pad_quality.values[f], 0.15
        )
        out["local_ok"] = ((optical.center >= 0.25) & (optical.blue < 0.10)).values[e]
        out["second_ok"] = x.q2.values[e] >= np.quantile(x.q2.values[f], 0.15)
        save("center", fit(local))
        save("pad_head", fit(local + ["pad_score"]))
        save("pad_gap", fit(local + ["pad_gap"]))
        save("external", fit(local + ["pad_score", "pad_gap"]))
        save("pad_only", fit(accumulated + ["pad_score", "pad_gap"]))
        original = tone.copy()
        for u, vv in parts + [(f, np.r_[c, d, e])]:
            scaler = StandardScaler().fit(base[u])
            model = LogisticRegression(C=0.05, max_iter=2000).fit(
                scaler.transform(base[u]), labels[u]
            )
            tone[vv] = model.predict_proba(scaler.transform(base[vv]))
        alt = platt(v + (r - v) * (tone @ grids[chosen]))
        save("no_ita", logit(0.95 * alt + 0.05 * q))
        tone[:] = original
        save("full_only", fit(["full"]))
        save("fresh_stack", fit(stack + ["full", "natural"]))
        # Use OOF head disagreement and proximity as difficulty weights, no test label.
        difficult = gray((r + v) / 2)
        save("focused", fit(accumulated, 1 + 2 * difficult[f].astype(float)))
        save(
            "residual",
            logit(np.clip(p0, 1e-7, 1 - 1e-7)) + 0.35 * fit(["full", "natural"]),
        )
        results.append(out)
    data = pd.concat(results).sort_values("id")
    if p0_export is not None:
        return data
    data.to_csv(".runtime/v6_strict.csv", index=False)
    Path(".runtime/v6_edits.json").write_text(json.dumps(edits))
    pd.DataFrame(weights, columns=["fold", "light", "medium", "dark"]).to_csv(
        REPORT / "weights.csv", index=False
    )
    evaluate(data)


if __name__ == "__main__":
    main()
