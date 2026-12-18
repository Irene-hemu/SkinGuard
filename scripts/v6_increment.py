"""Fixed five-fold test of new evidence conditional on identical base features."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from skinguard.replay.base import ROOT, dataset, dmy


def predict(x, y, train, test, c, weights=None):
    scaler = StandardScaler().fit(x[train])
    model = LogisticRegression(C=c, max_iter=1000)
    model.fit(scaler.transform(x[train]), y[train], sample_weight=weights)
    return model.decision_function(scaler.transform(x[test]))


def panel(sim, labels, bank, exclude=()):
    order = bank[np.argsort(-sim[bank], kind="stable")]
    order = order[~np.isin(order, exclude)]
    pos = order[labels[order] == 1][:2]
    neg = order[labels[order] == 0][:2]
    return (
        np.r_[pos, neg],
        sim[pos].mean() - sim[neg].mean(),
        min(sim[pos[0]], sim[neg[0]]),
        labels[order[:6]].mean(),
    )


def main():
    df, _, folds, _, _ = dataset()
    y = df.y.to_numpy()
    ids = df.DDI_ID.to_numpy()
    strata = df.skin_tone.astype(str) + "_" + df.y.astype(str)
    images = np.load(".runtime/v6_images.npz")
    emb = np.load(ROOT / "dmy.npz")
    assert np.array_equal(images["ids"], ids) and np.array_equal(emb["ddi_ids"], ids)
    base = dmy.combined_norm_vecs(emb, np.arange(len(y)))
    first = base @ base.T
    full = images["full"]
    second = full @ full.T
    pad = images["external"]
    external = full @ pad.T
    pad_score = predict(
        np.vstack([pad, full]),
        np.r_[images["labels"], y],
        np.arange(len(pad)),
        len(pad) + np.arange(len(y)),
        0.001,
    )
    pad_gap = [panel(row, images["labels"], np.arange(len(pad)))[1] for row in external]
    data = json.loads((ROOT / "joint/values.json").read_text())["P"]
    vlm = np.array([data[str(i)]["scores"]["C1"] for i in range(len(y))])
    output = []
    for fold, (train, test) in enumerate(folds):
        split = StratifiedKFold(4, shuffle=True, random_state=42)
        parts = [
            (train[u], train[v]) for u, v in split.split(train, strata.iloc[train])
        ]
        x = pd.DataFrame(index=np.arange(len(y)))
        for fit, query in parts + [(train, test)]:
            assert not np.intersect1d(fit, query).size
            counts = strata.iloc[fit].value_counts()
            w = len(fit) / len(counts) / strata.iloc[fit].map(counts).values
            for key in [
                "resnet_raw",
                "vit_raw",
                "resnet_tta",
                "vit_tta",
                "full",
                "center",
            ]:
                source = images if key in images else emb
                x.loc[query, key] = predict(
                    source[key], y, fit, query, 0.001, w if "tta" in key else None
                )
            for i in query:
                refs, gap, quality, top = panel(first[i], y, fit)
                natural, g2, q2, _ = panel(second[i], y, fit)
                fresh = panel(second[i], y, fit, refs)[1]
                x.loc[
                    i, ["gap", "quality", "top", "natural", "fresh", "q2", "overlap"]
                ] = [gap, quality, top, g2, fresh, q2, len(set(natural) & set(refs))]
        x["conflict"] = abs(expit(x.resnet_tta) - expit(x.vit_tta))
        x["pad"] = pad_score
        x["pad_gap"] = pad_gap
        pair = ["resnet_tta", "vit_tta"]
        stack = pair + ["resnet_raw", "vit_raw"]
        prior = pair + ["gap", "quality", "conflict"]
        cumulative = prior + ["full", "natural"]
        arms = dict(
            pair=pair,
            stack=stack,
            balanced=pair + ["gap"],
            top6=pair + ["top"],
            prior=prior,
            replace=stack + ["full", "fresh"],
            full=prior + ["full"],
            fresh=prior + ["full", "fresh"],
            cumulative=cumulative,
            local=prior + ["center"],
            center=cumulative + ["center"],
            pad=cumulative + ["pad"],
            pad_gap=cumulative + ["pad_gap"],
            all=cumulative + ["center", "pad", "pad_gap"],
        )
        out = x.loc[test, ["overlap", "conflict", "quality"]].copy()
        out["y"], out["fold"], out["id"] = y[test], fold, ids[test]
        for name, features in arms.items():
            out[name] = expit(predict(x[features].values, y, train, test, 0.1))
        # Historical VLM references include outer training labels. Never fit on those scores.
        out["vlm"] = expit(vlm[test])
        out["blend"] = 0.85 * out.prior + 0.15 * out.vlm
        output.append(out)
    results = pd.concat(output).sort_index()
    assert results.index.is_unique and len(results) == 651
    results.to_csv(".runtime/v6_increment.csv", index=False)
    rows = []
    for name in [*arms, "vlm", "blend"]:
        p = results[name]
        rows.append(
            dict(
                arm=name,
                auc=roc_auc_score(y, p),
                brier=brier_score_loss(y, p),
                correct=((p >= 0.35) == y).sum(),
            )
        )
    report = Path("reports/v6")
    report.mkdir(exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(report / "increment.csv", index=False)
    print(table, results.overlap.value_counts())


if __name__ == "__main__":
    main()
