"""Fixed-budget replay. Tool outputs are looked up only after selecting actions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

REPORT = Path("reports/v6")


def load_text(frame):
    records = [
        json.loads(line)
        for line in Path(".runtime/v6_text.jsonl").read_text().splitlines()
    ]
    ids = [int(i) for r in records for i in r["ids"]]
    assert ids == frame.id.tolist()
    logits = np.concatenate([r["logits"] for r in records])
    assert logits.shape == (651, 5, 5) and np.isfinite(logits).all()
    optical = pd.DataFrame([v for r in records for v in r["optical"]])
    forward = logits[:, [0, 2], :3]
    backward = logits[:, [1, 3], 2::-1]
    print("order agreement", (forward.argmax(2) == backward.argmax(2)).mean(0))
    return (
        optical,
        (forward + backward) / 2,
        np.array([10, 25, 50, 75, 90])[logits[:, 4].argmax(1)],
    )


def allocate(utilities):
    slots = np.repeat(np.arange(3), [12, 6, 5])
    assert utilities.shape == (len(slots), 3)
    rows, cols = linear_sum_assignment(-utilities[:, slots])
    assert np.array_equal(rows, np.arange(len(slots)))
    return slots[cols]


def metrics(y, p):
    positive = p >= 0.35
    return dict(
        auc=roc_auc_score(y, p),
        brier=np.mean((p - y) ** 2),
        correct=int((positive == y).sum()),
        fn=int((~positive & (y == 1)).sum()),
        fp=int((positive & (y == 0)).sum()),
    )


def main():
    df = pd.read_csv(".runtime/v6_increment.csv")
    optical, llm, text = load_text(df)
    prior = df.prior.values
    y = df.y.values
    # V6-like protected text intervention; continuous scores only.
    alternate = 0.98 * prior + 0.02 * text / 100

    def gray(p):
        return (p >= 0.35) & (p <= 0.65)

    accepted = (
        (text != 50)
        & (df.quality.values >= 0.4)
        & ((alternate >= 0.35) == (prior >= 0.35))
        & (gray(alternate) == gray(prior))
    )
    protected = np.where(accepted, alternate, prior)
    assert np.array_equal(gray(protected), gray(prior))
    print("neutral, accepted", sum(text == 50), sum(accepted))
    rows = []
    loops = []
    predictions = {}

    def add(name, p):
        rows.append(dict(arm=name, **metrics(y, p)))

    add("prior", prior)
    add("protected_text", protected)
    rule = np.column_stack(
        [0.55 - df.quality, optical.center - 0.25 - optical.blue, df.conflict - 0.20]
    )
    rankings = dict(
        midpoint=-abs(prior - 0.50),
        boundary=-abs(prior - 0.35),
        cause=-abs(prior - 0.35)
        + 0.4 * df.conflict
        + 0.2 * np.maximum(0.45 - df.quality, 0),
    )
    tools = np.column_stack([df.cumulative, df.local, df.blend])
    assert np.isfinite(tools).all()
    rng = np.random.default_rng(42)
    for selector, priority in rankings.items():
        groups = []
        for fold in range(5):
            indices = np.flatnonzero(df.fold.values == fold)
            groups.append(
                indices[np.argsort(-np.asarray(priority)[indices], kind="stable")[:23]]
            )
        pool = np.concatenate(groups)

        def apply(actions):
            p = prior.copy()
            p[pool] = tools[pool, actions]
            return p

        def finish(name, actions):
            # Five complementary requests per direction per fold. VLM is a separate opinion.
            p = apply(actions)
            previous = p.copy()
            updated = np.zeros(len(p), bool)
            for g, selected in zip(groups, actions.reshape(5, 23)):
                for tool in [0, 1]:
                    candidates = g[selected == tool]
                    priority2 = abs(p[candidates] - prior[candidates]) - abs(
                        p[candidates] - 0.35
                    )
                    if tool == 0:
                        priority2 += 0.1 * (
                            optical.center.values[candidates]
                            - optical.blue.values[candidates]
                        )
                    chosen = candidates[np.argsort(-priority2, kind="stable")[:5]]
                    p[chosen] = df.center.values[chosen]
                    updated[chosen] = True
            assert sum(updated) == 50
            reversal = (
                updated
                & ((prior >= 0.35) == (p >= 0.35))
                & ((previous >= 0.35) != (p >= 0.35))
            )
            handoff = np.zeros(len(p), bool)
            for g in groups:
                priority3 = (
                    reversal[g].astype(float)
                    + abs(p[g] - prior[g]) * 0.3
                    - abs(p[g] - 0.35)
                )
                handoff[g[np.argsort(-priority3, kind="stable")[:8]]] = True
            assert handoff.sum() == 40 and not np.any(reversal & ~handoff)
            if name != "random":
                predictions[selector + "_" + name] = p
            loops.append(
                dict(
                    arm=selector + "_" + name,
                    **metrics(y, p),
                    reversals=sum(reversal),
                    referred_positive=sum(handoff & (y == 1)),
                    auto_fn=sum(~handoff & (p < 0.35) & (y == 1)),
                    auto_correct=sum(~handoff & ((p >= 0.35) == y)),
                )
            )

        fixed = np.tile(np.repeat(np.arange(3), [12, 6, 5]), 5)
        finish("fixed", fixed)
        choices = {}
        for name, utility in [
            ("rule", rule),
            ("text", llm[:, 0]),
            ("rag", llm[:, 1]),
            ("hybrid", rule + 0.15 * softmax(llm[:, 1], axis=1)),
        ]:
            actions = np.concatenate([allocate(utility[g]) for g in groups])
            assert np.bincount(actions).tolist() == [60, 30, 25]
            choices[name] = actions
            finish(name, actions)
            add(selector + "_" + name, apply(actions))
        print(selector, "card changes", sum(choices["text"] != choices["rag"]))
        for j, name in enumerate(["full", "local", "vlm"]):
            add(selector + "_" + name, apply(np.full(len(pool), j)))
        samples = []
        for _ in range(200):
            random = np.concatenate(
                [rng.permutation(a) for a in choices["rule"].reshape(5, 23)]
            )
            samples.append(metrics(y, apply(random)))
            finish("random", random)
        rows.append(
            dict(
                arm=selector + "_random_mean", **pd.DataFrame(samples).mean().to_dict()
            )
        )
        pd.DataFrame(samples).to_csv(REPORT / f"{selector}_random.csv", index=False)
    pd.DataFrame(loops).groupby("arm").mean().to_csv(REPORT / "adaptive.csv")
    contrasts = []
    draws = np.random.default_rng(42).integers(0, len(y), (5000, len(y)))
    for left, right in [
        ("midpoint_rule", "boundary_rule"),
        ("boundary_fixed", "boundary_rule"),
        ("boundary_rule", "boundary_text"),
        ("boundary_text", "boundary_rag"),
        ("boundary_rule", "boundary_hybrid"),
    ]:
        a, b = predictions[left], predictions[right]
        for metric, delta in [
            ("brier", (b - y) ** 2 - (a - y) ** 2),
            ("fn", y * ((b < 0.35).astype(int) - (a < 0.35).astype(int))),
        ]:
            aggregate = np.mean if metric == "brier" else np.sum
            lo, hi = np.quantile(aggregate(delta[draws], axis=1), [0.025, 0.975])
            contrasts.append(
                dict(
                    left=left,
                    right=right,
                    metric=metric,
                    delta=aggregate(delta),
                    low=lo,
                    high=hi,
                )
            )
    pd.DataFrame(contrasts).to_csv(REPORT / "adaptive_pairs.csv", index=False)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(REPORT / "routing.csv", index=False)


if __name__ == "__main__":
    main()
