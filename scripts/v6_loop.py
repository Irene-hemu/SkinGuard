"""Route from visible flags. Evaluate decisions only after finalizing the trace."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v6_strict import REPORT, gray


def score(row, name):
    return row["p_" + name], row["t_" + name]


def path(row, second, third, guard):
    initial = "gate" if guard else "hard"
    history = [score(row, initial)]
    p, t = history[0]
    if not gray(p):
        return history, "direct"
    if guard and not row.second_ok:
        return history, "invalid"
    history.append(score(row, second))
    p, t = history[-1]
    if not gray(p):
        return history, "exit"
    if guard:
        if row.local_ok and row.pad_ok:
            third = "external"
        elif row.local_ok:
            third = "center"
        elif row.pad_ok:
            third = "pad_only"
        else:
            return history, "invalid"
    history.append(score(row, third))
    p, t = history[-1]
    signs = [a >= b for a, b in history]
    if guard and signs[0] == signs[2] != signs[1]:
        return history, "reversal"
    if gray(p):
        return history, "uncertain"
    return history, "exit"


def digest(record):
    return hashlib.sha256(
        json.dumps(record, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def review(edits):
    directory = Path(".runtime/v6_review")
    directory.mkdir(exist_ok=True)

    def persist(path, record):
        if path.exists():
            assert json.loads(path.read_text()) == record
        else:
            with path.open("x") as f:
                json.dump(record, f)

    for edit in edits:
        target = edit["target"]
        original = directory / f"{target}.v1.json"
        v1 = dict(id=target, refs=edit["old"], p=edit["before"])
        persist(original, v1)
        v2 = dict(
            id=target,
            parent=digest(v1),
            actor="simulated_reviewer",
            reason="exclude nearest for sensitivity analysis",
            removed=edit["exclude"],
            refs=edit["revised"],
            p=edit["after"],
        )
        assert v2["removed"] in v1["refs"] and v2["removed"] not in v2["refs"]
        assert len(set(v1["refs"]) & set(v2["refs"])) == 3
        persist(directory / f"{target}.v2.json", v2)
        assert digest(json.loads(original.read_text())) == v2["parent"]


def main():
    df = pd.read_csv(".runtime/v6_strict.csv")
    assert len(df) == df.id.nunique() == 651
    review(json.loads(Path(".runtime/v6_edits.json").read_text()))
    print(
        "edit path changes",
        sum(gray(df.p_gate) != gray(df.p_edited)),
        "class changes",
        sum((df.p_gate >= df.t_gate) != (df.p_edited >= df.t_edited)),
    )
    visible = df.drop(columns=["y", "tone"])
    rows = []
    for second, third in [
        ("switch_only", "external"),
        ("replace", "external"),
        ("fresh", "external"),
        ("inherit", "external"),
        ("focused", "external"),
        ("residual", "external"),
        ("inherit", "center"),
    ]:
        for guard in (
            [False, True] if (second, third) == ("inherit", "external") else [False]
        ):
            traces = [path(row, second, third, guard) for _, row in visible.iterrows()]
            reasons = np.array([r for _, r in traces])
            closed = np.isin(reasons, ["direct", "exit"])
            y = df.y.values
            pred = np.array([h[-1][0] >= h[-1][1] for h, _ in traces])
            initial = np.array([h[0][0] >= h[0][1] for h, _ in traces])
            exits = reasons == "exit"
            rows.append(
                dict(
                    second=second,
                    third=third,
                    guard=guard,
                    checks=sum(len(h) - 1 for h, _ in traces),
                    closed=sum(closed),
                    correct=sum(closed & (pred == y)),
                    fn=sum(closed & ~pred & (y == 1)),
                    malignant_referred=sum(~closed & (y == 1)),
                    exits=sum(exits),
                    before=sum(exits & (initial == y)),
                    after=sum(exits & (pred == y)),
                    invalid=sum(reasons == "invalid"),
                    reversal=sum(reasons == "reversal"),
                )
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(REPORT / "loop.csv", index=False)
    # Counterfactual scores at every stage, including cases that would have exited early.
    i = df.loc[df.id == 140].iloc[0]
    print(
        "140",
        [
            (key, *score(i, key))
            for key in (
                "hard",
                "switch_only",
                "replace",
                "inherit",
                "center",
                "external",
            )
        ],
    )
    paired = []
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(df), (5000, len(df)))
    for a, b in [
        ("hard", "gate"),
        ("switch_only", "replace"),
        ("replace", "fresh"),
        ("fresh", "inherit"),
        ("inherit", "center"),
        ("center", "external"),
        ("inherit", "focused"),
        ("inherit", "residual"),
        ("plain", "weighted"),
        ("weighted", "hard"),
        ("hard", "soft"),
        ("hard", "no_ita"),
    ]:
        delta = ((df["p_" + b] - df.y) ** 2 - (df["p_" + a] - df.y) ** 2).values
        for population, mask in [
            ("all", np.ones(len(df), bool)),
            ("gray", gray(df.p_hard.values)),
        ]:
            subset = delta[mask]
            samples = (
                draws
                if population == "all"
                else rng.integers(0, len(subset), (5000, len(subset)))
            )
            lo, hi = np.quantile(subset[samples].mean(1), [0.025, 0.975])
            paired.append(
                dict(
                    a=a,
                    b=b,
                    population=population,
                    n=len(subset),
                    delta=subset.mean(),
                    low=lo,
                    high=hi,
                )
            )
    pd.DataFrame(paired).to_csv(REPORT / "paired.csv", index=False)


if __name__ == "__main__":
    main()
