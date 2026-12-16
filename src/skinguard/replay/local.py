"""Offline controls. No case-level predictions leave the private runtime."""
import json
import numpy as np
from .base import ROOT, dataset, require
from .schedule import run_policy, policy_fixed, policy_random, BUDGET
from .stats import ranking, tie_keys, compare


def controls(tools, fold, pool, budgets=BUDGET):
    results = {"A0":tools["0"], "A4":tools["7"]}
    for name, key in zip(("A+V", "A+D", "A+M"), ("1","2","4")):
        results[name] = tools[key]
    policies = {"A2":policy_fixed}
    policies.update({f"A1_{i}":policy_random(np.random.default_rng(i)) for i in range(30)})
    for arm, policy in policies.items():
        results[arm], spent, _ = run_policy(tools, fold, pool, policy, budgets)
        require(list(budgets) == spent, "budget mismatch")
    return results


def offline():
    df, _, _, fold, pool = dataset()
    tools = dict(np.load(ROOT / "tools.npz"))
    require(tools["0"].shape == (651,), "incomplete")
    scores = controls(tools, fold, pool)
    ids, y = df.DDI_ID.to_numpy()[pool], df.y.to_numpy()[pool]
    keys = tie_keys(ids)
    rows = {k:ranking(v[pool],y,ids,keys) for k,v in scores.items()}
    draws = np.random.default_rng(42).integers(len(y),size=(2000,len(y)))
    pairs = {k:compare(scores[k][pool],scores["A0"][pool],y,ids,draws)
             for k in ("A+V","A+D","A+M","A4","A2")}
    print(pairs)
    print("random quantiles", np.percentile([rows[f"A1_{i}"]["hits"] for i in range(30)], [0,25,50,75,100]))
    np.savez(ROOT / "controls.npz", **scores)
    (ROOT / "controls.json").write_text(json.dumps(dict(rows=rows,pairs=pairs),indent=2))


if __name__ == "__main__":
    offline()
