"""The policy only receives the public projection of a round."""
import numpy as np

from .base import require

BUDGET = [52, 44, 50, 44, 42]
BITS = {"V": 1, "D": 2, "M": 4}


def validate(actions, state):
    require(type(actions) is list and len(actions) <= min(5, state["remaining"]), "invalid count")
    seen = set()
    for action in actions:
        require(type(action) is dict and set(action) == {"slot", "tool"}, "invalid schema")
        slot = action["slot"]
        require(type(slot) is int and 1 <= slot <= len(state["slots"]) and slot not in seen, "invalid slot")
        require(action["tool"] in state["slots"][slot-1]["available"], "invalid tool")
        seen.add(slot)


def policy_random(rng):
    def choose(state):
        slots = state["slots"]
        n = min(5, state["remaining"], len(slots))
        return [dict(slot=int(i)+1, tool=str(rng.choice(slots[i]["available"])))
                for i in rng.choice(len(slots), size=n, replace=False)]
    return choose


def policy_fixed(state):
    return [dict(slot=s["slot"], tool=s["available"][0])
            for s in state["slots"][:min(5, state["remaining"])]]


def schedule(raw, lookup, budget, choose, seed):
    # Indices stay private. lookup(i, mask, tool) reveals just the new risk and result.
    risk = np.array(raw, dtype=float)
    mask = np.zeros(len(raw), int)
    seen = [{} for _ in raw]
    anon = np.random.default_rng(seed).permutation(len(raw))
    k = (len(raw)+4)//5
    left = budget
    trace = []
    while left:
        boundary = np.sort(risk)[-k]
        candidates = [i for i in np.lexsort((anon, np.abs(risk-boundary))) if mask[i] != 7][:6]
        require(len(candidates) > 0, "exhausted")
        slots = [dict(slot=j+1, initial=float(raw[i]), risk=float(risk[i]), observed=seen[i].copy(),
                      available=[t for t, bit in BITS.items() if not mask[i] & bit])
                 for j,i in enumerate(candidates)]
        state = dict(remaining=left, slots=slots)
        actions = choose.round(state, trace) if hasattr(choose, "round") else choose(state)
        validate(actions, state)
        trace.append(dict(state=state, actions=actions, feedback=[]))
        if not actions:
            break
        for action in actions:
            i = candidates[action["slot"]-1]
            tool = action["tool"]
            mask[i] |= BITS[tool]
            left -= 1
            score, value = lookup(i, int(mask[i]), tool)
            require(np.isfinite(score) and 0 <= score <= 1, "risk missing")
            risk[i] = score
            seen[i][tool] = "incorporated" if tool == "M" else float(value)
            trace[-1]["feedback"].append(dict(slot=action["slot"], risk=float(score), result=seen[i][tool]))
    return risk, budget-left, trace


def run_policy(data, fold, pool, choose, budgets=BUDGET):
    scores = data["0"].copy()
    spent, logs = [], []
    for f, budget in enumerate(budgets, 1):
        idx = np.flatnonzero(pool & (fold == f))

        def lookup(i, mask, tool):
            j = idx[i]
            return data[str(mask)][j], None if tool == "M" else data[tool][j]

        if hasattr(choose, "begin"):
            choose.begin(f)
        scores[idx], count, trace = schedule(scores[idx], lookup, budget, choose, 42+f)
        spent.append(count)
        logs.append(trace)
    return scores, spent, logs
