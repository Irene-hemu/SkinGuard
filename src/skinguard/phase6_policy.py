"""Budgeted expanded PAD policies, using only public cases and released states."""
from math import isfinite
from random import Random
from time import perf_counter
from typing import Protocol

from .phase4_development import Acquisition
from .phase4_value import EmpiricalOpportunity
from .phase5_feedback import PANELS, retrieve
from .phase6_heads import D, M, TOOLS, Head
from .runtime import tie


class SemanticMatcher(Protocol):
    def __call__(self, observed_state, evidence_payload, tool_registry, remaining_budget):
        """Return validated E5 actions after separate semantic review."""
        ...


def window(policy, priority, legal, seen, cases, remaining, rng, cache):
    available = [c for c in priority if legal[c]]
    follow = [c for c in available if seen[c]][:2]
    chosen = follow + [c for c in available if c not in follow][:6-len(follow)]
    slots = [c for c in available if c in chosen]
    count = min(5, remaining, len(slots))
    marked = []
    if policy in (20, 21):
        for c in slots:
            d = seen[c].get(D)
            if d is None or M not in legal[c] or abs(d[0]-cases[c]["p"]) < .10:
                continue
            if policy == 21:
                for panel in PANELS:
                    if panel not in cache:
                        cache[panel] = retrieve(panel)
                if not any(cache.values()):
                    continue
            marked.append(c)
    if policy == 22:
        actions = [(c, rng.choice(legal[c])) for c in rng.sample(slots, count)]
    else:
        ordered = sorted(slots, key=lambda c: c not in marked)
        actions = [(c, legal[c][-1 if policy == 23 else 0]) for c in ordered[:count]]
    return actions, {"slots": [[c, legal[c]] for c in slots], "marked": marked}


def choose(policy, cases, scores, seen, legal, ties, k, remaining, rng, cache, voi):
    ranked = sorted(cases, key=lambda c: (-scores[c], ties[c]))
    threshold = scores[ranked[k-1]]
    priority = sorted(ranked, key=lambda c: abs(scores[c]-threshold))
    if 18 <= policy <= 23:
        return window(policy, priority, legal, seen, cases, remaining, rng, cache)
    pairs = [(c, t) for c in ties for t in legal[c]]
    if not pairs:
        return [], {}
    if policy in (1, 2, 3, 8, 13, 24, 25, 26):
        action = pairs[0]
    elif policy in (4, 9, 14):
        action = rng.choice(pairs)
    elif policy in (5, 10, 15, 6, 11, 16):
        c = next(c for c in (priority if policy in (6, 11, 16) else ranked) if legal[c])
        action = c, legal[c][0]
    elif policy in (7, 12, 17):
        inside = set(ranked[:k])

        def utility(pair):
            c, t = pair
            cutoff = scores[ranked[k]] if c in inside and k < len(ranked) else threshold
            return voi.value(cases[c], seen[c], t, scores[c], cutoff, 1)

        action = max(pairs, key=utility)
    else:
        raise ValueError("Unregistered policy")
    return [action], {}


def run(policy, head, cases, eligible, acquire, k, budget, seed=0, training=None, fixed=None):
    start = perf_counter()
    if not 0 < k <= len(cases) or any(set(r) != {"id", "p", "logit"} for r in cases.values()):
        raise ValueError("Invalid public pool")
    if policy in (0, 1, 2):
        head = Head(("base", "direct", "mean")[policy], {})
    if policy == 0:
        budget = 0
    tools = (D,) if policy <= 7 or policy in (18, 24) else (M,) if policy <= 12 or policy == 25 else TOOLS
    rng = Random(seed)
    session = Acquisition({c: r["p"] for c, r in cases.items()}, dict.fromkeys(tools, 1), budget, acquire)
    scores = {c: head.score(r, {}) for c, r in cases.items()}
    ties = {c: tie(c) for c in sorted(cases, key=tie)}
    seen = {c: {} for c in ties}
    legal = {c: [t for t in tools if t != M or eligible[c]] for c in ties}
    voi = None
    if policy in (7, 12, 17) and fixed is None:
        if cases.keys() & training[0].keys() or training[0].keys() != training[1].keys():
            raise ValueError("Invalid VOI roles")
        voi = EmpiricalOpportunity(*training, head)
    rounds, cache = [], {}
    while session.spent < budget:
        remaining = budget-session.spent
        if fixed is None:
            actions, meta = choose(policy, cases, scores, seen, legal, ties, k, remaining, rng, cache, voi)
        else:
            if len(rounds) == len(fixed):
                break
            actions = [(c, t) for c, t, *_ in fixed[len(rounds)]["actions"]]
            meta = {}
        if not actions:
            break
        if (len(actions) > min(remaining, 5 if 18 <= policy <= 23 else 1)
                or len({c for c, _ in actions}) != len(actions)
                or any(t not in legal[c] for c, t in actions)):
            raise ValueError("Invalid action plan")
        released = []
        for c, t in actions:
            value = session.acquire(c, t)
            legal[c] = [other for other in legal[c] if other != t]
            seen[c][t] = value
            released.append([c, t, value])
        for c, _, _ in released:
            scores[c] = head.score(cases[c], seen[c])
            if not isfinite(scores[c]) or not 0 <= scores[c] <= 1:
                raise ValueError("Nonfinite or invalid risk")
        rounds.append(dict(actions=released, updates={c: scores[c] for c, _ in actions}, **meta))
    if session.spent < budget and any(legal.values()):
        raise ValueError("Premature stop")
    queue = sorted(ties, key=lambda c: -scores[c])[:k]
    return dict(rounds=rounds, scores=scores, queue=queue, budget=budget, spent=session.spent,
                stop="budget" if session.spent == budget else "exhausted",
                queries=sum(len(PANELS[p]) for p in cache), seconds=perf_counter()-start)
