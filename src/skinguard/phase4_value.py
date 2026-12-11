"""Observed-mask risk and empirical value of information for offline PAD development."""
from itertools import combinations

import numpy as np

from .phase3_monet import MONET
from .risk import head
from .runtime import SECOND, STABILITY, tie


def numeric_observation(tool, observation):
    if observation["status"] != "ok":
        return None
    if tool == SECOND:
        return (observation["score"], observation["logit"])
    if tool == MONET:
        return tuple(row["raw_similarity"] for row in observation["concepts"])
    if tool == STABILITY:
        return (observation["std"], observation["max_delta"])
    raise ValueError("Unregistered tool")


def features(case, observed, mask, quality):
    x = [case["logit"]]
    if quality:
        values = case["quality"]
        x.extend((np.log1p(values["blur"]), values["over"], values["under"], values["aspect"]))
    for tool in mask:
        x.extend(observed[tool])
    return x


class RiskProfile:
    def __init__(self, mode, tools=(), *, quality=False):
        self.mode = mode
        self.tools = tuple(tools)
        self.quality = quality
        self.heads = {}

    def fit(self, cases, observed, labels):
        if self.mode != "logistic":
            return self
        for size in range(len(self.tools) + 1):
            for mask in combinations(self.tools, size):
                ids = [case for case in cases if all(observed[case].get(tool) is not None for tool in mask)]
                y = [labels[case] for case in ids]
                if min(np.bincount(y, minlength=2)) >= 5:
                    x = [features(cases[case], observed[case], mask, self.quality) for case in ids]
                    self.heads[mask] = head().fit(x, y)
        return self

    def predict(self, case, states):
        if self.mode == "base":
            return np.full(len(states), case["p"])
        if self.mode in {"direct", "mean"}:
            p = case["p"]
            return np.array([p if state.get(SECOND) is None else state[SECOND][0]
                             if self.mode == "direct" else (p + state[SECOND][0])/2 for state in states])
        results = np.full(len(states), case["p"])
        rows = {}
        for i, state in enumerate(states):
            mask = tuple(tool for tool in self.tools if state.get(tool) is not None)
            if mask not in self.heads:
                mask = ()
            rows.setdefault(mask, []).append((i, features(case, state, mask, self.quality)))
        for mask, items in rows.items():
            model = self.heads.get(mask)
            if model:
                results[[i for i, _ in items]] = model.predict_proba([x for _, x in items])[:, 1]
        return results


class EmpiricalOpportunity:
    """Training-only conditional tool outcomes estimated from nearby acquired states."""

    def __init__(self, training_cases, bank, profile):
        self.cases = training_cases
        self.bank = bank
        self.profile = profile
        self.outputs = {}

    @staticmethod
    def state(case, seen, tools):
        return [case["p"], *(v for tool in tools for v in seen[tool])]

    def after(self, case, seen, tool):
        mask = tuple(t for t in self.profile.tools if seen.get(t) is not None)
        key = (case["id"], mask, tool)
        if key in self.outputs:
            return self.outputs[key]
        ids = [i for i in self.cases if all(self.bank[i].get(t) is not None for t in (*mask, tool))]
        if not ids:
            return None
        x = np.array([self.state(self.cases[i], self.bank[i], mask) for i in ids])
        query = self.state(case, seen, mask)
        scale = np.maximum(x.std(axis=0), .01)
        nearest = np.argsort(np.square((x - query) / scale).sum(axis=1), kind="stable")[:24]
        futures = [seen | {tool: self.bank[i][tool]} for i in ids]
        predictions = self.profile.predict(case, futures)
        result = (predictions, predictions[nearest])
        self.outputs[key] = result
        return result

    def value(self, case, seen, tool, current, other_boundary, cost):
        outputs = self.after(case, seen, tool)
        if outputs is None:
            return -np.inf
        global_values, local_values = outputs
        global_gain = np.maximum(global_values - other_boundary, 0).mean()
        local_gain = np.maximum(local_values - other_boundary, 0).sum()
        expected = (local_gain + 12 * global_gain) / (len(local_values) + 12)
        return (expected - max(0., current - other_boundary)) / cost


def order(scores):
    return sorted(scores, key=lambda case: (-scores[case], tie(case)))
