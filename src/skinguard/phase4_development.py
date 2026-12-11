"""Group isolation and budgeted execution for Phase 4 development replays."""
from math import floor

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .runtime import SEED, tie

DEV_ROLES = ("base_train", "base_calibration", "riskfit", "policy_validation")


def verify_roles(roles):
    """Reject cases, patients or historical all-views duplicate components crossing roles."""
    for field in ("id", "patient", "cluster"):
        membership = {}
        for role, rows in roles.items():
            for row in rows:
                value = row[field]
                if not value or membership.setdefault(value, role) != role:
                    raise ValueError(f"{field} crosses roles or is missing: {role}")


def group_folds(rows, outcomes, count=4):
    ordered = sorted(rows, key=lambda row: tie(row["id"]))
    labels = [outcomes[row["id"]] for row in ordered]
    groups = [row["cluster"] for row in ordered]
    splitter = StratifiedGroupKFold(count, shuffle=True, random_state=SEED)
    result = {}
    partitions = {}
    for fold, (_, held) in enumerate(splitter.split(np.zeros(len(ordered)), labels, groups)):
        partitions[fold] = [ordered[i] for i in held]
        result.update({ordered[i]["id"]: fold for i in held})
    verify_roles(partitions)
    if len(result) != len(rows):
        raise ValueError("Incomplete or duplicate cross-fitting assignment")
    return result


def main_budget(n):
    return floor(n / 5), floor(n / 2)


def evaluate(truth, queue, *, k):
    """Score a finalized review queue against separate initial-negative truth."""
    if len(queue) != k or not 0 <= k <= len(truth) or len(set(queue)) != k:
        raise ValueError("Review queue must fill K without duplicates")
    if not set(queue).issubset(truth) or any(y not in (0, 1) for y in truth.values()):
        raise ValueError("Review queue and truth must use the fixed negative pool")
    captured = sum(truth[case] for case in queue)
    fn = sum(truth.values())
    return {"n": len(truth), "k": k, "reviewed": len(queue), "initial_fn": fn,
            "captured_fn": captured, "residual_fn": fn - captured,
            "capture": captured / fn if fn else None, "precision": captured / k if k else None}


class Acquisition:
    """Budget and reveal acquired observations. The policy reads only visible()."""

    def __init__(self, base, costs, budget, execute):
        if budget < 0 or any(cost <= 0 for cost in costs.values()):
            raise ValueError("Budget must be nonnegative and tool costs positive")
        self._base = dict(base)
        self._costs = dict(costs)
        self._budget = budget
        self._execute = execute
        self._observations = {case: {} for case in base}
        self.spent = 0

    def visible(self, case):
        return self._base[case], self._observations[case].copy()

    def acquire(self, case, tool):
        cost = self._costs.get(tool)
        if (case not in self._base or cost is None or self.spent + cost > self._budget
                or tool in self._observations[case]):
            raise ValueError("Unknown, repeated or unaffordable observation")
        self.spent += cost
        # Reserve the observation before execution. A failure does not refund its
        # attempted work or make an uncontrolled retry eligible.
        self._observations[case][tool] = None
        self._observations[case][tool] = self._execute(case, tool)
        return self._observations[case][tool]
