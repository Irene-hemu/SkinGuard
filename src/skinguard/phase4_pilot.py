"""Label-blind selection and request accounting for the capacity pilot."""

from .phase4_development import main_budget
from .runtime import tie


def bounded_panel(rows, n):
    """Sample a fixed set using only the already frozen screening decision and ID."""
    if type(n) is not int or n < 1:
        raise ValueError("Invalid panel size")
    negative = {}
    for row in rows:
        if row["base"] == 0:
            if row["id"] in negative:
                raise ValueError("Duplicate screening case")
            negative[row["id"]] = row
    if len(negative) < n:
        raise ValueError("Insufficient base negatives for the registered panel")
    return {case: negative[case] for case in sorted(negative, key=tie)[:n]}


def pilot_envelope(n, arms, retries, *, remaining):
    """One terminal request per arm and positive-cost actions under one campaign cap."""
    if (type(n) is not int or n < 1 or not arms or len(set(arms)) != len(arms)
            or type(retries) is not int or retries < 0 or type(remaining) is not int or remaining < 0):
        raise ValueError("Invalid pilot capacity inputs")
    k, b = main_budget(n)
    per_arm = b + 1
    ceiling = len(arms) * per_arm + retries
    return {"n": n, "k": k, "b": b, "per_arm_ceiling": per_arm, "shared_retries": retries,
            "charged_ceiling": ceiling, "fits_remaining": ceiling <= remaining}
