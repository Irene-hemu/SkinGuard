"""Matched global candidates for the exploratory Phase 3 allocation study."""

from .runtime import COST, SECOND, STABILITY, tie


VISUAL_TOOLS = (SECOND, STABILITY)
MAX_CANDIDATES = 12


def global_candidates(run, tools=VISUAL_TOOLS):
    """Use current scores, budget and observation masks to shortlist pairs."""
    ordered = sorted(
        (case for case in run["cases"] if case["base"] == 0),
        key=lambda case: (-case["risk"], tie(case["id"])),
    )
    if not ordered or not run["k"]:
        return []
    boundary = ordered[min(run["k"], len(ordered)) - 1]["risk"]
    remaining = run["budget"] - run["spent"]
    ranked = [
        (case, rank, [tool for tool in tools
                      if tool in COST and COST[tool] <= remaining and tool not in case["observations"]])
        for rank, case in enumerate(ordered, 1)
    ]
    eligible = [row for row in ranked if row[2]]
    pools = (
        sorted(eligible, key=lambda row: (abs(row[0]["risk"] - boundary), row[1])),
        eligible,
        sorted(eligible, key=lambda row: tie(row[0]["id"])),
    )
    shortlist = {}
    for pool in pools:
        for case, rank, actions in pool[:2]:
            for tool in actions:
                key = (case["id"], tool)
                shortlist.setdefault(key, {
                    "candidate_id": f'c_{run["revision"]}_{len(shortlist):02d}',
                    "case_id": case["id"], "tool_id": tool,
                    "cost": COST[tool], "rank": rank, "risk": case["risk"],
                    "boundary_distance": abs(case["risk"] - boundary),
                })
    return list(shortlist.values())[:MAX_CANDIDATES]


def select_candidate(options, strategy, seed, *, revision=0):
    if not options:
        return None
    priorities = {
        "Fixed-first": lambda item: tie(item["case_id"]),
        "High-risk": lambda item: item["rank"],
        "Boundary": lambda item: (item["boundary_distance"], item["rank"]),
        "Random": lambda item: tie(f'{seed}:{revision}:{item["case_id"]}:{item["tool_id"]}'),
    }
    return min(options, key=lambda item: (priorities[strategy](item), item["cost"], item["candidate_id"]))


def validate_action(run, candidate_id, tools=VISUAL_TOOLS):
    return next((item for item in global_candidates(run, tools) if item["candidate_id"] == candidate_id), None)
