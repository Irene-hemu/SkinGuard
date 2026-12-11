"""Shared Phase 4 action/evidence interface, built and evaluated locally."""

from math import isfinite


def matched_views(plan, *, reviewed_actions):
    """E2 masks retrieval; E4 and E5 see the same reviewed action references.

    The reviewed mapping is an explicit prerequisite, keyed by source ID,
    frozen corpus version and question intent. An empty mapping admits no
    literature-driven action. Returned views are for the local evaluator.
    """
    hypothesis = plan["hypothesis"]
    ordered = plan["candidates"]
    all_ids = [action["action_id"] for action in ordered]
    if len(all_ids) != len(set(all_ids)) or tuple(all_ids) != tuple(hypothesis["allowed_check_candidates"]):
        raise ValueError("Stale or duplicate candidate set")
    ready = [action for action in ordered if action["availability"] == "ready"]
    candidates = [{"action_id": action["action_id"], "tool": action["tool"]} for action in ready]
    refs = []
    used = set()
    for source in plan["retrieval"]["evidence"]:
        key = (source["source_id"], source["source_version"], hypothesis["query_intent"])
        tools = reviewed_actions.get(key, ())
        supported = [a["action_id"] for a in candidates if a["tool"] in tools]
        ref = source["evidence_id"]
        if supported:
            if ref in used:
                raise ValueError("Duplicate reviewed evidence ID")
            used.add(ref)
            refs.append({"evidence_id": ref, "allowed_action_ids": supported})
    shared = {"query_intent": hypothesis["query_intent"], "candidates": candidates}
    return {"E2": shared | {"evidence": []}, "E4": shared | {"evidence": refs},
            "E5": shared | {"evidence": refs}}


def select_e5(view, voi):
    """Choose a reviewed executable action using locked, cost-normalized VOI."""
    candidates = {row["action_id"] for row in view["candidates"]}
    if not voi.keys() <= candidates or any(not isfinite(value) for value in voi.values()):
        raise ValueError("Invalid VOI for the current candidate set")
    admissible = {}
    for ref in view["evidence"]:
        for action in ref["allowed_action_ids"]:
            if action not in candidates:
                raise ValueError("Reviewed action no longer appears in the candidate set")
            admissible.setdefault(action, []).append(ref["evidence_id"])
    ranked = [(value, action) for action, value in voi.items() if action in admissible and value > 0]
    if not ranked:
        return {"action_id": "stop", "evidence_ids": []}
    _, action = min(ranked, key=lambda row: (-row[0], row[1]))
    return {"action_id": action, "evidence_ids": sorted(admissible[action])}
