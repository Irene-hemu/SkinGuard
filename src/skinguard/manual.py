"""Explicit one-action override for a paused human branch."""
from .runtime import COST,CROP
from .store import Problem,uid


def configure_override(child, case_id, action, allowed):
    if not action:
        return
    case = next((c for c in child["cases"] if c["id"] == case_id),None)
    if case is None or case["base"] != 0:
        raise Problem("INVALID_ACTION","改选动作需要有效的初始阴性病例")
    case.pop("next_action",None)
    if action != "stop" and (
        action not in allowed or action in case["observations"] or len(case["observations"]) >= 2
        or child["attempts"] >= 2000 or COST[action] > child["budget"]-child["spent"] or (action == CROP and not case["roi"])
    ):
        raise Problem("INVALID_ACTION","改选动作不可用、已经执行，或超出剩余预算")
    if action == "stop":
        case["visual_stopped"] = True
    else:
        child["priority_action"] = {"case_id":case_id,"action":action}


def reserve_override(run):
    pending = run.pop("priority_action",None)
    if pending is None:
        return None
    cost = COST[pending["action"]]
    if run["spent"]+cost > run["budget"] or run["attempts"] >= 2000:
        raise Problem("BUDGET_EXHAUSTED","改选动作已超出预算")
    execution = {"id":uid(),"cost":cost,**pending}
    run["spent"] += cost
    run["attempts"] += 1
    run["execution"] = execution
    return execution
