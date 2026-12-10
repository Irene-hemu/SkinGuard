"""Run state, deterministic scheduling, and immutable base predictions."""
from copy import deepcopy
from hashlib import sha256
from math import ceil, floor

from .store import Problem, encode, uid

SECOND = "predict_second_model"
STABILITY = "stability_probe"
CROP = "lesion_crop_probe"
COST = {SECOND: 1, STABILITY: 3, CROP: 1}
SEED = 20261210


def tie(case_id):
    return sha256(f"{SEED}:{case_id}".encode()).hexdigest()


def demo_cases():
    cases = []
    for i in range(16):
        score = round(0.08 + (i * 17 % 67) / 100, 2) if i != 15 else None
        cases.append({
            "id": f"demo-{i:02}", "p": score,
            "base": None if score is None else int(score >= 0.58),
            "risk": score, "observations": {}, "quality": {"exposure": i % 4 / 20},
            "roi": None, "excluded": [], "stale": [],
        })
    return cases


def make_run(mode, cases, ratio, multiplier, policy, **metadata):
    negative = sorted((case["id"] for case in cases if case["base"] == 0), key=tie)
    return {
        "id": uid(), "mode": mode, "status": "draft", "revision": 0, "cases": cases,
        "policy": policy, "k": ceil(len(negative) * ratio), "budget": floor(len(negative) * multiplier),
        "ratio": ratio, "multiplier": multiplier, "spent": 0, "negative": negative, "cursor": 0,
        "attempts": 0, "execution": None, "parent_id": None, "human_modified": False,
        "superseded": False, "sealed": False, **metadata,
    }


def summary(run):
    return {key: value for key, value in run.items() if key not in {"cases", "negative", "execution"}}


def queues(run):
    cases = run["cases"]
    negative = [c for c in cases if c["base"] == 0]
    negative.sort(key=lambda c: (-c["risk"], tie(c["id"])))
    if run["policy"] == "B0":
        negative.sort(key=lambda c: tie(f'{run.get("random_seed", 0)}:{c["id"]}'))
    return {
        "reviews": negative[:run["k"]], "remaining": negative[run["k"]:],
        "positive": [c for c in cases if c["base"] == 1],
        "unscored": [c for c in cases if c["base"] is None],
    }


def choose(run, case, candidates, gain=None):
    policy = run["policy"]
    if policy in {"B0", "B1", "B2"} or not candidates:
        return None
    if policy == "A" and run["mode"] == "demo" and run.get("stub_requests", 0) < 100:
        from .policy import context, synthetic_decision, validate_decision
        visible = context(case,run,candidates)
        selected = candidates[0]
        raw = synthetic_decision(visible,selected)
        run["stub_requests"] = run.get("stub_requests", 0) + 1
        try:
            decision = validate_decision(raw,visible)
            case["policy_decision"] = decision
            return decision["action_id"]
        except ValueError:
            case["policy_status"] = "fallback_rule"
    if policy == "B4":
        return min(candidates, key=lambda a: tie(f'{case["id"]}:{a}:{run["cursor"]}'))
    if policy == "B5" and gain is not None:
        scores = [(gain(case, action) / COST[action], action) for action in candidates]
        score, action = max(scores)
        return action if score > 0 else None
    return candidates[0]


def reserve(run, gain=None, capabilities=None):
    """Reserve before doing work. Every candidate has at most two scheduled visits."""
    if run["execution"]:
        return run["execution"]
    total = len(run["negative"])
    cases = {case["id"]: case for case in run["cases"]}
    capabilities = list(capabilities) if capabilities is not None else [SECOND, STABILITY, CROP]
    while run["cursor"] < total * 2 and run["attempts"] < 2000:
        case = cases[run["negative"][run["cursor"] % total]]
        run["cursor"] += 1
        if case.get("visual_stopped") and not case.get("next_action"):
            continue
        actions = [a for a in capabilities if a not in case["observations"]
                   and COST[a] <= run["budget"] - run["spent"] and (a != CROP or case["roi"])]
        forced_action = case.pop("next_action", None)
        if forced_action == "stop":
            action = None
        else:
            action = forced_action if forced_action in actions else choose(run, case, actions, gain)
        if action is None or action == "stop":
            case["visual_stopped"] = True
            continue
        execution = {"id": uid(), "case_id": case["id"], "action": action, "cost": COST[action]}
        run["spent"] += execution["cost"]
        run["attempts"] += 1
        run["execution"] = execution
        return execution
    return None


def transition(run, operation, details):
    if details.get("expected_revision") != run["revision"]:
        raise Problem("STALE_REVISION", "页面版本已变更，请刷新")
    if run["sealed"] or run["superseded"]:
        raise Problem("READ_ONLY", "该轨迹已封存或已分支")
    status = run["status"]
    allowed = {
        "start": {"draft"}, "pause": {"running", "queued", "stepping"}, "step": {"paused"},
        "resume": {"paused"}, "cancel": {"draft", "queued", "running", "paused", "stepping", "pausing"},
        "branch": {"paused"}, "seal": {"completed"},
    }
    if status not in allowed.get(operation, set()):
        raise Problem("INVALID_TRANSITION", "当前状态不支持此操作")
    run["revision"] += 1
    if operation == "branch":
        if not details.get("reason"):
            raise Problem("REASON_REQUIRED", "请输入分支原因", 400)
        child = deepcopy(run)
        child.update(id=uid(), parent_id=run["id"], human_modified=True, superseded=False,
                     branch_reason=str(details["reason"])[:400])
        if "case_id" in details:
            case = next((c for c in child["cases"] if c["id"] == details["case_id"]), None)
            if case is None:
                raise Problem("NOT_FOUND", "找不到病例", 404)
            roi = details.get("roi")
            if roi is not None:
                if (not isinstance(roi, list) or len(roi) != 4
                        or not all(isinstance(n, (int, float)) and not isinstance(n, bool) for n in roi)
                        or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
                    raise Problem("ROI_INVALID", "ROI 必须是图中有效矩形", 400)
                case["roi"] = roi
                case["exploratory_roi"] = True
                if CROP in case["observations"]:
                    case["stale"].append(dict(case["observations"].pop(CROP), status="stale"))
            rejected = details.get("exclude")
            if rejected:
                if rejected not in case["observations"]:
                    raise Problem("NO_OBSERVATION", "只能排除已经获得的证据", 400)
                case["excluded"] = sorted(set(case["excluded"]) | {rejected})
                case["stale"].append(dict(case["observations"][rejected], status="stale"))
            if details.get("next_action"):
                action = details["next_action"]
                if action not in {*COST, "stop"} or case["base"] != 0:
                    raise Problem("INVALID_ACTION", "只能选择初始阴性的已注册工具", 400)
                case["next_action"] = action
                next_visit = child["cursor"] % len(child["negative"])
                remaining = child["negative"][next_visit:]
                if case["id"] in remaining:
                    remaining.remove(case["id"])
                    child["negative"][next_visit:] = [case["id"], *remaining]
            case["risk"] = case["p"]
            case["risk_model"] = "fallback_base"
        run["superseded"] = True
        return child
    if operation == "seal":
        run["sealed"] = True
        run["seal_hash"] = sha256(encode(run).encode()).hexdigest()
    elif operation == "pause":
        run["status"] = "pausing" if run["execution"] else "paused"
    else:
        run["status"] = {"start": "queued", "step": "stepping", "resume": "queued",
                         "cancel": "canceled"}[operation]
    return run
