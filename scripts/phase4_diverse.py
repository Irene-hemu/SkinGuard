"""Single locked intervention for observationally indistinguishable candidate slots."""
from collections import Counter
from pathlib import Path

from phase4_value import profiles
from skinguard.data import digest, load_json, write_json
from skinguard.phase4_development import Acquisition, evaluate
from skinguard.phase4_value import numeric_observation, order
from skinguard.phase4_window import TOOLS
from skinguard.runtime import SECOND
from skinguard.store import encode
from skinguard.vision import real_cases


def shortlist(cases, session, scores, lock):
    ranked = order(scores)
    cutoff = scores[ranked[lock["k"]-1]]
    eligible, unique, keys = [], [], set()
    for case in sorted(ranked, key=lambda c: abs(scores[c]-cutoff)):
        _, seen = session.visible(case)
        tools = tuple(t for t in TOOLS if t not in seen)
        if not tools:
            continue
        row = {"base": round(float(cases[case]["p"]), 2), "risk": round(float(scores[case]), 2),
               "tools": [TOOLS[t] for t in tools]}
        if seen.get(SECOND) is not None:
            row["dino"] = round(float(seen[SECOND][0]), 2)
        key = encode(row)
        if key not in keys:
            unique.append(len(eligible))
            keys.add(key)
        eligible.append((case, tools, row))
        if len(eligible) == lock["pool"]:
            break
    priority = unique + [i for i in range(len(eligible)) if i not in unique]
    slots, actions = [], {}
    for slot, idx in enumerate(sorted(priority[:lock["width"]]), 1):
        case, tools, row = eligible[idx]
        slots.append(row | {"slot": slot})
        for tool in tools:
            actions[str(slot)+TOOLS[tool]] = (case, tool)
    remaining = lock["b"] - session.spent
    return {"slots": slots, "remaining": remaining, "count": min(remaining, lock["width"], len(actions)),
            "cutoff": round(float(cutoff), 2)}, actions


def experiment(planner=None):
    root, out = Path(".runtime"), Path("phase4")
    path = out / "policies/diverse_window.json"
    lock = load_json(path)
    files = [out / "policies/e1_window.json", out / "policies/e1_system.txt", Path("scripts/phase4_e1.py"),
             Path("src/skinguard/phase4_window.py"), root / "models/predictions.json",
             root / "data/truth/riskfit.json"]
    if digest(encode([digest(p.read_bytes()) for p in files]).encode()) != lock["parent_binding"]:
        raise ValueError("Changed parent")
    bank = root / "phase4/bank_full.json"
    if digest(bank.read_bytes()) != load_json(out / "policies/window_diagnostic.json")["bank_sha256"]:
        raise ValueError("Wrong bank")
    raw = load_json(bank)
    fit, dev = [{r["id"]: r for r in real_cases(root, split) if r["base"] == 0}
                for split in ("riskfit", "policy_validation")]
    if fit.keys() & dev.keys() or len(dev) != lock["n"] or raw.keys() != fit.keys() | dev.keys():
        raise ValueError("Wrong pool")
    labels = {r["id"]: r["y"] for r in load_json(root / "data/truth/riskfit.json") if r["id"] in fit}

    def acquire(case, tool):
        return numeric_observation(tool, raw[case][tool])

    training = {c: {t: acquire(c, t) for t in TOOLS} for c in fit}
    profile = profiles()["R3"].fit(fit, training, labels)
    scores = {c: profile.predict(row, [{}])[0] for c, row in dev.items()}
    session = Acquisition({c: r["p"] for c, r in dev.items()}, dict.fromkeys(TOOLS, 1), lock["b"], acquire)
    binding = digest(path.read_bytes()+Path(__file__).read_bytes())
    windows, tied = [], 0
    while session.spent < lock["b"]:
        view, actions = shortlist(dev, session, scores, lock)
        rows = Counter(encode({k:v for k,v in r.items() if k != "slot"}) for r in view["slots"])
        tied += sum(n for n in rows.values() if n > 1)
        if len(view["slots"]) != 6 or len(windows) >= 6:
            raise ValueError("Window bounds")
        if planner is None:
            plan = {"actions": [str(r["slot"])+r["tools"][0] for r in view["slots"][:view["count"]]],
                    "reason": "boundary", "stop": False}
        else:
            plan = planner.decide(view, len(windows), binding)
        chosen = [actions[a] for a in plan["actions"]]
        windows.append({"view": view, "decision": plan, "chosen": chosen})
        for case, tool in chosen:
            session.acquire(case, tool)
            scores[case] = profile.predict(dev[case], [session.visible(case)[1]])[0]
        if plan["stop"]:
            break
    prefix = "diverse_control" if planner is None else "diverse_live"
    private = root / f"phase4/{prefix}.json"
    write_json(private, {"binding": binding, "windows": windows, "queue": order(scores)[:lock["k"]]})
    private.chmod(0o600)
    truth = {r["id"]: r["y"] for r in load_json(root / "data/truth/policy_validation.json") if r["id"] in dev}
    if truth.keys() != dev.keys():
        raise ValueError("Incomplete development truth")
    metrics = evaluate(truth, load_json(private)["queue"], k=lock["k"])
    result = metrics | {"binding": binding, "lock": digest(path.read_bytes()), "trace": digest(private.read_bytes()),
                        "spent": session.spent, "windows": len(windows), "tied_slots": tied,
                        "tools": dict(Counter(t for w in windows for _,t in w["chosen"]))}
    if planner is None:
        result["gate"] = tied < 22 and metrics["captured_fn"] >= 6
        write_json(out / "llm/diverse_control.json", result)
    return result


if __name__ == "__main__":
    print(experiment())
