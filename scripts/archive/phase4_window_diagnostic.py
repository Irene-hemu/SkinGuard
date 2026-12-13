"""Measure lost feedback and actual retrieval diversity before reserving any API calls."""
from collections import Counter
from pathlib import Path

from phase4_value import profiles, replay
from skinguard.data import digest, load_json, write_json
from skinguard.phase4_development import Acquisition, evaluate
from skinguard.phase4_medical import fetch_evidence, make_hypothesis
from skinguard.phase4_value import numeric_observation, order
from skinguard.vision import real_cases


def run_windows(cases, profile, acquire, lock, width, sources):
    k, budget = lock["k"], lock["b"]
    session = Acquisition({c: row["p"] for c, row in cases.items()},
                          dict.fromkeys(profile.tools, 1), budget, acquire)
    scores = {c: profile.predict(row, [{}])[0] for c, row in cases.items()}
    windows = []
    while session.spent < budget:
        ranked = order(scores)
        cutoff = scores[ranked[k-1]]
        candidates = []
        for case in sorted(ranked, key=lambda c: abs(scores[c] - cutoff)):
            _, seen = session.visible(case)
            tools = [tool for tool in profile.tools if tool not in seen]
            if not tools:
                continue
            observations = {tool: {"status": "ok", "score": value[0]}
                            for tool, value in seen.items() if value is not None}
            hypothesis = make_hypothesis(cases[case] | {"observations": observations, "excluded": []})
            intent = hypothesis.query_intent
            if intent not in sources:
                status, records, requests, _ = fetch_evidence(hypothesis)
                sources[intent] = {"status": status, "requests": requests,
                                   "ids": sorted({r.source_id for r in records})}
            candidates.append({"case": case, "tools": tools, "intent": intent})
            if len(candidates) == lock["candidate_cases"]:
                break
        actions = [(row["case"], row["tools"][0]) for row in candidates[:min(width, budget-session.spent)]]
        if not actions:
            raise ValueError("Unexpected exhaustion of eligible cases")
        windows.append({"candidates": candidates, "actions": actions})
        for case, tool in actions:
            session.acquire(case, tool)
            scores[case] = profile.predict(cases[case], [session.visible(case)[1]])[0]
    return {"windows": windows, "queue": order(scores)[:k], "spent": session.spent}


def main():
    root = Path(".runtime")
    path = Path("phase4/policies/window_diagnostic.json")
    lock = load_json(path)
    bank_path = root / "phase4/bank_full.json"
    if digest(bank_path.read_bytes()) != lock["bank_sha256"]:
        raise ValueError("Bank mismatch")
    raw = load_json(bank_path)
    fit, dev = [{r["id"]: r for r in real_cases(root, split) if r["base"] == 0}
                for split in ("riskfit", "policy_validation")]
    if len(dev) != lock["n"] or fit.keys() & dev.keys() or raw.keys() != fit.keys() | dev.keys():
        raise ValueError("Development pool mismatch")
    labels = {r["id"]: r["y"] for r in load_json(root / "data/truth/riskfit.json") if r["id"] in fit}
    training = {c: {t: numeric_observation(t, obs) for t, obs in raw[c].items()} for c in fit}

    def acquire(case, tool):
        return numeric_observation(tool, raw[case][tool])

    traces, sources = {}, {}
    for name in lock["controls"]:
        profile = profiles()[name].fit(fit, training, labels)
        reference = replay(dev, acquire, dict.fromkeys(profile.tools, 1), profile,
                           "boundary", profile.tools, lock["k"], lock["b"])
        for width in (1, lock["window"]):
            result = run_windows(dev, profile, acquire, lock, width, sources)
            if width == 1:
                actions = [w["actions"][0] for w in result["windows"]]
                if reference["queue"] != result["queue"] or actions != [a[:2] for a in reference["trace"]]:
                    raise ValueError("Stepwise control drift")
            traces[f"{name}_w{width}"] = result
    private = root / "phase4/window_diagnostic.json"
    write_json(private, {"traces": traces, "sources": sources, "lock": digest(path.read_bytes())})
    private.chmod(0o600)
    truth = {r["id"]: r["y"] for r in load_json(root / "data/truth/policy_validation.json") if r["id"] in dev}
    if truth.keys() != dev.keys():
        raise ValueError("Incomplete truth")
    report = {"lock": digest(path.read_bytes()), "trace": digest(private.read_bytes()),
              "api_attempts": 0, "physical_forwards": 0, "classification": lock["purpose"],
              "retrieval": {intent: {"sources": len(row["ids"]), "requests": row["requests"],
                                     "status": row["status"]} for intent, row in sources.items()}}
    for name, result in load_json(private)["traces"].items():
        windows = result["windows"]
        diversity = [len({tuple(sources[c["intent"]]["ids"]) for c in w["candidates"]}) for w in windows]
        report[name] = evaluate(truth, result["queue"], k=lock["k"]) | {
            "windows": len(windows), "spent": result["spent"],
            "distinct_source_sets_per_window_histogram": dict(Counter(diversity)),
            "tools": dict(Counter(t for w in windows for _, t in w["actions"]))}
    write_json(Path("phase4/llm/window_diagnostic.json"), report)
    print(report)


if __name__ == "__main__":
    main()
