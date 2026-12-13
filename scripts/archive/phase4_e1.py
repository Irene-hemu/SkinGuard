"""Locked six-action numeric development control and campus SSE arm."""
import argparse
from collections import Counter
from pathlib import Path
import time

from filelock import FileLock

from phase4_value import profiles, replay
from skinguard.data import digest, load_json, write_json
from skinguard.phase4_development import Acquisition, evaluate
from skinguard.phase4_value import numeric_observation, order
from skinguard.phase4_window import NumericStream, candidates, TOOLS
from skinguard.runtime import SECOND
from skinguard.store import encode
from skinguard.vision import real_cases


def run(cases, profile, acquire, lock, binding, planner=None):
    session = Acquisition({c: r["p"] for c, r in cases.items()}, dict.fromkeys(TOOLS, 1), lock["b"], acquire)
    scores = {c: profile.predict(row, [{}])[0] for c, row in cases.items()}
    windows = []
    while session.spent < lock["b"]:
        view, actions = candidates(cases, scores, session, lock["k"], lock["b"]-session.spent)
        if not view["count"] or len(windows) >= 6:
            raise ValueError("Window capacity mismatch")
        if planner is None:
            plan = {"actions": [str(r["slot"])+r["tools"][0] for r in view["slots"][:view["count"]]],
                    "reason": "boundary", "stop": False}
        else:
            plan = planner.decide(view, len(windows), binding)
        chosen = [actions[a] for a in plan["actions"]]
        windows.append({"view": view, "decision": plan, "chosen": chosen})
        for case, tool in chosen:
            session.acquire(case, tool)
            scores[case] = profile.predict(cases[case], [session.visible(case)[1]])[0]
        if plan["stop"]:
            break
    return {"queue": order(scores)[:lock["k"]], "spent": session.spent, "windows": windows,
            "tools": dict(Counter(t for w in windows for _, t in w["chosen"]))}


def main(live):
    root, out = Path(".runtime"), Path("phase4")
    lock = load_json(out / "policies/e1_window.json")
    parent = out / "policies/window_diagnostic.json"
    bank = root / "phase4/bank_full.json"
    if digest(parent.read_bytes()) != lock["parent"] or digest(bank.read_bytes()) != load_json(parent)["bank_sha256"]:
        raise ValueError("Development lock mismatch")
    raw = load_json(bank)
    fit, dev = [{r["id"]: r for r in real_cases(root, split) if r["base"] == 0}
                for split in ("riskfit", "policy_validation")]
    if len(dev) != lock["n"] or fit.keys() & dev.keys() or raw.keys() != fit.keys() | dev.keys():
        raise ValueError("Invalid PAD pool")
    labels = {r["id"]: r["y"] for r in load_json(root / "data/truth/riskfit.json") if r["id"] in fit}
    training = {c: {t: numeric_observation(t, raw[c][t]) for t in TOOLS} for c in fit}
    heads = profiles()
    for name in ("R1", "R3"):
        heads[name].fit(fit, training, labels)

    def acquire(case, tool):
        return numeric_observation(tool, raw[case][tool])

    files = [out / "policies/e1_window.json", out / "policies/e1_system.txt", Path(__file__),
             Path("src/skinguard/phase4_window.py"), root / "models/predictions.json",
             root / "data/truth/riskfit.json"]
    binding = digest(encode([digest(p.read_bytes()) for p in files]).encode())
    traces = {"E0": run(dev, heads["R3"], acquire, lock, binding)}
    for name, rule in (("R1", "boundary"), ("C2", "fixed")):
        traces[name] = replay(dev, acquire, {SECOND: 1}, heads[name], rule, (SECOND,), lock["k"], lock["b"])
    report = {"binding": binding, "classification": lock["purpose"], "physical_forwards": 0}
    prefix = "e1_live" if live else "e1_controls"
    if live:
        if load_json(out / "llm/e1_controls.json")["binding"] != binding:
            raise ValueError("Preflight changed")
        checkpoint = root / "phase4/e1_start.json"
        if not checkpoint.exists():
            write_json(checkpoint, {"binding": binding, "opened": time.time()})
        start = load_json(checkpoint)
        if start["binding"] != binding:
            raise ValueError("Run binding changed")
        planner = NumericStream(lock, start["opened"])
        try:
            traces["E1"] = run(dev, heads["R3"], acquire, lock, binding, planner)
            report["status"] = "complete"
        except RuntimeError as exc:
            report.update(status="incomplete", failure=str(exc))
        receipts = planner.receipts()
        report["requests"] = len(receipts)
        report["receipts"] = [{k: row.get(k) for k in (
            "code", "http_status", "model_actual", "elapsed_ms", "events_seen", "stream_complete",
            "total_tokens", "reserved_tokens", "cost")} for row in receipts]
    private = root / f"phase4/{prefix}.json"
    write_json(private, {"binding": binding, "traces": traces})
    private.chmod(0o600)
    report["trace"] = digest(private.read_bytes())
    truth = {r["id"]: r["y"] for r in load_json(root / "data/truth/policy_validation.json") if r["id"] in dev}
    if truth.keys() != dev.keys():
        raise ValueError("Incomplete truth")
    for name, result in load_json(private)["traces"].items():
        report[name] = evaluate(truth, result["queue"], k=lock["k"]) | {
            "spent": result["spent"], "tools": result.get("tools", {SECOND: result["spent"]})}
    write_json(out / f"llm/{prefix}.json", report)
    print({key: value for key, value in report.items() if key != "receipts"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    with FileLock(".runtime/phase4/e1.lock", timeout=0):
        main(parser.parse_args().live)
