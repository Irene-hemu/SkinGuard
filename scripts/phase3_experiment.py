"""Locked Phase 3 PAD replay and resumable H2-R. Run from the project root."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from pathlib import Path
import time

from phase2_experiment import flat, run_receipt, summary
from phase2_llm import report_receipts
from skinguard.data import digest, load_json, write_json
from skinguard.evaluation import paired_interval
from skinguard.phase2 import action_candidates, initial_run, observed_score, reserve_action, run_policy
from skinguard.phase3_policy import VISUAL_TOOLS, global_candidates, select_candidate
from skinguard.runtime import COST, SECOND, STABILITY, queues
from skinguard.store import encode, uid
from skinguard.vision import real_cases, real_tool


ROOT = Path(".runtime")
OUT = Path("phase3")
LOCK = OUT / "experiment_lock.json"
INPUTS = (
    "phase2/authorized_lock.json", "phase2/policies/selected_policy.json",
    "configs/decision_policy_system.md", "configs/policy_decision.schema.json",
    "configs/runtime_context.schema.json", "src/skinguard/phase2.py",
    "src/skinguard/phase3_policy.py", "src/skinguard/risk.py",
    "scripts/phase3_experiment.py", ".runtime/models/predictions.json", ".runtime/models/base.joblib",
    ".runtime/models/second.joblib",
)
FIXED = ("Fixed-first", "Boundary", "High-risk")
RANDOM_SEEDS = tuple(range(20))
RATIO = .2
MULTIPLIERS = (0., .25, .5, 1.)


def fingerprint(paths):
    return {name: digest(Path(name).read_bytes()) for name in paths}


def read_lock(lock_file, paths):
    lock = load_json(lock_file)
    if lock["input_sha256"] != fingerprint(paths):
        raise RuntimeError(f"{lock_file.name}: input fingerprint mismatch")
    return lock, digest(lock_file.read_bytes())


def run_global(cases, strategy, multiplier, seed=0):
    run = initial_run(ROOT, cases, "Boundary", RATIO, multiplier, seed=seed)
    run.update(policy=strategy, phase=3, split=cases[0]["split"], candidate_coverage=[])
    by_id = {case["id"]: case for case in run["cases"]}
    while (options := global_candidates(run)):
        choice = select_candidate(options, strategy, seed, revision=run["revision"])
        action = choice["tool_id"]
        case = by_id[choice["case_id"]]
        run["candidate_coverage"].append({
            "pairs": len(options), "cases": len({item["case_id"] for item in options}),
            "tools": sorted({item["tool_id"] for item in options}), "chosen": action,
        })
        execution = {"id": uid(), "case_id": case["id"], "action": action, "cost": COST[action]}
        run["spent"] += COST[action]
        run["attempts"] += 1
        execute(run, case, execution)
    return seal(run)


def execute(run, case, execution):
    action = execution["action"]
    result = real_tool(ROOT, case, action)
    case["observations"][action] = execution | result
    case["risk"] = observed_score(ROOT, case, run["policy"])
    run["execution"] = None
    run["revision"] += 1


def seal(run):
    run.update(status="completed", sealed=True)
    run["seal_hash"] = digest(encode(run).encode())
    return run


def observation_set(run):
    return {(case["id"], tool) for case in run["cases"] for tool in case["observations"]}


def stats(run, truth):
    return flat(summary(run, truth)) | {
        "k": run["k"], "tool_counts": dict(Counter(tool for _, tool in observation_set(run))),
        "steps_multiple_cases": sum(entry["cases"] > 1 for entry in run.get("candidate_coverage", [])),
        "steps_multiple_tools": sum(len(entry["tools"]) > 1 for entry in run.get("candidate_coverage", [])),
    }


def grid(cases, split, name, config_hash):
    identity = digest(encode([(case["id"],case["base"],case["p"]) for case in cases]).encode())
    directory = ROOT / "phase3" / "sealed" / split / config_hash
    multipliers = (.5,) if split == "policy_validation" else MULTIPLIERS
    runs = {}
    for multiplier in multipliers:
        for strategy, seed in [(name, 0) for name in FIXED] + [("Random", seed) for seed in RANDOM_SEEDS]:
            recipe = [name, strategy, seed, multiplier]
            if name == "historical":
                make = lambda: run_policy(ROOT, cases, strategy, RATIO, multiplier, tools=(SECOND,), seed=seed)
            else:
                make = lambda: run_global(cases, strategy, multiplier, seed=seed)
            runs[(strategy, multiplier, seed)] = run_receipt(directory, recipe, identity, config_hash, make)
    return runs


def develop_and_freeze():
    if LOCK.exists():
        read_lock(LOCK, INPUTS)
        return
    files = fingerprint(INPUTS)
    cases = real_cases(ROOT, "policy_validation")
    hashes = digest(encode(files).encode())
    runs = grid(cases, "policy_validation", "global", hashes)
    truth = load_json(ROOT / "data/truth/policy_validation.json")
    development = {strategy: stats(runs[(strategy, .5, 0)], truth) for strategy in FIXED}
    comparator = max(FIXED, key=lambda k: (development[k]["captured_fn"], -development[k]["spent"], k))
    write_json(OUT / "results/h3_global_development.json", development)
    write_json(LOCK, {
        "version": "phase3-local-v1", "exploratory_previously_unblinded": True,
        "input_sha256": files, "fixed_pad": {"negative": 125, "original_fn": 15, "k": 25, "main_b": 62},
        "h2": {"algorithm": "phase2 LLM lead choice", "comparator": "Shortlist-fixed",
               "budget_multiplier": .5, "k_ratio": RATIO, "min_gain_pp": 3},
        "h3": {"historical_comparator": "High-risk", "global_comparator": comparator,
               "multipliers": MULTIPLIERS, "random_seeds": RANDOM_SEEDS,
               "candidate_pairs": 12, "tools": VISUAL_TOOLS,
               "h3_global_remote": "requires authorization for multi-case requests"},
        "h5": {"formal_evaluation": "gated by reviewer validation and remote data authorization"},
    })


def evaluate_local():
    lock, lock_hash = read_lock(LOCK, INPUTS)
    split = "internal_test"
    cases = real_cases(ROOT, split, formal=True)
    identity = digest(encode([(case["id"], case["base"], case["p"]) for case in cases]).encode())
    directory = ROOT / "phase3/sealed" / split / lock_hash
    runs = {key: grid(cases, split, key, lock_hash) for key in ("historical", "global")}
    matched = run_receipt(directory, ["h2-matched",RATIO,.5], identity, lock_hash,
                          lambda: run_policy(ROOT, cases, "Shortlist-fixed", RATIO, .5))
    refs = {
        (policy, multiplier): run_receipt(
            directory, ["reference", policy, multiplier], identity, lock_hash,
            lambda: run_policy(ROOT, cases, policy, RATIO, multiplier),
        ) for policy in ("B1", "C2", "C3") for multiplier in MULTIPLIERS
    }
    truth = load_json(ROOT / "data/truth/internal_test.json")
    table = {
        name: [stats(run, truth) | {"seed": seed} for (_, _, seed), run in arms.items()]
        for name, arms in runs.items()
    }
    comparisons = {}
    for name, arms in runs.items():
        comparator = lock["h3"][name + "_comparator"]
        comparisons[name] = {
            strategy: paired_interval(arms[(strategy, .5, 0)], arms[(comparator, .5, 0)], truth, repeats=2200)
            for strategy in FIXED if strategy != comparator
        }
    write_json(OUT / "results/h3_local.json", {
        "lock_sha256": lock_hash, "h3": table, "paired": comparisons,
        "references": [stats(run, truth) for run in refs.values()],
        "h2_matched": stats(matched, truth), "remote_global_status": "not_run",
    })


@contextmanager
def exclusive_cli(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def write_h2_status(run, state_path, settings, *, error=None, diagnostics=None):
    write_json(state_path, run)
    receipts = run["llm_receipts"] + ([diagnostics] if diagnostics else [])
    public = report_receipts(receipts)
    public.update(successfully_resolved_decisions=len(run["llm_receipts"]),
                  logical_visual_cost=run["spent"])
    public["stream"] = {
        field: [receipt[field] for receipt in receipts if receipt.get(field) is not None]
        for field in ("http_status", "stream_complete", "time_to_first_token_ms", "elapsed_ms", "events_seen")
    }
    output = {
        "status": run["status"], "failure_code": error, "counts": public,
        "split": run["split"], "phase3_lock_sha256": settings["lock_sha256"],
        "no_fallback": True, "k": run["k"], "budget": run["budget"],
    }
    if run["sealed"]:
        split = run["split"]
        cases = real_cases(ROOT, split, formal=True)
        matched = run_policy(ROOT, cases, "Shortlist-fixed", RATIO, run["multiplier"])
        truth = load_json(ROOT / "data/truth" / f"{split}.json")
        top = lambda item: {case["id"] for case in queues(item)["reviews"]}
        observed, baseline = observation_set(run), observation_set(matched)
        output.update(
            live=stats(run, truth), matched=stats(matched, truth),
            paired=paired_interval(run, matched, truth, repeats=2200),
            top_k_overlap=len(top(run) & top(matched)),
            observations_common=len(observed & baseline),
            observations_only_live=len(observed - baseline),
            observations_only_matched=len(baseline - observed),
        )
    write_json(OUT / "results/h2_stream.json", output)


def run_h2(*, resume=False):
    from skinguard.phase2_provider import LivePolicy
    _, lock_hash = read_lock(LOCK, INPUTS)
    remote, remote_hash = read_lock(OUT / "llm/stream_lock.json", STREAM_INPUTS)
    if lock_hash != remote["parent_local_lock"]:
        raise RuntimeError("H2 lock parent mismatch")
    split = "internal_test"
    path = ROOT / "phase3" / "live_h2" / remote_hash / "checkpoint.json"
    with exclusive_cli(path.with_suffix(".lock")):
        run = load_json(path) if path.exists() else initial_run(
            ROOT, real_cases(ROOT, split, formal=True), "LLM", RATIO, .5)
        run["split"] = split
        if run["sealed"]:
            return
        if run["status"] in {"paused", "incomplete"} and not resume:
            raise RuntimeError("H2 has an existing checkpoint. Use h2-resume to continue it.")
        run["status"] = "running"
        settings = {"lock_sha256": remote_hash}
        write_h2_status(run, path, settings)
        client = LivePolicy(
            ROOT, remote["namespace"], request_cap=remote["max_attempts"],
            authorized=True, streaming=True, max_rate_limit_retries=1, pause_on_api_failure=True,
        )
        while (options := action_candidates(run, VISUAL_TOOLS, shortlist=True)):
            case, allowed = options[0]
            action, receipt = client.choose(case, run, allowed)
            if receipt["status"] != "ok":
                if receipt["code"] in {"API_COOLING_DOWN", "API_QUEUE_BUSY", "API_MIN_INTERVAL"}:
                    until = receipt.get("next_allowed_at") or time.time() + 1
                    run["status"] = "paused"
                    write_h2_status(run, path, settings, error=receipt["code"], diagnostics=receipt)
                    if until - time.time() > 125:
                        return
                    time.sleep(max(.2, until - time.time()))
                    run["status"] = "running"
                    continue
                run["status"] = "incomplete"
                write_h2_status(run, path, settings, error=receipt["code"], diagnostics=receipt)
                return
            run["llm_receipts"].append(receipt)
            if action is None:
                case["phase2_stopped"] = True
            else:
                execution = reserve_action(run, VISUAL_TOOLS, selected=(case["id"], action))
                execute(run, case, execution)
            write_json(path, run)
        write_h2_status(seal(run), path, settings)


STREAM_INPUTS = (
    "src/skinguard/phase2_provider.py", "src/skinguard/phase3_streaming.py",
    "phase3/experiment_lock.json", "scripts/phase3_experiment.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "local", "h2", "h2-resume"))
    stage = parser.parse_args().stage
    if stage == "freeze":
        develop_and_freeze()
    elif stage == "local":
        evaluate_local()
    else:
        run_h2(resume=stage == "h2-resume")


if __name__ == "__main__":
    main()
