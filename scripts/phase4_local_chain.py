"""Run the real no-human development pilot and paired evidence controls."""
from collections import Counter
from copy import deepcopy
from pathlib import Path

from skinguard.data import digest, load_json, write_json
from skinguard.phase3_monet import available
from skinguard.phase4_development import main_budget
from skinguard.phase4_medical import POLICY, STUDY_MODE, apply_result, execute, options, overlay_runtime, proposal, reserve
from skinguard.runtime import make_run, queues
from skinguard.vision import real_cases


def main(root=Path(".runtime"), out=Path("phase4")):
    lock = out / "policies/local_engineering_lock.json"
    state = load_json(out / "state.json")
    lock_hash = digest(lock.read_bytes())
    if state["local_engineering_lock_hash"] != lock_hash:
        raise ValueError("The engineering probe has no recorded lock")
    runtime = overlay_runtime(root)
    cases = real_cases(root, "policy_validation")
    run = make_run("real", cases, .2, .5, POLICY, split="policy_validation",
                   dataset="pad", phase=4, study_mode=STUDY_MODE)
    run["k"], run["budget"] = main_budget(len(run["negative"]))
    by_id = {row["id"]: row for row in run["cases"]}
    monet = available(runtime)
    checks = []
    while execution := reserve(run, monet=monet):
        case = by_id[execution["case_id"]]
        if len(checks) < 5 and case["id"] not in {row["case"] for row in checks}:
            arms = {tag: proposal(deepcopy(case), run["budget"]-run["spent"]+execution["cost"],
                                  monet=monet, condition=tag)
                    for tag in ("related", "masked", "modality_mismatch")}
            arms["no_budget"] = proposal(deepcopy(case), 0, monet=monet)
            checks.append({"case": case["id"], "arms": arms})
        apply_result(run, case, execution, execute(runtime, run, case, execution))
        run["execution"] = None
    private = root / "phase4/local_engineering_pilot.json"
    write_json(private, {"run": run, "paired_controls": checks, "lock_sha256": lock_hash})
    private.chmod(0o600)
    assert len(checks) == 5 and not options(run, monet=monet)
    assert all(len({a[tag]["chosen"]["action_id"] for tag in ("related", "masked", "modality_mismatch")}) == 1
               and a["no_budget"]["decision"]["action_id"] == "stop" for a in (row["arms"] for row in checks))
    observations = [obs for case in run["cases"] for obs in case["observations"].values()]
    counts = Counter(o["action"] for o in observations)
    retrieval = Counter(o["phase4_plan"]["retrieval"]["status"] for o in observations)
    report = {"lock_sha256": lock_hash, "trace_sha256": digest(private.read_bytes()),
              "scope": STUDY_MODE, "n": len(run["negative"]), "k": run["k"],
              "reviewed": len(queues(run)["reviews"]), "b": run["budget"], "spent": run["spent"],
              "stop_reason": run["stop_reason"], "tool_counts": counts, "retrieval_status": retrieval,
              "retrieval_adopted": sum(o["phase4_plan"]["retrieval"]["adopted"] for o in observations),
              "same_state_paired_cases": len(checks), "evidence_changes_action": 0, "budget_refusals": len(checks),
              **run["phase4_costs"], "formal_h5": False, "uses_test_truth": False}
    write_json(out / "medical_review/local_engineering_pilot.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
