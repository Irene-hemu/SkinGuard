"""Single-purpose live SSE smoke on synthetic and previously authorized PAD inputs."""
from pathlib import Path
import time

from phase2_smoke import fixtures
from skinguard.data import write_json
from skinguard.phase2 import action_candidates, initial_run
from skinguard.phase2_provider import LivePolicy
from skinguard.runtime import SECOND, STABILITY
from skinguard.vision import real_cases, real_tool
from skinguard.worker import demo_tool


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("synthetic-direct", "pad-development"))
    mode = parser.parse_args().mode
    root = Path(".runtime")
    path = Path("phase3/llm/stream_smoke.json")
    if mode == "synthetic-direct":
        synthetic = LivePolicy(root, "phase3-synthetic-sse-direct", request_cap=1, synthetic=True,
                               authorized=True, streaming=True)
        _, case, run, options = next(fixtures())
        action, receipt = synthetic.choose(case, run, options)
        result = {"synthetic": {"receipt": receipt,
                                "tool_status": demo_tool(case, action)["status"] if action else None}}
        write_json(path, result)
        return
    from skinguard.data import load_json
    result = load_json(path)
    if result["synthetic"]["receipt"]["code"] not in {"VALIDATED", "API_RATE_LIMIT"}:
        raise RuntimeError("synthetic streaming check did not reach a usable gateway")
    run = initial_run(root, real_cases(root, "policy_validation"), "LLM", .2, .5)
    run["id"] = "phase3-pad-development-stream-smoke-v1"
    client = LivePolicy(root, "phase3-pad-development-sse-smoke-v1", request_cap=1,
                        authorized=True, streaming=True, wait_for_cooldown=False)
    case, options = action_candidates(run, (SECOND, STABILITY), shortlist=True)[0]
    time.sleep(max(0., client.limiter_status()["next_allowed_at"] - time.time()))
    action, receipt = client.choose(case, run, options)
    observation = real_tool(root, case, action) if action else {}
    result["pad_development"] = {
        "receipt": receipt, "tool_status": observation.get("status"),
        "physical_forwards": observation.get("physical_forwards"), "logical_cost": 3 if action == STABILITY else int(action == SECOND),
    }
    write_json(path, result)


if __name__ == "__main__":
    main()
