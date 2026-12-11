"""Capture real development observations. Write privately and export only aggregate costs."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from skinguard.data import digest, load_json, write_json
from skinguard.phase3_monet import MONET, run_monet
from skinguard.runtime import SECOND, STABILITY, tie
from skinguard.vision import real_cases, real_tool

TOOLS = (SECOND, MONET, STABILITY)


def overlay_runtime(root):
    """Reuse immutable historical inputs with all cache misses stored under Phase 4."""
    root = root.resolve()
    private = root / "phase4"
    runtime = private / "tool_runtime"
    runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name in ("data", "models", "weights"):
        location = runtime / name
        if not location.is_symlink():
            location.symlink_to(root / name, target_is_directory=True)
    for name, overlay in (("tool_cache", "visual"), ("phase3/monet_observations", "monet")):
        write_cache = private / "tool_cache" / overlay
        write_cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        for historical in (root / name).glob("*.json"):
            target = write_cache / historical.name
            if not target.exists():
                target.symlink_to(historical)
        link = runtime / name
        link.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not link.is_symlink():
            link.symlink_to(write_cache, target_is_directory=True)
    return runtime


def build(root, out, probe):
    state = load_json(out / "state.json")
    lock_hash = digest((out / "experiment_lock.json").read_bytes())
    if state["lock_hash"] != lock_hash or state["active_gate"] != "P4-2":
        raise ValueError("Phase 4 tool screen must have its registered active lock")
    private = root / "phase4"
    split = private / "split_manifest.json"
    if load_json(out / "experiment_lock.json")["development_split_sha256"] != digest(split.read_bytes()):
        raise ValueError("Development split differs from registered lock")
    runtime = overlay_runtime(root)
    cases = {}
    for role in ("riskfit", "policy_validation"):
        rows = sorted((case for case in real_cases(root, role) if case["base"] == 0),
                      key=lambda row: tie(row["id"]))
        cases.update({row["id"]: row for row in (rows[:12] if probe else rows)})
    start = perf_counter()
    bank, costs = {}, {}
    for tool in TOOLS:
        cost = Counter()
        seconds = []
        for key, case in cases.items():
            result = run_monet(runtime, case) if tool == MONET else real_tool(runtime, case, tool)
            seconds.append(result["seconds"])
            cost["physical_forwards"] += result.get("physical_forwards", 0)
            cost["cache_hits"] += int(result["cache_hit"])
            cost["attempted"] += 1
            cost[result["status"]] += 1
            bank.setdefault(key, {})[tool] = result
        costs[tool] = dict(cost) | {"cold_or_warm_median_seconds": median(seconds), "seconds": sum(seconds)}
        print(tool, costs[tool], flush=True)
    name = "bank_probe" if probe else "bank_full"
    path = private / f"{name}.json"
    write_json(path, bank)
    path.chmod(0o600)
    write_json(out / "tool_value" / f"{name}.json",
               {"lock_sha256": lock_hash, "bank_sha256": digest(path.read_bytes()),
                "cases": len(cases), "phase": "development_probe" if probe else "development_screen",
                "wall_seconds": perf_counter() - start, "cost": costs, "api_requests": 0,
                "monet_semantics": "unknown; eligible only for offline nonsemantic numeric feature screen"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(".runtime"))
    parser.add_argument("--out", type=Path, default=Path("phase4"))
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    build(args.root, args.out, args.probe)
