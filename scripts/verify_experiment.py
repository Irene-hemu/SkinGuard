"""Independently verify the local frozen PAD results and trajectory receipts."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from skinguard.evaluation import evaluate
from skinguard.experiment import fingerprints
from skinguard.store import encode


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(root,out):
    configuration = read(out / "experiment_lock.json")
    expected_fingerprints = configuration["fingerprints"]
    current = fingerprints(root)
    archived = configuration["schema_version"] == 1
    if archived:
        verified_files = ["experiment.py","vision.py"]
        for name in verified_files:
            source = subprocess.check_output(["git","show",f"32018ba:src/skinguard/{name}"])
            current[name] = sha(source)
    assert all(current.get(name) == expected for name,expected in expected_fingerprints.items()), (
        "registered inputs differ from lock"
    )
    lock_hash = sha((out / "experiment_lock.json").read_bytes())
    sealed = root / "sealed" if archived else root / "sealed" / lock_hash
    receipts = {}
    main = {}
    base = None
    for policy,k,b,omit in configuration["recipes"]:
        name = f"{policy}-{k}-{b}" + (f"-no-{omit}" if omit else "")
        run = read(sealed / (name+".json"))
        digest = run.pop("seal_hash")
        assert digest == sha(encode(run).encode())
        assert (run["mode"],run["split"],run["status"]) == ("real","internal_test","completed")
        assert run["sealed"] and not run["human_modified"]
        assert (policy,k,b) == (run["policy"],run["ratio"],run["multiplier"])
        if not archived:
            assert run["experiment_lock_sha256"] == lock_hash and run["recipe"] == [policy,k,b,omit]
        assert run["spent"] <= run["budget"]
        assert run["spent"] == sum(observation["cost"] for case in run["cases"]
                                    for observation in case["observations"].values())
        if omit:
            assert not any(omit in case["observations"] for case in run["cases"])
        keys = [(case["id"],case["base"],case["p"],case["logit"]) for case in run["cases"]]
        if base is None:
            base = keys
        assert keys == base
        run["seal_hash"] = digest
        receipts[name] = digest
        if k == .2 and b == 1. and not omit:
            main[policy] = run
    for seed in configuration["random_ranking_seeds"]:
        run = read(sealed / f"random-{seed}.json")
        digest = run.pop("seal_hash")
        assert digest == sha(encode(run).encode())
        assert run["random_seed"] == seed and run["spent"] == 0
        assert [(c["id"],c["base"],c["p"],c["logit"]) for c in run["cases"]] == base
        receipts[f"random-{seed}"] = digest
    p = root / "data" / "truth" / "internal_test.json"
    truth = read(p)
    assert {r["id"] for r in truth} == {r[0] for r in base}
    expected = read(out / "primary_results.json")["primary"]
    assert all((evaluate(run,truth) | {"ablation":""}) == expected[policy] for policy,run in main.items())
    return {"lock_sha256":sha((out / "experiment_lock.json").read_bytes()),"count":len(receipts),
            "evaluation_inputs":{"test_truth_sha256":sha(p.read_bytes()),"registration_sha256":sha(encode(base).encode())},
            "result_sha256":sha((out / "primary_results.json").read_bytes()),"trajectory_receipts":receipts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",default=".runtime")
    parser.add_argument("--out",default="results")
    args = parser.parse_args()
    print(json.dumps(verify(Path(args.root),Path(args.out)),ensure_ascii=False,indent=2))
