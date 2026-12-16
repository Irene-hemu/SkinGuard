"""Sequential, resumable replay. No outbound calls before both startup gates."""
import argparse
import fcntl
import json
import subprocess

import numpy as np
from sklearn.metrics import roc_auc_score

from .base import ROOT, dataset, dmy, require, sha, top
from .fusion import stack
from .gateway import Gateway, MODEL, URL, RETURNED, digest
from .local import controls
from .readout import TASK, TAILS, choose
from .schedule import run_policy, BUDGET
from .trials import Inputs, score_cases


class Agent:
    def __init__(self, client):
        self.client = client

    def begin(self, fold):
        self.fold = fold

    def round(self, state, trace):
        history = []
        if trace:
            previous = trace[-1]
            history = [
                dict(role="user", content=TASK + json.dumps(previous["state"])),
                dict(role="assistant", content=json.dumps({"actions":previous["actions"]})),
                dict(role="user", content="Previous round feedback. Slots reset next round. "
                     + json.dumps(previous["feedback"])),
            ]
        return choose(self.client, state, digest([self.fold, trace]), history)


def baseline_gate(df, pool, probs, tools):
    y = df.y.to_numpy()
    ids = df.DDI_ID.to_numpy()
    threshold = dmy.find_spec80_operating_point(y, probs[:,0])["threshold"]
    require(np.array_equal(pool, probs[:,0] < threshold), "rebuilt pool mismatch")
    require(np.allclose(tools["0"], probs[:,0], atol=1e-12, rtol=0), "wrong initial scores")
    require(np.allclose(dmy.expit(tools["D0"]), probs[:,4], atol=1e-12, rtol=0), "wrong N")
    for col, hits, auc in [(0,25,.7376), (4,28,.7558)]:
        score = probs[:,col]
        require(y[top(ids,score,pool)].sum() == hits, "endpoint drift")
        actual = roc_auc_score(y,score)
        print("AUROC column", col, "historical", auc, "rebuilt", actual, "delta", actual-auc)


def freeze(directory):
    def git(*args):
        return subprocess.check_output(["git",*args], text=True).strip()
    require(git("branch","--show-current") == "experiment/architecture-replay", "wrong branch")
    require(not git("status","--porcelain"), "uncommitted changes")
    require(sha(ROOT/"preflight.json") == "fd9f2651936ba457e7a2c60f1c80fb7532b616c674d4e64320528385949aa52a",
            "approved fourth reconstruction changed")
    manifest = json.loads((ROOT / "preflight.json").read_text())
    require(manifest.pop("tails") == digest(TAILS), "prompt drift")
    require(all(sha(ROOT/name) == val for name,val in manifest.items()), "artifact drift")
    version = git("rev-parse","HEAD")
    sign = dict(revision=version, input_hashes=manifest, task=TASK, tails=TAILS, model=MODEL,
                response_model=RETURNED, endpoint=URL, estimated=sha(ROOT/"estimated.npy"),
                budgets=BUDGET, seed=42, cost_per_request=0, visual_requests=2604)
    cert = ROOT / "synthetic_pass.json"
    require(cert.exists() and json.loads(cert.read_text())["version"] == version, "synthetic gate")
    path = directory / "run.json"
    if path.exists():
        require(json.loads(path.read_text()) == sign, "frozen run changed")
    else:
        path.write_text(json.dumps(sign, indent=2))
    return digest(sign)


def execute(inputs, client, tools, df, folds, fold, pool, estimated, directory, pilot_only):
    values = score_cases(inputs,client,True)
    (directory / "pilot.json").write_text(json.dumps(values))
    if pilot_only:
        return
    values.update(score_cases(inputs,client,False))
    require(len(values) == 651, "incomplete pairs")
    (directory / "values.json").write_text(json.dumps(values))
    arms = stack(values,tools,df.y.to_numpy(),folds,estimated)
    np.savez(directory / "visual.npz", **arms)
    scores, spent, logs = run_policy(tools,fold,pool,Agent(client))
    (directory / "actions.json").write_text(json.dumps(dict(spent=spent, logs=logs)))
    scheduled = controls(tools,fold,pool)
    scheduled["A3"] = scores
    if spent != BUDGET:
        matched = controls(tools,fold,pool,spent)
        scheduled.update({k+"_matched":v for k,v in matched.items() if k.startswith(("A1_", "A2"))})
    np.savez(directory / "scheduled.npz", **scheduled)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("check","pilot","full"))
    stage = parser.parse_args().stage
    df, _, folds, fold, pool = dataset()
    tools = dict(np.load(ROOT / "tools.npz"))
    baseline_gate(df,pool,np.load(ROOT/"probabilities.npy"),tools)
    directory = ROOT / "formal"
    directory.mkdir(exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        version = freeze(directory)
        if stage == "check":
            return
        inputs = Inputs()
        execute(inputs, Gateway(directory,version),tools,df,folds,fold,pool,
                np.load(ROOT/"estimated.npy"),directory,stage=="pilot")


if __name__ == "__main__":
    main()
