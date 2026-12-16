"""Offline audit of every frozen request and action, using only the private ledger."""
from collections import Counter
import json
import sqlite3
import tempfile
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from .base import ROOT, dataset, require, sha
from .gateway import Gateway, RETURNED, digest
from .run import execute, baseline_gate
from .trials import Inputs


def verify():
    folder = ROOT / "formal"
    frozen = json.loads((folder / "run.json").read_text())
    for name, value in frozen["input_hashes"].items():
        require(sha(ROOT / name) == value, "input changed")
    require(sha(ROOT / "estimated.npy") == frozen["estimated"], "tone predictions changed")
    db = sqlite3.connect(f"file:{folder}/ledger.sqlite?mode=ro", uri=True)
    rows = db.execute("SELECT arm,status,response,key FROM attempts ORDER BY id").fetchall()
    successes = [arm for arm, status, _, _ in rows if status == 200]
    require(all(status in (429,200) for _,status,_,_ in rows), "unexpected HTTP status")
    require(all(json.loads(r)["model"] == RETURNED for _,_,r,_ in rows if r), "backend drift")
    require(max(Counter(k for _,_,_,k in rows).values()) <= 3, "retry limit")
    inputs = Inputs()
    ordered = sorted(inputs.entries, key=lambda e:not e["pilot"])
    require([a for e in ordered for a in e["order"]] == successes[:2604], "request order")
    require(all(a.startswith("A3") for a in successes[2604:]), "unexpected visual call")
    df, _, folds, fold, pool = dataset()
    tools = dict(np.load(ROOT / "tools.npz"))
    baseline_gate(df, pool, np.load(ROOT/"probabilities.npy"),tools)
    require(Counter(e["fold"] for e in ordered[:20]) == {i:4 for i in range(1,6)}, "pilot folds")

    def offline(request):
        raise AssertionError("cache miss in offline audit")

    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        target = Path(tmp)
        client = Gateway(target,digest(frozen),httpx.MockTransport(offline))
        db.backup(client.db)
        execute(inputs,client,tools,df,folds,fold,pool,np.load(ROOT/"estimated.npy"),target,False)
        for name in ["pilot.json","values.json","actions.json"]:
            require(sha(target/name) == sha(folder/name), "replay mismatch " + name)
        for name in ["visual.npz","scheduled.npz"]:
            actual, replay = np.load(folder/name), np.load(target/name)
            require(actual.files == replay.files, "missing replay arm")
            table = pd.read_csv("reports/replay/formal/metrics.csv").set_index("arm")
            for k in actual.files:
                require(np.array_equal(actual[k],replay[k]), "scores changed " + k)
                frame = df.loc[pool, ["DDI_ID","y"]].assign(score=actual[k][pool])
                selected = frame.sort_values(["score","DDI_ID"],ascending=[False,True]).head(93)
                require(selected.y.sum() == table.loc[k,"hits"], "independent ranking " + k)
    print("All payloads, request keys, actions, scores and independent top-93 counts verified")


if __name__ == "__main__":
    verify()
