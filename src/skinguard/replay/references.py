"""Freeze train-only retrieval and deterministic pilot membership before scoring."""
import json
import random

import numpy as np

from .base import ROOT, dataset, dmy, require, sha
from .gateway import digest
from .readout import TAILS


def verify_refs(refs, allowed, target):
    ids = [r["ddi_id"] for r in refs]
    require(len(set(ids)) == 4 and set(ids) <= allowed and target not in ids, "reference leakage")
    require([r["malignant"] for r in refs] == [True,False,True,False], "reference order")


def build(emb_path):
    df, _, splits, _, _ = dataset()
    cohort = json.loads((ROOT / "cohort.json").read_text())
    emb = np.load(emb_path)
    require(np.array_equal(emb["ddi_ids"], df.DDI_ID), "wrong embeddings")
    encoded = {row[0]: (None, row[5]) for row in cohort}
    entries = []
    for f, (train, test) in enumerate(splits, 1):
        sub = df.iloc[train].reset_index(drop=True)
        allowed = set(sub.DDI_ID)
        train_vectors = dmy.combined_norm_vecs(emb, train)
        test_vectors = dmy.combined_norm_vecs(emb, test)
        pilot = set(sorted(test, key=lambda i: digest([42, cohort[i][3]]))[:4])
        for i, vec in zip(test, test_vectors):
            did, fold, _, raw, target, _ = cohort[i]
            require(fold == f and did == df.DDI_ID[i] and did not in allowed, "fold mismatch")
            refs = dmy.retrieve_refs(did, vec, None, sub, train_vectors, "contrastive_2m2b", encoded)
            verify_refs(refs, allowed, did)
            order = list(TAILS)
            random.Random(digest([42, raw, "order"])).shuffle(order)
            entries.append(dict(index=int(i), fold=f, target=target, refs=refs,
                                pilot=i in pilot, order=order))
    return sorted(entries, key=lambda e:e["index"])


def prepare():
    entries = build(ROOT / "dmy.npz")
    require(sum(e["pilot"] for e in entries) == 20, "pilot size")
    path = ROOT / "references.json"
    if path.exists():
        require(json.loads(path.read_text()) == entries, "reference drift")
    else:
        path.write_text(json.dumps(entries))
    print("order manifest", sha(path))
    for run in ("tf32","fp32","cudnn910"):
        if not (ROOT / run / "dmy.npz").exists():
            continue
        other = build(ROOT / run / "dmy.npz")
        def signature(entry):
            return [r["sha"] for r in entry["refs"]]
        print(run, "changed reference sequences", sum(signature(a)!=signature(b) for a,b in zip(entries,other)))


if __name__ == "__main__":
    prepare()
