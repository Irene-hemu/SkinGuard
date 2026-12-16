"""Local-only DDI audit and DMY adapter. Run from the replay checkout."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scripts import phase10_ddi_benchmark as dmy

ROOT = Path(".runtime/replay/v1")
OLD = Path("../project/.runtime")
HUB = Path(".runtime/hub")
WEIGHTS = {
    "resnet50-11ad3fa6.pth": "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",
    "vit_b_16-c867db91.pth": "c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9",
}
RAW = "ResNet50_Raw_P0"
NUM = "Numeric_Stack"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def partition(n, splits):
    fold = np.zeros(n, int)
    for i, (train, test) in enumerate(splits, 1):
        require(np.array_equal(np.sort(np.r_[train, test]), np.arange(n)), "fold overlap")
        require(not fold[test].any(), "repeat test")
        fold[test] = i
    require(fold.all(), "missing test")
    return fold


def top(ids, scores, pool):
    require(np.isfinite(scores).all(), "invalid scores")
    pos = np.flatnonzero(pool)
    return pos[np.lexsort((ids[pos], -scores[pos]))[:(len(pos)+4)//5]]


def dataset():
    ROOT.mkdir(parents=True, exist_ok=True)
    dmy.DDI_ROOT = Path("../Data/ddi_data")
    dmy.RUNTIME_DIR = ROOT
    dmy.EMB_PATH = ROOT / "dmy.npz"
    df = dmy.load_clean_split()
    hist = pd.read_csv("phase10/cv5_651_predictions.csv", float_precision="round_trip")
    hist = hist.sort_values("DDI_ID").reset_index(drop=True)
    for name in ("DDI_ID", "DDI_file", "skin_tone", "malignant"):
        require(df[name].equals(hist[name]), name)
    ids = df.DDI_ID.to_numpy()
    y = df.y.to_numpy()
    require(len(np.unique(ids)) == 651 and y.sum() == 166, "DDI mismatch")
    folds = dmy.build_cv5_splits(df)
    fold = partition(len(df), folds)
    p = hist["prob_" + RAW].to_numpy()
    threshold = dmy.find_spec80_operating_point(y, p)["threshold"]
    require(threshold == 0.294068032640493, f"threshold {threshold}")
    pool = p < threshold
    require(np.bincount(fold[pool]).tolist() == [0,104,88,99,89,84] and y[pool].sum() == 74, "pool")
    return df, hist, folds, fold, pool


def audit():
    df, hist, _, fold, pool = dataset()
    for arm, auc, hits in [(RAW,.7376,25), (NUM,.7558,28), ("VLM_CaseRAG",.7424,26),
                           ("Fusion_Num_VLM",.7841,30), ("Fusion_Num_VLM_FairCal",.7823,31)]:
        score = hist["score_" + arm].to_numpy()
        result = round(roc_auc_score(df.y, score), 4), int(df.y.iloc[top(df.DDI_ID.to_numpy(), score, pool)].sum())
        print(arm, result, flush=True)
        require(result == (auc, hits), arm)
    for name, digest in WEIGHTS.items():
        require(sha(HUB / "checkpoints" / name) == digest, name)
    rows = []
    for i, row in df.iterrows():
        path = dmy.DDI_ROOT / "Files_files" / row.DDI_file
        _, target = dmy.preprocess_image(path, crop=dmy.CROP_BOX)
        _, ref = dmy.preprocess_image(path, max_side=384, jpeg_quality=90)
        rows.append([int(row.DDI_ID), int(fold[i]), bool(pool[i]), sha(path), target, ref])
    for col in (3,4,5):
        require(len({r[col] for r in rows}) == len(rows), "duplicate image")
    manifest = ROOT / "cohort.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == rows, "cohort drift")
    else:
        manifest.write_text(json.dumps(rows))
    print("Cohort", sha(manifest))


if __name__ == "__main__":
    audit()
