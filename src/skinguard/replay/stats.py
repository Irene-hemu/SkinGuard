"""Fixed-prediction paired inference. All inputs here are aligned to one evaluation pool."""
import hashlib

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .base import dmy, require, top


def fuse(numeric, visual, y, folds, estimated=None):
    design = np.column_stack((numeric, visual))
    logit = np.full(len(y), np.nan)
    fair = logit.copy()
    for train, test in folds:
        pipe = dmy.make_pipeline(dmy.StandardScaler(), dmy.LogisticRegression(C=.5, max_iter=2000, random_state=42))
        pipe.fit(design[train], y[train])
        logit[test] = pipe.decision_function(design[test])
        if estimated is not None:
            offsets = dmy.compute_faircal_offsets(pipe.decision_function(design[train]), y[train],
                                                  estimated[train], quantile=.8)
            fair[test] = dmy.apply_faircal(logit[test], estimated[test], offsets["deltas"])[0]
    return logit, fair


def quality(scores, y, fold):
    prob = np.full(len(y), np.nan)
    for f in np.unique(fold):
        test = fold == f
        model = dmy.LogisticRegression(C=1., max_iter=2000, random_state=42)
        model.fit(scores[~test,None], y[~test])
        prob[test] = model.predict_proba(scores[test,None])[:,1]
    return dict(auroc=roc_auc_score(y, scores), auprc=average_precision_score(y, scores),
                platt_brier=brier_score_loss(y, prob))


def tie_keys(ids):
    return np.array([[hashlib.sha256(f"{seed}:{i}".encode()).hexdigest() for i in ids]
                     for seed in range(100)])


def ranking(scores, y, ids, keys):
    require(len(y) == len(ids) == len(scores) and len(keys) == 100, "alignment")
    pos = top(ids, scores, np.ones(len(y), bool))
    cutoff = scores[pos[-1]]
    alternate = np.array([np.lexsort((key, -scores))[:len(pos)] for key in keys])
    overlap = np.isin(alternate, pos).sum(axis=1)
    hits = y[alternate].sum(axis=1)
    return dict(hits=int(y[pos].sum()), recovery=float(y[pos].mean()*len(pos)/y.sum()),
                distinct=len(np.unique(scores)), tied=int((scores==cutoff).sum()),
                seats=int((scores[pos]==cutoff).sum()), overlap_min=int(overlap.min()),
                overlap_mean=float(overlap.mean()), overlap_max=int(overlap.max()),
                hits_min=int(hits.min()), hits_max=int(hits.max()))


def compare(a, b, y, ids, draws):
    pool = np.ones(len(ids), bool)
    left = set(top(ids,a,pool)) & set(np.flatnonzero(y))
    right = set(top(ids,b,pool)) & set(np.flatnonzero(y))
    delta = []
    k = (len(ids)+4)//5
    for sample in draws:
        def count(scores):
            chosen = np.lexsort((ids[sample], -scores[sample]))[:k]
            return int(y[sample[chosen]].sum())
        delta.append(count(a)-count(b))
    lo, hi = np.percentile(delta,[2.5,97.5])
    return dict(left_only=len(left-right), right_only=len(right-left), common=len(left & right),
                delta=len(left)-len(right), low=float(lo), high=float(hi))


def historical_check():
    from .base import dataset
    df, h, folds, fold, pool = dataset()
    y = df.y.to_numpy()
    ids = df.DDI_ID.to_numpy()[pool]
    n, c = h.score_Numeric_Stack.to_numpy(), h.score_VLM_CaseRAG.to_numpy()
    d1, d2 = fuse(n,c,y,folds,h.est_skin_tone.astype(str).to_numpy())
    for actual, expected in [(d1,h.score_Fusion_Num_VLM), (d2,h.score_Fusion_Num_VLM_FairCal)]:
        print("historical fusion max error", np.abs(actual-expected).max())
        require(np.allclose(actual, expected, atol=1e-8), "historical fusion mismatch")
    draws = np.random.default_rng(42).integers(len(ids), size=(2000,len(ids)))
    print(compare(c[pool],n[pool],y[pool],ids,draws))
    print(ranking(d1[pool],y[pool],ids,tie_keys(ids)),quality(d1,y,fold))


if __name__ == "__main__":
    historical_check()
