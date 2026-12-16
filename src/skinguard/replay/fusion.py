"""DMY stage two. Keep estimation and all diagnostics inside the run directory."""
import numpy as np

from .base import ROOT, dataset, dmy, require
from .stats import fuse


def tone_estimates():
    df, hist, folds, _, _ = dataset()
    dmy.OUT_DIR = ROOT
    ita, _ = dmy.compute_auto_ita_audit(df)
    require(np.array_equal(ita.ddi_id, df.DDI_ID), "ITA order")
    emb = np.load(ROOT / "dmy.npz")
    require(np.array_equal(emb["ddi_ids"], df.DDI_ID), "embedding order")
    deg = ita.ita_deg.to_numpy()
    estimated = np.full(len(df), "", dtype="<U2")
    for tr, te in folds:
        _, _, pred, _, _, _ = dmy.fit_vision_skin_tone_estimator(
            dmy.combined_norm_vecs(emb, tr), deg[tr], df.skin_str.to_numpy()[tr],
            dmy.combined_norm_vecs(emb, te), deg[te])
        estimated[te] = pred
    require(set(estimated) == {"12","34","56"}, "unexpected tone estimate")
    print("Historical estimated tone mismatches", int(np.sum(estimated != hist.est_skin_tone.astype(str))))
    np.save(ROOT / "estimated.npy", estimated)


def stack(results, tools, y, folds, estimated):
    require(set(results) == set(range(len(y))), "incomplete rows")
    arms = {k:np.array([results[i]["scores"][k] for i in range(len(y))]) for k in
            ("B1", "B1mirror", "C1single", "C1", "hard")}
    for numeric, generated, continuous in [("D0","B2","D1"), ("E0","B2E","C2E")]:
        arms[numeric] = tools[numeric]
        arms[generated], _ = fuse(arms[numeric], arms["B1mirror"], y, folds)
        arms[continuous], fair = fuse(arms[numeric], arms["C1"], y, folds,
                                      estimated if numeric == "D0" else None)
        if numeric == "D0":
            arms["D2"] = fair
    require(all(np.isfinite(v).all() for v in arms.values()), "missing arm")
    return arms


if __name__ == "__main__":
    tone_estimates()
