"""Independent regression against default strict run, legacy receipts and routing."""

import tempfile
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.v6_p0_prepare import RUN, REPORT, strict, sha
from scripts.v6_receipts import main as demo, rescore
from scripts.v6_loop import path


def baseline():
    demo()
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory(dir=RUN.resolve()) as d:
        root = Path(d)
        (root / "Data").symlink_to((cwd / "../Data").resolve())
        work = root / "checkout"
        (work / ".runtime").mkdir(parents=True)
        (work / "reports/v6").mkdir(parents=True)
        for name in ["phase10", ".runtime/replay", ".runtime/v6_images.npz"]:
            (work / name).symlink_to(cwd / name)
        try:
            os.chdir(work)
            strict.main()
        finally:
            os.chdir(cwd)
        for name in [
            ".runtime/v6_strict.csv",
            ".runtime/v6_edits.json",
            "reports/v6/strict.csv",
            "reports/v6/weights.csv",
        ]:
            assert sha(work / name) == sha(cwd / name), name
    print("Default strict entry: all four hashes unchanged")


def audit():
    x = pd.read_csv(RUN / "frozen.csv", float_precision="round_trip").set_index("id")
    p = pd.read_csv(RUN / "predictions.csv", float_precision="round_trip")
    r = pd.read_csv(RUN / "trace.csv", float_precision="round_trip")
    baseline = p[p.arm == "A"].set_index("id")
    for i, row in baseline.iterrows():
        t = int(x.old[i]) if x.quality[i] >= 0.4 else None
        assert abs(row.p - rescore(dict(row, cut=row.t_hard), True, t)) < 1e-12
    ref = r[(r.arm == "B") & r.extra].set_index("id")
    for i, row in x.iterrows():
        history, status = path(row, "replace", "external", False)
        assert history[-1] == (ref.final[i], ref.cut[i]) and ref.handoff[i] == (
            status == "uncertain"
        )
    assert p.groupby("arm").size().eq(651).all()
    assert p.groupby("id").fold.nunique().eq(1).all()
    assert (p.wv + p.wl + p.wb == 95).all()
    assert np.isfinite(p[["B", "Q", "p", "raw"]]).all().all()
    assert len(p) == 11067 and len(r) == 22134
    assert r.groupby(["id", "arm"]).cross.nunique().eq(1).all()
    assert r[r.extra].p1.sum() - r[~r.extra].p1.sum() == r.added.sum()
    assert r.groupby(["id", "arm"]).size().eq(2).all()
    for name in ["paired", "final"]:
        m = pd.read_csv(REPORT / (name + ".csv"))
        assert (m.net == m.fixed - m.harm).all()
        assert (m.net_n == 5000).all()
        assert (m.fixed == m.fn_tp + m.fp_tn).all()
    print("A-rebuilt and B paths verified, full P0 and paired counts verified")


if __name__ == "__main__":
    import sys

    if "--default" in sys.argv:
        baseline()
    else:
        audit()
