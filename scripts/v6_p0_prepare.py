"""Export strict F/C/D/E inputs without altering the previous report."""

import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import v6_strict as strict
from scripts.v6_route import load_text
from skinguard.replay.base import ROOT, sha

from scripts.v6_p0_track import TRACK

RUN = Path(".runtime") / TRACK
REPORT = Path("reports") / TRACK
CARDS = Path("../期末项目/project/src/knowledge_lab_20261217/contrasts.psv")


def main():
    RUN.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    cohort = json.loads((ROOT / "cohort.json").read_text())
    hist = json.loads((ROOT / "references.json").read_text())
    hashes = {
        i: sha(Path(f"../Data/ddi_data/Files_files/{i:06d}.png")) for i, *_ in cohort
    }
    assert len(set(hashes.values())) == 651 and all(
        hashes[i] == h for i, _, _, h, *_ in cohort
    )
    rows = []
    banks = []

    def export(fold, ids, f, c, d, e, sim, y, optical, x, b, q, good, offset):
        banks.append({k: ids[v].tolist() for k, v in zip("FCDE", [f, c, d, e])})
        for role, query in [("C", c), ("E", e)]:
            for j, i in enumerate(query):
                r, g, quality, _ = strict.panel(sim[i], y, f)
                r = r[[0, 2, 1, 3]]
                assert len(set(r)) == 4 and set(r) <= set(f) and i not in f
                assert y[r].tolist() == [1, 0, 1, 0] and x.gap[i] == g
                refs = ids[r].tolist()
                assert ids[i] == cohort[i][0]
                if role == "E":
                    assert fold + 1 == cohort[i][1] == hist[i]["fold"]
                rows.append(
                    dict(
                        fold=fold,
                        role=role,
                        id=int(ids[i]),
                        refs=refs,
                        images=[hashes[k] for k in [ids[i], *refs]],
                        pilot=role == "E" and j < 4,
                        obs=optical.iloc[i].to_dict(),
                        quality=quality,
                        conflict=x.conflict[i],
                        good=bool(good[i]),
                        B=b[i],
                        Q=q[i],
                        offset=offset[i],
                        same=refs == [a["ddi_id"] for a in hist[i]["refs"]],
                    )
                )

    data = strict.main(export)
    old = pd.read_csv(".runtime/v6_strict.csv")
    pd.testing.assert_frame_equal(data.reset_index(drop=True), old, atol=1e-12, rtol=0)
    data["old"] = load_text(old)[2]
    data.to_csv(RUN / "frozen.csv", index=False)
    for name, value in [("inputs", rows), ("banks", banks)]:
        p = RUN / (name + ".json")
        raw = json.dumps(value, allow_nan=False)
        if p.exists():
            assert raw == p.read_text()
        p.write_text(raw)
    files = [
        ROOT / k
        for k in ("dmy.npz", "joint/values.json", "references.json", "cohort.json")
    ] + [
        CARDS,
        Path(".runtime/v6_images.npz"),
        Path(".runtime/v6_text.jsonl"),
        RUN / "inputs.json",
        RUN / "banks.json",
        RUN / "frozen.csv",
    ]
    manifest = dict(
        base="cf6260d4a83a31ed513a27c1931da75c1a439a6b",
        seed=42,
        grid=[0, 10, 15, 20],
        primary=[65, 5, 15, 15],
        bootstrap=5000,
        model="Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        transformers="5.8.0",
        precision="bf16",
        visual="320x320 bicubic pad, M B M B",
        downstream=["replace", "external"],
        baseline="A-rebuilt",
        cut="t_hard >=",
        prompt_source_sha256=sha(Path("scripts/v6_p0_qwen.py")),
        calibration="fold C logistic C=1",
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        hashes={str(k): sha(k) for k in files},
        matched=sum(r["same"] for r in rows if r["role"] == "E"),
    )
    assert len({r["id"] for r in rows if r["role"] == "E"}) == 651 and len(rows) == 1051
    if TRACK == "v6_p0_4b":
        manifest.update(
            model="Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
            baseline="A-rebuilt frozen 9B ordinal reference",
        )
    print(manifest["matched"])
    (REPORT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
