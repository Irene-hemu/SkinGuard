"""Frozen tool encoders and fold-local risk heads for each accessible subset."""
import json
import sys

import numpy as np
import torch
from PIL import Image

from skinguard import phase3_monet, vision
from .base import ROOT, OLD, dataset, dmy, require, sha


def extract(kind):
    df, *_ = dataset()
    cohort = json.loads((ROOT / "cohort.json").read_text())
    folder = ROOT / kind
    folder.mkdir(exist_ok=True)
    if kind == "monet":
        encoder = phase3_monet.load_encoder(OLD / "phase3/monet")
        encode = encoder.score
        width = 12
    elif kind == "dino":
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            require(free > 5 * 1024**3, "GPU busy")
            torch.cuda.set_per_process_memory_fraction(1024**3 / total)
        model, device = vision.load_encoder(OLD, "second")
        transform = vision.preprocess()

        @torch.inference_mode()
        def encode(image):
            batch = transform(image)[None].to(device)
            return model.forward_features(batch)["x_norm_clstoken"][0].cpu().numpy()
        width = 384
    else:
        raise ValueError(kind)
    require(np.shape(encode(Image.new("RGB", (300, 300)))) == (width,), "encoder shape")
    values = []
    for i, row in df.iterrows():
        path = dmy.DDI_ROOT / "Files_files" / row.DDI_file
        digest = sha(path)
        require(cohort[i][0] == row.DDI_ID and digest == cohort[i][3], "image drift")
        cache = folder / (digest + ".npy")
        if not cache.exists():
            with Image.open(path) as src:
                value = encode(dmy._to_rgb(src))
            tmp = cache.with_suffix(".tmp.npy")
            np.save(tmp, value)
            tmp.replace(cache)
        vector = np.load(cache)
        require(vector.shape == (width,) and np.isfinite(vector).all(), "invalid feature")
        values.append(vector)
        if i % 100 == 0:
            print(kind, i, flush=True)
    np.save(ROOT / (kind + ".npy"), np.stack(values))


def fit():
    df, _, splits, _, _ = dataset()
    dino, monet = [np.load(ROOT / (k + ".npy")) for k in ("dino", "monet")]
    y, tone = df.y.to_numpy(), df.skin_str.to_numpy()
    out = {k: np.full(len(df), np.nan) for k in ("V", "D", "D0", "E0", *range(8))}
    for i, (tr, te) in enumerate(splits):
        data = np.load(ROOT / f"fold{i}.npz")
        require(data["cohort"] == sha(ROOT / "cohort.json"), "cohort mismatch")
        require(np.array_equal(data["train"], tr) and np.array_equal(data["test"], te), "split mismatch")
        head = dmy.fit_vision_head(dino[tr], y[tr], tone[tr], dino[te])
        x, z = data["xtr"], data["xte"]
        out["V"][te], out["D"][te] = dmy.expit(z[:,2]), head[2]
        out["D0"][te] = data["numeric"]
        out[0][te] = dmy.expit(z[:,0])
        full = [np.column_stack([a, b, monet[idx]]) for a, b, idx in
                [(x, head[1], tr), (z, head[3], te)]]
        for mask in range(1, 9):
            cols = [0]
            for bit, group in [(1,[2]), (2,[4]), (4,list(range(5,17)))]:
                if mask & bit:
                    cols.extend(group)
            if mask == 8:
                cols = list(range(17))
            stack = dmy.fit_stack_on_train(full[0][:,cols], y[tr], tone[tr], full[1][:,cols])
            if mask == 8:
                out["E0"][te] = stack[3]
            else:
                out[mask][te] = stack[2]
    require(all(np.isfinite(v).all() for v in out.values()), "missing risk")
    np.savez(ROOT / "tools.npz", **{str(k): v for k,v in out.items()})


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    else:
        extract(sys.argv[1])
