"""Local label-free cost sample, batch one, first sorted eligible development IDs."""
import os
from time import perf_counter

os.environ.update(CUDA_VISIBLE_DEVICES="", SKINGUARD_MONET_THREADS="1", SKINGUARD_TORCH_THREADS="1",
                  TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1")
import numpy as np
from phase6_history import PRIVATE, REPORT, ROOT
from skinguard.data import load_json, write_json
from skinguard.phase3_monet import assets_directory, load_encoder
from skinguard.vision import features, read_image


def main():
    plan = dict(device="CPU Intel Xeon Gold 6530", threads=1, batch=1, cold=1, warm=20,
                cases="first 21 sorted eligible PAD development IDs", labels=False,
                timing="cold load plus first forward; then preprocess and forward on decoded images")
    path = REPORT / "timing_plan.json"
    if path.exists():
        assert load_json(path) == plan
    else:
        write_json(path, plan)
    ids = sorted(c for c, ok in load_json(PRIVATE / "eligible.json").items() if ok)[:21]
    rows = {r["id"]:r for r in load_json(ROOT / "data/runtime.json") if r["id"] in ids}
    images = [read_image(rows[c]) for c in ids]
    results = {}
    for name in ("D", "M"):
        times = []
        for image in images:
            start = perf_counter()
            if name == "D":
                features(ROOT, "second", [image])
            else:
                load_encoder(assets_directory(ROOT)).score(image)
            times.append(perf_counter()-start)
        results[name] = dict(cold=times[0], warm=times[1:],
                             q25_median_q75=np.quantile(times[1:], [.25,.5,.75]).tolist())
    write_json(REPORT / "timing.json", results)


if __name__ == "__main__":
    main()
