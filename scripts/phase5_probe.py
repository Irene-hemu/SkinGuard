"""Screen a fixed-region measurement exclusively on group-held riskfit predictions."""
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss

from skinguard.data import digest, load_json, write_json
from skinguard.phase4_value import RiskProfile
from skinguard.vision import manifests, read_image, real_cases

ROOT = Path(".runtime")
OUT = Path("phase5")
PRIVATE = ROOT / "phase5"
CHROMA = "central_chroma"


def measure(image):
    pixels = np.asarray(image.resize((128,128)).convert("YCbCr"), dtype=float)[:,:,1:]
    mask = np.zeros((128,128), dtype=bool)
    mask[32:96,32:96] = True
    center = np.median(pixels[mask], axis=0)
    contrast = np.linalg.norm(center - np.median(pixels[~mask], axis=0))
    variation = np.percentile(np.linalg.norm(pixels[mask]-center, axis=1), 90)
    return [float(contrast), float(variation)]


def pool(role):
    return {r["id"]:r for r in real_cases(ROOT,role) if r["base"] == 0}


def main():
    start = perf_counter()
    split = ROOT / "phase4/split_manifest.json"
    if digest(split.read_bytes()) != load_json(Path("phase4/experiment_lock.json"))["development_split_sha256"]:
        raise ValueError("Split changed")
    folds = load_json(split)["risk_fold_by_id"]
    cases = pool("riskfit")
    labels = {r["id"]:r["y"] for r in load_json(ROOT / "data/truth/riskfit.json") if r["id"] in cases}
    rows = {r["id"]:r for r in manifests(ROOT) if r["valid"]}
    measurements = {c:{CHROMA:measure(read_image(rows[c]))} for c in cases}
    result = {}
    for name, tools in [("base",()),("chroma",(CHROMA,))]:
        predictions = {}
        for f in sorted(set(folds.values())):
            train = {c:r for c,r in cases.items() if folds[c] != f}
            model = RiskProfile("logistic",tools).fit(train,measurements,labels)
            for c in cases.keys()-train.keys():
                predictions[c] = model.predict(cases[c],[measurements[c]])[0]
        y = [labels[c] for c in cases]
        scores = [predictions[c] for c in cases]
        result[name] = {"brier":brier_score_loss(y,scores),"ap":average_precision_score(y,scores)}
    result["keep"] = bool(result["chroma"]["ap"] > result["base"]["ap"] or
                          result["chroma"]["brier"] < result["base"]["brier"])
    path = PRIVATE / "measurements.json"
    write_json(path,measurements)
    path.chmod(0o600)
    result.update(n=len(cases),positives=sum(labels.values()),seconds=perf_counter()-start,
                  measurements_sha256=digest(path.read_bytes()))
    write_json(OUT / "probe.json",result)
    print(result)


if __name__ == "__main__":
    main()
