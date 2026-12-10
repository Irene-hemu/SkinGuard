"""Official frozen feature extractors and locally fitted classification heads."""
import io
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from scipy.ndimage import laplace
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from .data import SEED, digest, load_json, write_json
from .runtime import CROP, SECOND, STABILITY
from .store import Problem

BASE = "efficientnet_b0_rwightman-7f5810bc.pth"
SECOND_WEIGHT = "dinov2_vits14_pretrain.pth"
WEIGHTS = {
    BASE: "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934",
    SECOND_WEIGHT: "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
}
DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
PREPROCESS_VERSION = "official_resize256_center224_v1"
TOOL_VERSION = "reflect_rotation5_jpeg90_v1"
FILE_BY_MODEL = {"base": BASE, "second": SECOND_WEIGHT}


def model_status(root):
    return {k: {"weights": (root / "weights" / file).is_file(),
                "head": (root / "models" / f"{k}.joblib").is_file()}
            for k, file in FILE_BY_MODEL.items()}


def get_device():
    torch.set_num_threads(int(os.environ.get("SKINGUARD_TORCH_THREADS", "4")))
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def load_encoder(root, kind):
    file = root / "weights" / FILE_BY_MODEL[kind]
    if not file.is_file() or digest(file.read_bytes()) != WEIGHTS[file.name]:
        raise Problem("MODEL_VERSION_MISMATCH", f"缺少已核验权重 {file.name}")
    if kind == "base":
        encoder = efficientnet_b0(weights=None)
    else:
        repo = root / "weights" / "dinov2"
        git_sha = subprocess_revision(repo)
        if git_sha != DINO_REVISION:
            raise Problem("MODEL_VERSION_MISMATCH", "缺少已固定版本的 DINOv2 官方代码")
        encoder = torch.hub.load(str(repo.resolve()), "dinov2_vits14", source="local", pretrained=False)
    encoder.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=True)
    device = get_device()
    encoder.requires_grad_(False).eval().to(device)
    return encoder, device


def subprocess_revision(repo):
    import subprocess
    if (repo / ".git").exists():
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    return None


def preprocess():
    return EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()


def preview(image):
    return torchvision.transforms.functional.center_crop(
        torchvision.transforms.functional.resize(image, 256, torchvision.transforms.InterpolationMode.BICUBIC),
        [224, 224],
    )


def read_image(row):
    archive, entry = row["source"]
    with zipfile.ZipFile(archive) as z:
        blob = z.read(entry)
    if digest(blob) != row["file_hash"]:
        raise Problem("IMAGE_VERSION_MISMATCH", "归档图像与冻结哈希不一致")
    with Image.open(io.BytesIO(blob)) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def quality(image):
    gray = np.asarray(image.convert("L").resize((128, 128)), dtype=np.float64)
    return {"blur": float(laplace(gray).var()), "over": float((gray >= 250).mean()),
            "under": float((gray <= 5).mean()), "aspect": image.width / image.height}


@torch.inference_mode()
def features(root, kind, images):
    encoder, device = load_encoder(root, kind)
    transform = preprocess()
    tensor = torch.stack([transform(img) for img in images]).to(device)
    if kind == "base":
        result = encoder.avgpool(encoder.features(tensor)).flatten(1)
    else:
        result = encoder.forward_features(tensor)["x_norm_clstoken"]
    return result.detach().cpu().numpy()


def batch_prepare(row):
    image = read_image(row)
    return row["id"], preview(image), quality(image)


def transform_ready(image):
    array = np.array(image, dtype=np.uint8, copy=True)
    tensor = torch.from_numpy(array).permute(2, 0, 1).float() / 255
    return torchvision.transforms.functional.normalize(tensor, [0.485, .456, .406], [.229, .224, .225])


@torch.inference_mode()
def ready_features(encoder, device, kind, images):
    batch = torch.stack([transform_ready(img) for img in images]).to(device)
    if kind == "base":
        return encoder.avgpool(encoder.features(batch)).flatten(1).detach().cpu().numpy()
    return encoder.forward_features(batch)["x_norm_clstoken"].detach().cpu().numpy()


@lru_cache(maxsize=4)
def cached_manifest(path, version_ns):
    return load_json(path)


def manifests(root):
    path = root / "data" / "runtime.json"
    if not path.is_file():
        raise Problem("MISSING_ARTIFACT", "请先运行患者划分")
    return cached_manifest(path.resolve(), path.stat().st_mtime_ns)


def artifact_version(root):
    audit = load_json(root / "data" / "split_audit.json")
    return digest(str((audit["split_hash"], WEIGHTS, DINO_REVISION, PREPROCESS_VERSION)).encode())


def embed(root, progress):
    rows = [r for r in manifests(root) if r["valid"]]
    version = artifact_version(root)
    out = root / "models"
    out.mkdir(exist_ok=True, parents=True, mode=0o700)
    first = read_image(rows[0])
    samples = []
    for model_index, kind in enumerate(FILE_BY_MODEL):
        start = time.perf_counter()
        isolated = features(root, kind, [first])
        encoder, device = load_encoder(root, kind)
        comparison = ready_features(encoder, device, kind, [preview(first)])
        if not np.allclose(isolated, comparison, rtol=1e-5, atol=1e-5):
            raise Problem("PREPROCESS_PARITY_FAILED", f"{kind} 官方预处理对照失败")
        samples.append({"model": kind, "embedding_dim": isolated.shape[1],
                        "device": str(device), "smoke_seconds": time.perf_counter() - start,
                        "max_abs_delta": float(np.max(np.abs(isolated - comparison)))})
        prepared = []
        values = {}
        qualities = {}
        with ThreadPoolExecutor(max_workers=6) as pool:
            # Work in small blocks so decoded photographs cannot accumulate.
            for offset in range(0, len(rows), 24):
                block = list(pool.map(batch_prepare, rows[offset:offset+24]))
                prepared = [entry[1] for entry in block]
                vectors = ready_features(encoder, device, kind, prepared)
                for (id_, _, metrics), vector in zip(block, vectors):
                    values[id_] = vector
                    qualities[id_] = metrics
                progress(model_index * len(rows) + min(offset + 24, len(rows)), len(rows) * 2)
        save_joblib(out / f"{kind}_embeddings.joblib", {"version": version, "values": values,
                                                       "quality": qualities})
        load_encoder.cache_clear()
    receipt = {"status": "ready", "version": version, "checks": samples, "count": len(rows),
               "torch": torch.__version__, "torchvision": torchvision.__version__,
               "weights": WEIGHTS, "dino_revision": DINO_REVISION, "transform": PREPROCESS_VERSION}
    write_json(out / "encoder_checks.json", receipt)
    return receipt


def save_joblib(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    joblib.dump(obj, tmp)
    tmp.replace(path)


def matrix(root, kind, split):
    data = get_embeddings(root, kind)
    truth = load_json(root / "data" / "truth" / f"{split}.json")
    rows = [r for r in truth if r["id"] in data["values"]]
    return (np.stack([data["values"][r["id"]] for r in rows]),
            np.array([r["y"] for r in rows]), [r["cluster"] for r in rows])


def get_embeddings(root, kind):
    data = load_artifact(root / "models" / f"{kind}_embeddings.joblib")
    if data["version"] != artifact_version(root):
        raise Problem("MODEL_VERSION_MISMATCH", "特征缓存版本与划分不匹配")
    return data


def load_artifact(path):
    if not path.is_file():
        raise Problem("UNTRAINED_HEAD", f"需要准备 {path.name}")
    return joblib.load(path)


def train(root, progress):
    trained = {}
    for index, kind in enumerate(FILE_BY_MODEL, 1):
        x, y, groups = matrix(root, kind, "base_train")
        folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(x, y, groups))
        options = []
        for c in (.1, 1., 10.):
            loss = []
            for fit, val in folds:
                pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
                pipeline.fit(x[fit], y[fit])
                loss.append(log_loss(y[val], pipeline.predict_proba(x[val]), labels=[0, 1]))
            options.append((float(np.mean(loss)), c))
        loss, best = min(options)
        pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=best, max_iter=2000)).fit(x, y)
        save_joblib(root / "models" / f"{kind}_uncalibrated.joblib",
                    {"head": pipeline, "version": artifact_version(root), "C": best, "cv_nll": loss})
        trained[kind] = {"n": len(y), "C": best, "cv_nll": loss}
        progress(index, 2)
    return trained


def calibration_point(logits, labels):
    if min(np.bincount(labels, minlength=2)) < 10:
        return {"temperature": 1., "threshold": .5, "status": "insufficient_calibration"}
    objective = lambda log_t: log_loss(labels, expit(logits / np.exp(log_t)), labels=[0, 1])
    result = minimize_scalar(objective, bounds=(-5, 5), method="bounded")
    temperature = float(np.exp(result.x))
    scores = expit(logits / temperature)
    eligible = []
    for threshold in np.unique(scores):
        sensitivity = float((scores[labels == 1] >= threshold).mean())
        if sensitivity >= .90:
            specificity = float((scores[labels == 0] < threshold).mean())
            eligible.append((-specificity, float(threshold), sensitivity))
    neg_spec, threshold, sensitivity = min(eligible)
    return {"temperature": temperature, "threshold": threshold, "sensitivity": sensitivity,
            "specificity": -neg_spec, "nll": float(result.fun),
            "uncalibrated_nll": float(objective(0)), "status": "ready" if -neg_spec >= .30 else
            "base_operating_point_weak"}


def calibrate(root, progress):
    cards = {}
    for index, kind in enumerate(FILE_BY_MODEL, 1):
        artifact = load_artifact(root / "models" / f"{kind}_uncalibrated.joblib")
        if artifact["version"] != artifact_version(root):
            raise Problem("MODEL_VERSION_MISMATCH", "分类头所属划分已变更")
        x, y, _ = matrix(root, kind, "base_calibration")
        stats = calibration_point(artifact["head"].decision_function(x), y)
        artifact.update(stats)
        target = root / "models" / f"{kind}.joblib"
        save_joblib(target, artifact)
        cards[kind] = {**stats, "calibration_n": len(y), "head_hash": digest(target.read_bytes()),
                       "encoder_hash": WEIGHTS[FILE_BY_MODEL[kind]], "artifact_version": artifact["version"],
                       "C": artifact["C"], "transform": PREPROCESS_VERSION}
        progress(index, 2)
    write_json(root / "models" / "model_cards.json", cards)
    return cards


@lru_cache(maxsize=8)
def cached_artifact(path, version_ns):
    return load_artifact(path)


def fitted(root, kind):
    path = root / "models" / f"{kind}.joblib"
    if not path.is_file():
        raise Problem("UNTRAINED_HEAD", "请先训练并校准真实模型")
    artifact = cached_artifact(path.resolve(), path.stat().st_mtime_ns)
    if artifact["version"] != artifact_version(root):
        raise Problem("MODEL_VERSION_MISMATCH", "分类头版本与数据划分不匹配")
    return artifact


def raw_logits(model, vectors):
    return model["head"].decision_function(vectors)


def predict(root, progress):
    model = fitted(root, "base")
    embeddings = get_embeddings(root, "base")
    rows = manifests(root)
    all_valid = [(r["id"], embeddings["values"][r["id"]]) for r in rows if r["id"] in embeddings["values"]]
    logits = dict(zip((id_ for id_, _ in all_valid), raw_logits(model, np.stack([v for _, v in all_valid]))))
    cases = []
    for index, row in enumerate(rows, 1):
        id_ = row["id"]
        logit = float(logits[id_]) if id_ in logits else None
        score = float(expit(logit / model["temperature"])) if logit is not None else None
        cases.append({"id": id_, "p": score, "base": int(score >= model["threshold"]) if score is not None else None,
                      "logit": logit, "risk": score, "observations": {}, "excluded": [], "stale": [],
                      "quality": embeddings["quality"].get(id_, {}), "roi": None, "split": row["split"]})
        if index % 128 == 0:
            progress(index, len(rows))
    write_json(root / "models" / "predictions.json", {
        "head_hash": digest((root / "models" / "base.joblib").read_bytes()), "cases": cases,
    })
    return {"count": len(rows), "successful": len(logits), "threshold": model["threshold"]}


def real_cases(root, split, *, formal=False):
    if split not in {"riskfit", "policy_validation", "internal_test"} or split == "internal_test" and not formal:
        raise Problem("INVALID_SPLIT", "网页运行仅支持开发批次，正式测试须走锁定流程")
    fitted(root, "base")
    path = root / "models" / "predictions.json"
    if not path.is_file():
        raise Problem("MODEL_PREDICTIONS_REQUIRED", "请先生成固定基础预测")
    predictions = load_json(path)
    if predictions["head_hash"] != digest((root / "models" / "base.joblib").read_bytes()):
        raise Problem("MODEL_VERSION_MISMATCH", "基础预测版本不匹配")
    return [row for row in predictions["cases"] if row["split"] == split]


def probe_images(image):
    # Generate geometry from a bounded, aspect-preserving copy of the full image.
    # The alter-then-preprocess pipeline uses the original orientation and view.
    image = image.copy()
    image.thumbnail((960, 960), Image.Resampling.LANCZOS)
    pixels = np.asarray(image)
    pad = max(1, int(max(image.size) * .11))
    padded = Image.fromarray(np.pad(pixels, ((pad, pad), (pad, pad), (0, 0)), mode="reflect"))
    rotated = []
    for angle in (-5, 5):
        item = padded.rotate(angle, Image.Resampling.BICUBIC, expand=False)
        width, height = image.size
        extra = ceil_margin(width, height)
        rotated.append(item.crop((pad-extra, pad-extra, pad+width+extra, pad+height+extra)))
    data = io.BytesIO()
    image.save(data, "JPEG", quality=90)
    data.seek(0)
    with Image.open(data) as decoded:
        rotated.append(decoded.copy())
    return rotated


def ceil_margin(width, height):
    return int(max(width, height) * .047 + 1)


def runtime_capabilities(root):
    status = model_status(root)
    return ([SECOND] if status["second"]["head"] else []) + [STABILITY, CROP]


def manifest_row(root, case_id):
    row = next((r for r in manifests(root) if r["id"] == case_id and r["valid"]), None)
    if row is None:
        raise Problem("NOT_FOUND", "图像资产不可用", 404)
    return row


def image_path(root, case_id, view):
    if view not in {"original", "model"}:
        raise Problem("NOT_FOUND", "预览类型不存在", 404)
    row = manifest_row(root, case_id)
    key = row["file_hash"] + view
    target = root / "previews" / f"{key}.jpg"
    if not target.is_file():
        image = read_image(row)
        if view == "model":
            image = preview(image)
        else:
            image.thumbnail((1100, 1100), Image.Resampling.LANCZOS)
        target.parent.mkdir(exist_ok=True)
        from uuid import uuid4
        tmp = target.with_suffix(f".{uuid4().hex}.tmp")
        image.save(tmp, "JPEG", quality=92)
        tmp.replace(target)
    return target


def tool_version(root, action):
    model_path = root / "models" / ("second.joblib" if action == SECOND else "base.joblib")
    return digest(model_path.read_bytes() + TOOL_VERSION.encode() + PREPROCESS_VERSION.encode())


def real_tool(root, case, action):
    start = time.perf_counter()
    row = manifest_row(root, case["id"])
    version = tool_version(root, action)
    key = digest(str((row["file_hash"], action, version, case.get("roi") if action == CROP else None)).encode())
    cache = root / "tool_cache" / f"{key}.json"
    if cache.exists():
        result = load_json(cache)
        if action == SECOND and result["status"] == "ok":
            result["delta"] = result["logit"] - case["logit"]
        return {**result, "cache_hit": True, "physical_forwards": 0,
                "seconds": time.perf_counter() - start}
    image = read_image(row)
    if action == SECOND:
        model = fitted(root, "second")
        embedding_cached = case["split"] == "riskfit"
        if embedding_cached:
            data = get_embeddings(root, "second")
            vectors = data["values"][case["id"]][None, :]
        else:
            vectors = features(root, "second", [image])
        logit = float(raw_logits(model, vectors)[0])
        result = {"logit": logit, "score": float(expit(logit / model["temperature"])),
                  "delta": logit - case["logit"], "physical_forwards": int(not embedding_cached),
                  "embedding_cache_hit": embedding_cached}
    else:
        model = fitted(root, "base")
        if action == CROP:
            if not case["roi"]:
                return {"status": "unavailable", "error_code": "ROI_REQUIRED"}
            x0, y0, x1, y1 = case["roi"]
            dx, dy = (x1-x0)/8, (y1-y0)/8
            box = (int(max(0, x0-dx)*image.width), int(max(0, y0-dy)*image.height),
                   int(min(1, x1+dx)*image.width), int(min(1, y1+dy)*image.height))
            images = [image.crop(box)]
        else:
            images = probe_images(image)
        logits = raw_logits(model, features(root, "base", images))
        scores = expit(logits / model["temperature"])
        result = {"scores": scores.tolist(), "std": float(scores.std()),
                  "max_delta": float(np.max(np.abs(scores - case["p"]))),
                  "physical_forwards": len(images)}
    result.update(status="ok", tool_version=version, input_hash=row["file_hash"],
                  score_type="calibrated_model_score", seconds=time.perf_counter() - start, cache_hit=False)
    write_json(cache, result)
    return result


def update_risk(root, case, empty=False):
    from .risk import score_case
    risk, mask = score_case(root, case, empty=empty)
    case.update(risk=risk, risk_model=mask)


def gain_function(root):
    from .risk import gain_function as load_gain
    return load_gain(root)


def prepare_vision(task, root, progress):
    if task == "riskfit":
        from .risk import train_risk
        return train_risk(root, progress)
    return {"embed": embed, "train": train, "calibrate": calibrate, "predict": predict}[task](root, progress)
