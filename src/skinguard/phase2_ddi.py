"""Local, image-level DDI transfer audit with a frozen PAD model."""
import csv
import hashlib
import io
import time
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from .data import digest, load_json, write_json
from .runtime import SECOND
from .store import Problem, encode

GROUPS = {"12": "I–II", "34": "III–IV", "56": "V–VI"}
SPLIT = "ddi_external"
DIAGNOSES = ("MEL", "BCC", "SCC", "ACK", "other_malignant", "other_nonmalignant")
REQUIRED_COLUMNS = {"DDI_ID", "DDI_file", "skin_tone", "malignant", "disease"}


def _require_authorized(authorized):
    if authorized is not True:
        raise Problem("DATA_ACCESS_REQUIRED", "DDI 须确认本地非商业研究使用授权", 403)


def _metadata(path):
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise Problem("DDI_METADATA_REQUIRED", "无法读取本地 DDI 发布元数据") from exc
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    if not REQUIRED_COLUMNS <= set(reader.fieldnames or ()):
        raise Problem("INVALID_METADATA", "DDI 缺少发布版必需字段")
    rows = []
    ids = set()
    files = set()
    for i, row in enumerate(reader, 2):
        file = row["DDI_file"]
        row_id = row["DDI_ID"]
        malignant = (row["malignant"] or "").strip().casefold()
        group = (row["skin_tone"] or "").strip()
        if (not file or "/" in file or "\\" in file or Path(file).suffix.lower() != ".png"
                or not row_id or row_id in ids or file in files or malignant not in {"true", "false"}
                or group not in GROUPS):
            raise Problem("INVALID_METADATA", f"DDI 第 {i} 行的标识、路径或标签无效")
        ids.add(row_id)
        files.add(file)
        rows.append((row_id, file, GROUPS[group], int(malignant == "true"), row["disease"] or ""))
    if not rows:
        raise Problem("INVALID_METADATA", "DDI 发布元数据为空")
    return digest(payload), rows, list(reader.fieldnames)


def _asset(root, filename):
    candidate = (root / filename).resolve()
    if candidate.parent != root:
        raise Problem("DDI_IMAGE_PATH", "DDI 图像不在已登记的本地目录中", 403)
    return candidate


def _diagnosis(disease, outcome):
    disease = disease.strip().casefold()
    if "melanoma" in disease and "non-melanoma" not in disease and "nonmelanoma" not in disease and outcome:
        return "MEL"
    if "basal cell carcinoma" in disease and outcome:
        return "BCC"
    if "squamous cell carcinoma" in disease and outcome:
        return "SCC"
    if "actinic keratosis" in disease and not outcome:
        return "ACK"
    return "other_malignant" if outcome else "other_nonmalignant"


def _parse_and_inspect(data_root, model_root=None):
    data = Path(data_root) / "ddi_data"
    image_root = (data / "Files_files").resolve()
    metadata_sha, rows, fields = _metadata(data / "ddi_metadata.csv")
    mirror = image_root / "ddi_metadata.csv"
    mirror_sha, equivalent = None, None
    if mirror.exists():
        mirror_sha, other, _ = _metadata(mirror)
        equivalent = sorted(rows) == sorted(other)
        if not equivalent:
            raise Problem("DDI_METADATA_MISMATCH", "DDI 两份发布元数据内容不一致")

    pad_hashes = set()
    if model_root and (audit_path := Path(model_root) / "data" / "image_audit.json").is_file():
        pad_data = load_json(audit_path)["images"]
        pad_hashes = {values[0] for values in pad_data.values() if values[0]}
    files = {}
    truth = []
    groups = {group: {"registered": 0, "malignant": 0} for group in GROUPS.values()}
    manifest = []
    for _, filename, group, outcome, disease in rows:
        asset = _asset(image_root, filename)
        file_hash = digest(asset.read_bytes()) if asset.is_file() else None
        id_ = digest(f"ddi-image-v1:{metadata_sha}:{filename}".encode())[:24]
        manifest.append({"id": id_, "path": str(asset), "image_sha256": file_hash})
        truth.append({"id": id_, "y": outcome, "group": group, "diagnosis": _diagnosis(disease, outcome)})
        groups[group]["registered"] += 1
        groups[group]["malignant"] += outcome
        files[filename] = file_hash
    counts = Counter(value for value in files.values() if value)
    actual = {p.name for p in image_root.glob("*.png") if p.is_file()}
    registered = set(files)
    inventory_sha = digest(encode(sorted(files.items())).encode())
    return {
        "dataset": "DDI",
        "dataset_doi": "10.71718/kqee-3z39",
        "reference": "https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images",
        "research_use_agreement": "https://ddi-dataset.github.io/#accessing-dataset",
        "mode": "external_exploratory",
        "unit": "image",
        "historical_exposure": "previously accessed",
        "registered_images": len(rows),
        "available_images": len(rows) - sum(value is None for value in files.values()),
        "malignant": sum(row["y"] for row in truth),
        "reference_skin_tone_missing": 0,
        "patient_id_available": False,
        "lesion_id_available": False,
        "official_release_patients": 570,
        "official_release_images": 656,
        "groups": groups,
        "metadata_sha256": metadata_sha,
        "metadata_field_names": fields,
        "mirror_sha256": mirror_sha,
        "mirror_semantic_equivalence": equivalent,
        "image_inventory_sha256": inventory_sha,
        "missing_images": len(registered - actual),
        "unregistered_images": len(actual - registered),
        "exact_duplicate_file_images": sum(repeats for repeats in counts.values() if repeats > 1),
        "exact_pad_overlap_image_count": (
            sum(value in pad_hashes for value in files.values()) if pad_hashes else None),
        "pad_hash_reference_images": len(pad_hashes),
        "overlap_limit": "exact compressed-file comparison; transformed or perceptually similar images are not ruled out",
        "patient_cluster_limit": "release lacks a patient or lesion mapping; estimates are descriptive and images may be related",
    }, manifest, truth


def inspect_ddi(data_root, *, model_root=None):
    """Return aggregate release inventory without running either model."""
    audit, _, _ = _parse_and_inspect(data_root, model_root)
    return audit


def model_bindings(root):
    root = Path(root)
    return {
        name: digest((root / "models" / f"{name}.joblib").read_bytes())
        for name in ("base", "second", "risk")
    }


def _locked_inputs(root, lock_path, audit):
    lock = load_json(Path(lock_path))
    scope = lock.get("ddi") or {}
    if scope.get("enabled") is not True or scope.get("tools") != [SECOND] or scope.get("remote_api") is not False:
        raise Problem("DDI_LOCK_REQUIRED", "须预先锁定 DDI 本地第二模型流程")
    if scope.get("metadata_sha256") != audit["metadata_sha256"]:
        raise Problem("DDI_LOCK_MISMATCH", "DDI 元数据与实验锁不同")
    if scope.get("image_inventory_sha256") not in {None, audit["image_inventory_sha256"]}:
        raise Problem("DDI_LOCK_MISMATCH", "DDI 图像清单与实验锁不同")
    bindings = model_bindings(root)
    expected = scope.get("model_sha256")
    if expected is None:
        # The original result embeds the hashes of the only permitted PAD heads.
        parent = load_json(Path(__file__).resolve().parents[2] / "results" / "experiment_lock.json")
        expected = {name: parent["fingerprints"][f"{name}.joblib"] for name in bindings}
    if expected != bindings:
        raise Problem("DDI_MODEL_MISMATCH", "DDI 分类头与锁定的 PAD 分类头不同")
    return bindings, digest(Path(lock_path).read_bytes())


def _image_payload(asset):
    payload = Path(asset["path"]).read_bytes()
    if digest(payload) != asset["image_sha256"]:
        raise Problem("DDI_IMAGE_VERSION_MISMATCH", "DDI 图像内容与锁定清单不一致")
    return payload


def _open(asset):
    with Image.open(io.BytesIO(_image_payload(asset))) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def prepare_ddi(root, data_root, *, authorized, lock_path, progress=None):
    """Prepare fixed, unlabeled base outputs and a separate private truth stream."""
    _require_authorized(authorized)
    from scipy.special import expit
    from .vision import fitted, load_encoder, preview, quality, raw_logits, ready_features

    root = Path(root)
    audit, manifest, truth = _parse_and_inspect(data_root, root)
    model_sha, lock_sha = _locked_inputs(root, lock_path, audit)
    state = root / "ddi"
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    if (state / "predictions.json").is_file():
        former = load_json(state / "predictions.json")
        if (former["model_sha256"], former["image_inventory_sha256"], former["lock_sha256"]) == (
                model_sha, audit["image_inventory_sha256"], lock_sha):
            return dict(former["preparation"], reused=True)
    model = fitted(root, "base")
    encoder, device = load_encoder(root, "base")
    cases = []
    failures = Counter()
    start = time.perf_counter()
    for offset in range(0, len(manifest), 24):
        batch = []
        images = []
        for asset in manifest[offset:offset+24]:
            row = {"id": asset["id"], "p": None, "base": None, "logit": None, "risk": None,
                   "observations": {}, "excluded": [], "stale": [], "quality": {}, "roi": None,
                   "dataset": "ddi", "split": SPLIT}
            cases.append(row)
            if asset["image_sha256"] is None:
                row["prediction_failure"] = "MISSING_IMAGE"
                failures["MISSING_IMAGE"] += 1
                continue
            try:
                image = _open(asset)
                row["quality"] = quality(image)
                images.append(preview(image))
                batch.append(row)
            except (OSError, ValueError, Image.DecompressionBombError):
                row["prediction_failure"] = "UNREADABLE_IMAGE"
                failures["UNREADABLE_IMAGE"] += 1
        if images:
            vector = ready_features(encoder, device, "base", images)
            for row, value in zip(batch, raw_logits(model, vector)):
                score = float(expit(float(value) / model["temperature"]))
                row.update(p=score, base=int(score >= model["threshold"]), logit=float(value), risk=score)
        if progress:
            progress(len(cases), len(manifest))
    prep = {
        "registered": len(cases),
        "scored": len(cases) - sum(failures.values()),
        "failures": dict(failures),
        "base_threshold": model["threshold"],
        "initial_positives": sum(case["base"] == 1 for case in cases),
        "initial_negatives": sum(case["base"] == 0 for case in cases),
        "inference_seconds": time.perf_counter() - start,
        "model_sha256": model_sha,
        "lock_sha256": lock_sha,
        "image_inventory_sha256": audit["image_inventory_sha256"],
        "base_inference_cache": "new",
        "clinical_data_sent_to_provider": False,
    }
    write_json(state / "assets.json", manifest)
    write_json(state / "truth" / "reference.json", truth)
    write_json(state / "predictions.json", {
        "model_sha256": model_sha, "lock_sha256": lock_sha,
        "image_inventory_sha256": audit["image_inventory_sha256"],
        "preparation": prep, "cases": cases,
    })
    return prep


def real_cases(root, *, authorized):
    _require_authorized(authorized)
    state = load_json(Path(root) / "ddi" / "predictions.json")
    if state["model_sha256"] != model_bindings(root):
        raise Problem("DDI_MODEL_MISMATCH", "已准备的 DDI 批次与当前 PAD 模型版本不同")
    return state["cases"]


def load_truth(root, *, authorized):
    """Call only in the isolated evaluator, after the automatic trajectory is sealed."""
    _require_authorized(authorized)
    return load_json(Path(root) / "ddi" / "truth" / "reference.json")


def _find_asset(root, id_):
    from .vision import cached_manifest

    path = Path(root) / "ddi" / "assets.json"
    asset = next((a for a in cached_manifest(path.resolve(), path.stat().st_mtime_ns) if a["id"] == id_), None)
    if not asset or not asset["image_sha256"]:
        raise Problem("NOT_FOUND", "DDI 图像不可用", 404)
    return asset


def image_bytes(root, case_id, view, *, authorized):
    _require_authorized(authorized)
    if view != "original":
        raise Problem("DDI_PREVIEW_LIMITED", "DDI 仅显示本地原图，模型输入预处理不生成派生预览", 403)
    return _image_payload(_find_asset(root, case_id)), "image/png"


def real_tool(root, case, action):
    """Run DINO only when requested; replay a cached observation with no physical recompute."""
    if case.get("dataset") != "ddi" or action != SECOND:
        raise Problem("DDI_TOOL_UNAVAILABLE", "该工具不在 DDI 锁定清单中")
    from scipy.special import expit
    from .vision import features, fitted, raw_logits, tool_version

    root = Path(root)
    start = time.perf_counter()
    version = tool_version(root, SECOND)
    asset = _find_asset(root, case["id"])
    key = hashlib.sha256(encode([asset["image_sha256"], version]).encode()).hexdigest()
    path = root / "ddi" / "tool_cache" / f"{key}.json"
    reused = path.is_file()
    if reused:
        observed = load_json(path)
    else:
        model = fitted(root, "second")
        logits = raw_logits(model, features(root, "second", [_open(asset)]))
        logit = float(logits[0])
        observed = {"logit": logit, "score": float(expit(logit / model["temperature"])),
                    "status": "ok", "tool_version": version, "score_type": "calibrated_model_score"}
        write_json(path, observed)
    return observed | {"delta": observed["logit"] - case["logit"], "cache_hit": reused,
                       "physical_forwards": 0 if reused else 1, "seconds": time.perf_counter() - start}


def _binary_metrics(cases, labels, captured):
    from sklearn.metrics import average_precision_score, roc_auc_score
    from .evaluation import ratio

    valid = [case for case in cases if case["base"] is not None]
    trues = [labels[case["id"]] for case in valid]
    scores = [case["p"] for case in valid]
    tp = sum(labels[case["id"]] == 1 and case["base"] == 1 for case in valid)
    fp = sum(labels[case["id"]] == 0 and case["base"] == 1 for case in valid)
    tn = sum(labels[case["id"]] == 0 and case["base"] == 0 for case in valid)
    fn = sum(labels[case["id"]] == 1 and case["base"] == 0 for case in valid)
    covered = len(set(trues)) == 2
    malignant = sum(labels[case["id"]] for case in cases)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
        "auroc": float(roc_auc_score(trues, scores)) if covered else None,
        "auprc": float(average_precision_score(trues, scores)) if covered else None,
        "base_fn_per_malignant": ratio(fn, malignant),
        "queue_coverage_malignant": ratio(tp + captured, malignant),
    }


def score_run(run, truth):
    """Join labels only after sealing and publish aggregate metrics only."""
    from .evaluation import evaluate, metrics
    from .runtime import queues

    labels = {row["id"]: row["y"] for row in truth}
    cases = run["cases"]
    if len(labels) != len(truth) or {c["id"] for c in cases} != set(labels):
        raise Problem("DDI_TRUTH_MISMATCH", "封存 DDI 批次与原始评估病例集不同")
    report = evaluate(run, truth)
    review = {c["id"] for c in queues(run)["reviews"]}
    report.update(_binary_metrics(cases, labels, report["captured_fn"]))
    report.update(dataset="ddi", analysis="external_exploratory", unit="image", historical_exposure=True,
                  patient_id_available=False, interval_type="descriptive_no_cluster_intervals")

    def grouped(field, keys):
        values = {}
        for key in keys:
            ids = {row["id"] for row in truth if row[field] == key}
            members = [case for case in cases if case["id"] in ids]
            detail = metrics(members, ids & review, labels)
            detail["small_events"] = min(detail["malignant"], detail["initial_fn"]) < 20
            values[key] = detail | _binary_metrics(members, labels, detail["captured_fn"])
        return values

    report["groups"] = grouped("group", GROUPS.values())
    report["diagnoses"] = grouped("diagnosis", DIAGNOSES)
    gaps = {}
    for metric in ("base_fn_per_malignant", "residual_all", "capture", "review_rate"):
        scores = [group[metric] for group in report["groups"].values() if group[metric] is not None]
        gaps[metric] = {"usable_groups": len(scores), "gap": max(scores) - min(scores) if len(scores) >= 2 else None}
    report["group_gaps"] = gaps
    return report
