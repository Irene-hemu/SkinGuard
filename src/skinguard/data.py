"""Local PAD ingestion and isolated split manifests."""
import csv
import hashlib
import io
import json
import os
import random
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps

from .store import Problem, encode

LABELS = {"BCC": 1, "SCC": 1, "MEL": 1, "ACK": 0, "NEV": 0, "SEK": 0}
SPLITS = {"base_train": .4, "base_calibration": .1, "riskfit": .2,
          "policy_validation": .1, "internal_test": .2}
SEED = 20261210


def digest(data):
    return hashlib.sha256(data).hexdigest()


def data_root():
    """Resolve the dataset root, read-only. Never write into the returned path.

    Order: ``SKINGUARD_DATA_ROOT`` environment variable, then the project-root
    ``.env`` file, then the historical default ``Path("../Data")``.
    """
    value = os.environ.get("SKINGUARD_DATA_ROOT")
    if not value:
        from .llm_client import load_env
        value = load_env().get("SKINGUARD_DATA_ROOT")
    return Path(value) if value else Path("../Data")


def resolve_report(path, fallback=None):
    """Return a real report directory, following git symlink text pointers.

    On Windows a checked-out symlink can land as a small regular file whose
    contents are the link target (e.g. ``../phase9/Final_rescue``). When the
    path is not an actual directory, the pointer text is read and resolved
    relative to the pointer's own directory. ``fallback`` is an optional
    explicit directory used when the pointer cannot be read.
    """
    path = Path(path)
    if path.is_dir():
        return path
    if path.is_file():
        try:
            target = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            target = ""
        if target and "\n" not in target and len(target) < 500:
            resolved = (path.parent / target).resolve()
            if resolved.is_dir():
                return resolved
    if fallback is not None and Path(fallback).is_dir():
        return Path(fallback)
    return path


def write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    temp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    temp.write_text(encode(data), encoding="utf-8")
    temp.replace(path)


def assign_splits(rows, *, with_groups=False):
    parent = {row["id"]: row["id"] for row in rows}

    def find(case):
        while case != parent[case]:
            parent[case] = parent[parent[case]]
            case = parent[case]
        return case

    def join(a, b):
        a, b = sorted((find(a), find(b)))
        parent[b] = a

    index = {}
    for row in sorted(rows, key=lambda r: r["id"]):
        for key in ("patient", "lesion", "raw_lesion", "sha", "duplicate"):
            value = row.get(key)
            if value:
                previous = index.setdefault((key, value), row["id"])
                join(previous, row["id"])

    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        groups[find(row["id"])].append(row)
    counts = Counter(row["y"] for row in rows)
    case_count = {split: Counter() for split in SPLITS}
    sequence = list(groups.values())
    random.Random(SEED).shuffle(sequence)
    sequence.sort(key=len, reverse=True)
    assigned = {}
    for cases in sequence:
        classes = Counter(row["y"] for row in cases)

        def marginal_error(split):
            weight = SPLITS[split]
            return sum(((case_count[split][label] + n - weight * counts[label]) ** 2 -
                        (case_count[split][label] - weight * counts[label]) ** 2)
                       / max(1, weight * counts[label]) for label, n in classes.items())

        selected = min(SPLITS, key=marginal_error)
        for row in cases:
            assigned[row["id"]] = selected
        case_count[selected].update(classes)
    return (assigned, {case: find(case) for case in parent}) if with_groups else assigned


def skin_group(raw):
    if raw in {"1", "2", "1.0", "2.0"}:
        return "I–II"
    if raw in {"3", "4", "3.0", "4.0"}:
        return "III–IV"
    if raw in {"5", "6", "5.0", "6.0"}:
        return "V–VI"
    return "unknown"


def check_image(item):
    name, source = item
    archive, entry = source
    with zipfile.ZipFile(archive) as z:
        payload = z.read(entry)
    file_hash = digest(payload)
    try:
        with Image.open(io.BytesIO(payload)) as loaded:
            image = ImageOps.exif_transpose(loaded).convert("RGB")
            dimensions = image.size
            pixel_hash = digest(f"{dimensions}".encode() + image.tobytes())
            small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            pixels = list(small.getdata())
            dhash = sum((pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
                        for y in range(8) for x in range(8))
    except (OSError, ValueError, Image.DecompressionBombError):
        return name, file_hash, None, None, None
    return name, file_hash, pixel_hash, dimensions, f"{dhash:016x}"


def prepare(root, data_root, split=False, progress=lambda *_: None):
    state = root / "data"
    pad = data_root / "PAD-UFES-20"
    try:
        with (pad / "metadata.csv").open(encoding="utf-8-sig", newline="") as handle:
            metadata = list(csv.DictReader(handle))
    except OSError as exc:
        raise Problem("DATA_ACCESS_REQUIRED", "未找到 PAD 官方元数据") from exc
    required = {"img_id", "patient_id", "lesion_id", "diagnostic", "fitspatrick"}
    if not metadata or not required <= set(metadata[0]):
        raise Problem("INVALID_METADATA", "PAD 元数据缺少必要列")
    archive_index = {}
    for archive in sorted((pad / "images").glob("*.zip")):
        with zipfile.ZipFile(archive) as z:
            for entry in z.namelist():
                path = PurePosixPath(entry)
                if not entry.startswith("__MACOSX/") and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    if path.name in archive_index:
                        raise Problem("DUPLICATE_ARCHIVE_NAME", "ZIP 中存在重复图像文件名")
                    archive_index[path.name] = (archive, entry)

    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    audit_key = digest(encode([digest((pad / "metadata.csv").read_bytes()),
                              [(a.name, a.stat().st_size, a.stat().st_mtime_ns)
                               for a in sorted({a for a, _ in archive_index.values()})]]).encode())
    audit_cache = state / "image_audit.json"
    if audit_cache.exists() and (cache := json.loads(audit_cache.read_text()))["key"] == audit_key:
        checked = cache["images"]
    else:
        checked = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            for count, (name, *record) in enumerate(pool.map(check_image, archive_index.items()), 1):
                checked[name] = record
                if count % 24 == 0:
                    progress(count, len(archive_index))
        write_json(audit_cache, {"key": audit_key, "images": checked})

    by_lesion = defaultdict(list)
    issues = Counter()
    for row in metadata:
        label = LABELS.get(row["diagnostic"])
        name = row["img_id"]
        if label is None or not row["patient_id"] or not row["lesion_id"]:
            issues["unresolved_metadata"] += 1
            continue
        archive = archive_index.get(name)
        file_hash, pixel_hash, dimensions, dhash = checked.get(name, [None] * 4)
        if not pixel_hash:
            issues["invalid_or_missing_image"] += 1
        lesion = (row["patient_id"], row["lesion_id"])
        case_id = digest(f'pad-v1:{lesion[0]}:{lesion[1]}'.encode())[:24]
        by_lesion[lesion].append({
            "id": case_id, "y": label, "patient": row["patient_id"], "lesion": ":".join(lesion),
            "raw_lesion": row["lesion_id"], "group": skin_group(row["fitspatrick"]), "sha": pixel_hash or file_hash,
            "file_hash": file_hash, "dimensions": dimensions, "valid": pixel_hash is not None,
            "duplicate": dhash, "source": [str(archive[0].resolve()), archive[1]] if archive else None,
        })

    selected = []
    for lesion_images in by_lesion.values():
        if len({r["y"] for r in lesion_images}) != 1:
            issues["lesion_label_conflict"] += 1
            continue
        # Select by raw content digest. Decode validity does not influence selection.
        representative = min(lesion_images, key=lambda row: row["file_hash"] or "~")
        # All duplicate links carry through the lesion representative.
        selected.append(dict(representative,
                             linked=[(r["sha"], r["duplicate"]) for r in lesion_images]))
    # Connect repeated views across lesions before splitting. Equal perceptual hashes
    # are grouped conservatively even if they are only possible duplicates.
    graph_rows = []
    for row in selected:
        for index, pair in enumerate(row["linked"]):
            graph_rows.append(dict(row, id=f'{row["id"]}/{index}', sha=pair[0], duplicate=pair[1]))
    assignment, components = assign_splits(graph_rows, with_groups=True)
    memberships = {row["id"]: assignment[f'{row["id"]}/0'] for row in selected}
    for row in selected:
        row["cluster"] = components[f'{row["id"]}/0']
    raw_lesions = defaultdict(set)
    for patient_id, lesion_id in by_lesion:
        raw_lesions[lesion_id].add(patient_id)
    distribution = {name: {"n": 0, "malignant": 0, "groups": {}} for name in SPLITS}
    for row in selected:
        stats = distribution[memberships[row["id"]]]
        stats["n"] += 1
        stats["malignant"] += row["y"]
        stats["groups"][row["group"]] = stats["groups"].get(row["group"], 0) + 1
    report = {
        "dataset": "PAD-UFES-20 v1", "source_rows": len(metadata), "files": len(archive_index),
        "unique_patients": len({r["patient_id"] for r in metadata if r["patient_id"]}),
        "raw_lesion_ids": len(raw_lesions), "raw_lesion_ids_reused": sum(len(v) > 1 for v in raw_lesions.values()),
        "patient_lesion_pairs": len(by_lesion), "registered": len(selected), "issues": dict(issues),
        "label_map": LABELS, "split_stats": distribution, "historical_exposure": "unknown",
        "pretraining_overlap": "unknown", "split_hash": digest(encode(memberships).encode()) if split else None,
        "duplicate_policy": "exact pixels, equal 64-bit difference hash and shared raw lesion IDs across all lesion views",
    }
    if split:
        write_json(state / "runtime.json", [
            {k: row[k] for k in ("id", "sha", "file_hash", "dimensions", "valid", "source")}
            | {"split": memberships[row["id"]]} for row in selected
        ])
        for name in SPLITS:
            write_json(state / "truth" / f"{name}.json", [
                {k: r[k] for k in ("id", "y", "patient", "cluster", "group")} for r in selected
                if memberships[r["id"]] == name
            ])
        write_json(state / "split_manifest.json", memberships)
    write_json(state / ("split_audit.json" if split else "audit.json"), report)
    progress(len(archive_index), len(archive_index))
    return report


def ddi_index(data_root, *, authorized=False):
    if not authorized:
        raise Problem("DATA_ACCESS_REQUIRED", "DDI 外部审计须先确认研究使用协议")
    root = data_root / "ddi_data"
    with (root / "ddi_metadata.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output = []
    for row in rows:
        name = row["DDI_file"]
        flag = row["malignant"].casefold()
        if PurePosixPath(name).name != name or flag not in {"false", "true"}:
            raise Problem("INVALID_METADATA", "DDI 图像名或标签无效")
        output.append({"id": digest(f"ddi:{name}".encode())[:24], "image": root / "Files_files" / name,
                       "y": int(flag == "true"), "group": row["skin_tone"], "patient": None})
    return output


def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise Problem("MISSING_ARTIFACT", f"缺少准备产物 {path.name}") from exc
