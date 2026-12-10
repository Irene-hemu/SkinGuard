"""Bind an interactive run to the specific local artifacts it was created with."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from .store import Problem, encode

ARTIFACTS = ("data/runtime.json","data/split_audit.json","models/predictions.json",
             "models/base.joblib","models/second.joblib","models/risk.joblib")


@lru_cache(maxsize=128)
def _hash_at_version(path, version):
    return sha256(path.read_bytes()).hexdigest()


def generation(root):
    files = {}
    for name in ARTIFACTS:
        path = (Path(root) / name).resolve()
        try:
            status = path.stat()
        except FileNotFoundError:
            files[name] = None
        else:
            files[name] = _hash_at_version(path,(status.st_mtime_ns,status.st_ino,status.st_size))
    return sha256(encode(files).encode()).hexdigest()


def require_generation(root, run):
    if run["mode"] == "real" and run.get("generation") != generation(root):
        raise Problem("MODEL_VERSION_MISMATCH", "数据或模型产物已更新，请创建新批次。既有轨迹仍可查看。")
