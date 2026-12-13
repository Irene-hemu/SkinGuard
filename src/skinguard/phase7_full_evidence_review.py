"""Local, read-only, deidentified research replay. Never dispatch a worker."""
import hashlib
import json
from pathlib import Path

from .data import resolve_report
from .store import Problem


def replay(root, fold, rank):
    path = Path(root) / "phase7_p1"
    project = Path(__file__).resolve().parents[2]
    report = resolve_report(project / "reports/phase7_p1", project / "phase7/P1")
    proof = report / "P1_RANKING_SEAL.json"
    if fold not in range(4) or rank < 1:
        raise Problem("P1_RANGE", "折号或排名无效", 400)
    source = path / f"sealed{fold}.json"
    if not source.exists() or not proof.exists():
        raise Problem("P1_UNAVAILABLE", "本地无完整封存回放", 404)
    raw = source.read_bytes().rstrip()
    if hashlib.sha256(raw).hexdigest() != json.loads(proof.read_text())["folds"][str(fold)]:
        raise Problem("P1_INVALID", "封存校验失败", 409)
    data = json.loads(raw)
    scores = data["scores"]["A4"]
    if rank > len(scores):
        raise Problem("P1_RANGE", "排名超出本折范围", 400)

    def key(slot):
        tie = json.dumps([20261213, slot], separators=(",", ":")).encode()
        return -scores[slot], hashlib.sha256(tie).hexdigest()

    s = sorted(scores, key=key)[rank-1]
    row = data["rows"]["A4"][s]
    base = json.loads((path / f"base{fold}.json").read_text())
    return dict(workflow="phase7_full_evidence_review", mode="sealed_replay",
                fold=fold, rank=rank, n=len(scores), k=len(data["queues"]["A4"]),
                signals=base["cases"][s], calls=row["calls"], tokens=row["tokens"],
                history=row["history"], decision=row["decision"],
                references=[{k:d[k] for k in ("title", "section", "id", "text", "applicability")}
                            for d in row["docs"]],
                comparisons={a:s in data["queues"][a] for a in ("A4","S04","S05","S_nonLLM","S10")})
