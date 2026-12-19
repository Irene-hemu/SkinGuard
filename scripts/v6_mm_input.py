"""Frozen P0 joint evidence; no target outcomes or model risks in prompt construction."""

from pathlib import Path
import csv
import json
import hashlib
import random
from itertools import product
from v6_optics import optics

BASE = Path(".runtime/v6_p0_9b")
RUN = Path(".runtime/v6_mm")
REPORT = Path("reports/v6_mm")
CARDS = Path("../期末项目/project/src/knowledge_lab_20261217/contrasts.psv")
ARMS = ["M1", "M2", "M3", "M4", "SO", "SK"]
GRID = [10, 15, 20, 25, 30]
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODEL = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots" / REV


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_path(i):
    return Path(f"../Data/ddi_data/Files_files/{i:06d}.png")


def cards():
    with CARDS.open(encoding="utf-8-sig") as f:
        return {a["id"]: a for a in csv.DictReader(f, delimiter="|")}


def card(r):
    return "G02" if r["obs"]["red"] > 40 else "G01"


def frozen():
    rows = json.loads((BASE / "inputs.json").read_text())
    rng = random.Random(42)
    for fold, role in product(range(5), "CE"):
        group = [r for r in rows if r["fold"] == fold and r["role"] == role]
        for key in ("obs", "card"):
            shuffled = group.copy()
            while True:
                rng.shuffle(shuffled)
                if all(a["id"] != b["id"] for a, b in zip(group, shuffled)):
                    break
            for r, other in zip(group, shuffled):
                r[key + "_from"] = other["id"]
                r["shuffled_" + key] = other["obs"] if key == "obs" else card(other)
    return rows


def evidence(r, arm, library):
    assert arm in ARMS
    fields = []
    if arm != "M2":
        obs = r["shuffled_obs"] if arm == "SO" else r["obs"]
        fields.append(
            "目标图自动观察：中心半宽半高区域占显著色差像素比例{center}，外围偏蓝占比{blue}，平均红绿差{red}，与外围色差标准差{spread}。".format(
                **obs
            )
        )
    if arm != "M1":
        k = r["shuffled_card"] if arm == "SK" else card(r)
        c = library[k]
        fields.append(f"知识卡{k}：{c['compare']} {c['question']}")
    if arm == "M4":
        quality = f"{r['quality']:.3f}" if r["good"] else "低，慎用参照"
        fields.append(
            f"两视觉模型分歧绝对值{r['conflict']:.3f}，参考质量（两类最近相似度较低者）{quality}。"
        )
    return "".join(fields)


def text(r, arm, library):
    return (
        evidence(r, arm, library)
        + "请直接观察目标图，与两组参照逐一比较，核对所附材料与图像是否一致。观察可能受背景干扰，知识提示不代表病例事实，不补造缺失病史，冲突时降低不可靠证据的影响。"
    )


def message(r, arm, rev, library, explain=False):
    parts = []
    for title in ["目标", "恶性参照1", "良性参照1", "恶性参照2", "良性参照2"]:
        parts.extend([dict(type="text", text=title), dict(type="image")])
    task = (
        "请简短分行写出图像依据、与参考图比较、观察与图像的冲突或无法核实项、知识卡适用局限，不输出分数。"
        if explain
        else "目标病灶在视觉上更接近哪组？"
        + ("A 恶性，B 良性。" if rev else "A 良性，B 恶性。")
        + "仅回答字母。"
    )
    parts.append(dict(type="text", text=text(r, arm, library) + task))
    return [dict(role="user", content=parts)]


def key(r, m):
    return digest([REV, "5.8.0", "bf16-pad320bicubic", r["images"], m])


def prepare():
    RUN.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    (RUN / "cache").mkdir(exist_ok=True)
    prev = json.loads(Path("reports/v6_p0_9b/manifest.json").read_text())
    for path, h in prev["hashes"].items():
        assert sha(path) == h
    rows = frozen()
    banks = json.loads((BASE / "banks.json").read_text())
    assert len({r["id"] for r in rows if r["role"] == "E"}) == 651 and len(rows) == 1051
    hashes = {r["id"]: sha(image_path(r["id"])) for r in rows if r["role"] == "E"}
    assert len(set(hashes.values())) == 651
    library = cards()
    sources = {i: optics(i) for i in hashes}
    refs = list(csv.DictReader((BASE / "frozen.csv").open()))
    labels = {int(a["id"]): int(a["y"]) for a in refs}
    seen = set()
    for r in rows:
        b = banks[r["fold"]]
        assert sum(map(len, b.values())) == len(set(sum(b.values(), []))) == 651
        assert (
            r["id"] in b[r["role"]]
            and set(r["refs"]) <= set(b["F"])
            and len(set(r["refs"])) == 4
        )
        assert [labels[i] for i in r["refs"]] == [1, 0, 1, 0]
        assert r["images"] == [hashes[i] for i in [r["id"], *r["refs"]]]
        assert r["obs"] == sources[r["id"]]
        assert all(
            r[k + "_from"] in b[r["role"]] and r[k + "_from"] != r["id"]
            for k in ["obs", "card"]
        )
        for arm, rev in product(ARMS, [0, 1]):
            m = message(r, arm, rev, library)
            seen.add(key(r, m))
    cfg = dict(
        base="84fbc35105960b5a91773689f8693d33cb335386",
        seed=42,
        arms=ARMS,
        grid=GRID,
        primary="M4 vs C at 15%",
        negatives="SO and SK vs M3; within fold and role derangements",
        q=0.05,
        bootstrap=5000,
        model=prev["model"],
        transformers="5.8.0",
        precision="bf16",
        rows=len(rows),
        directions=len(seen),
        fingerprint=digest(rows),
        code=sha(__file__),
        input_sha=prev["hashes"],
        calibration="C=1 sigmoid on each fold calibration partition",
    )
    for path, obj in [(REPORT / "manifest.json", cfg), (RUN / "inputs.json", rows)]:
        raw = json.dumps(obj, ensure_ascii=False, indent=2)
        if path.exists():
            assert path.read_text() == raw
        else:
            path.write_text(raw)
    print(len(rows), len(seen))


if __name__ == "__main__":
    prepare()
