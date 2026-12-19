"""Local Qwen, one receipt per direction. No API transport."""

import csv
import hashlib
import json
import sys
import time
import math
from pathlib import Path
import torch
import transformers as tf
from PIL import Image, ImageOps
from v6_text import MODEL, CARDS

from v6_p0_track import TRACK

RUN = Path(".runtime") / TRACK
if TRACK == "v6_p0_4b":
    MODEL = (
        MODEL.parents[2]
        / "models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    )


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def prompt(r, arm, reverse, cards):
    if arm == "V":
        parts = []
        for title in ["目标", "恶性参照1", "良性参照1", "恶性参照2", "良性参照2"]:
            parts.extend([dict(type="text", text=title), dict(type="image")])
        task = "目标病灶在视觉上更接近哪组？"
    else:
        parts = []
        obs = r["obs"]
        card = cards["G02" if obs["red"] > 40 else "G01"]
        quality = f"{r['quality']:.3f}" if r["good"] else "低，屏蔽参照描述"
        task = (
            "仅根据病例观察和知识卡，判断证据总体更支持哪一类。缺失项不补造，卡片不是已观察事实。"
            "中心半宽半高区域占显著色差像素比例{center}，外围偏蓝占比{blue}，平均红绿差{red}，与外围色差标准差{spread}。".format(
                **obs
            )
            + f"模型分歧{r['conflict']:.3f}，参考质量（两类最近相似度较低者）{quality}。病史与直径缺失。知识卡{card['id']} {card['compare']} {card['question']}"
        )
    parts.append(
        dict(
            type="text",
            text=task
            + ("A 恶性，B 良性。" if reverse else "A 良性，B 恶性。")
            + "仅回答字母。",
        )
    )
    return [dict(role="user", content=parts)]


@torch.inference_mode()
def main():
    pilot, rank, n = map(int, sys.argv[1:])
    proc = tf.AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tok = proc.tokenizer
    tok.padding_side = "left"

    def token(x):
        ids = tok.encode(x, add_special_tokens=False)
        assert len(ids) == 1 and tok.decode(ids) == x
        return ids[0]

    ab = [token(x) for x in "AB"]
    print(ab, [tok.encode(" " + x, add_special_tokens=False) for x in "AB"], flush=True)
    with CARDS.open(encoding="utf-8-sig") as f:
        cards = {r["id"]: r for r in csv.DictReader(f, delimiter="|")}
    rows = json.loads((RUN / "inputs.json").read_text())
    if pilot:
        rows = [r for r in rows if r["pilot"]]
    out = RUN / "receipts"
    out.mkdir(exist_ok=True)
    model = None

    def infer(jobs, retry=0):
        nonlocal model
        if not jobs:
            return
        if model is None:
            model = tf.Qwen3_5ForConditionalGeneration.from_pretrained(
                MODEL, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
            ).eval()
        start = time.monotonic()
        try:
            images = []
            for _, r, arm, *_ in jobs:
                if arm == "V":
                    for i in [r["id"], *r["refs"]]:
                        with Image.open(
                            f"../Data/ddi_data/Files_files/{i:06d}.png"
                        ) as im:
                            images.append(
                                ImageOps.pad(
                                    im.convert("RGB"),
                                    (320, 320),
                                    Image.Resampling.BICUBIC,
                                )
                            )
            x = proc(
                text=[j[-1] for j in jobs],
                images=images or None,
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            logits = (
                model(**x, use_cache=False, logits_to_keep=1)
                .logits[:, -1, ab]
                .float()
                .tolist()
            )
            assert len(logits) == len(jobs) and all(
                math.isfinite(v) for pair in logits for v in pair
            )
            error = None
        except Exception as exc:
            print(repr(exc), flush=True)
            if retry < 2:
                return infer(jobs, retry + 1)
            logits = [(None, None)] * len(jobs)
            error = type(exc).__name__
        seconds = (time.monotonic() - start) / len(jobs)
        for (path, r, arm, rev, key, msg), (a, b) in zip(jobs, logits):
            d = None if error else (a - b if rev else b - a)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(
                        key=key,
                        prompt=digest(msg),
                        a=a,
                        b=b,
                        d=d,
                        seconds=seconds,
                        retry=retry,
                        error=error,
                    )
                )
            )
            tmp.replace(path)
        if error and pilot:
            raise RuntimeError(error)

    hits = 0
    for arm in "LV":
        jobs = []
        for r in rows[rank::n]:
            for reverse in (0, 1):
                msg = proc.apply_chat_template(
                    prompt(r, arm, reverse, cards),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                assert all(
                    tok.encode(msg + x, add_special_tokens=False)
                    == tok.encode(msg, add_special_tokens=False) + [t]
                    for x, t in zip("AB", ab)
                )
                k = digest(
                    [
                        MODEL.name,
                        tf.__version__,
                        "pad320bicubic",
                        r["fold"],
                        r["id"],
                        r["refs"],
                        r["images"],
                        arm,
                        reverse,
                        msg,
                    ]
                )
                path = out / f"{r['fold']}_{r['id']}_{arm}{reverse}.json"
                if path.exists():
                    assert json.loads(path.read_text())["key"] == k
                    hits += 1
                else:
                    jobs.append((path, r, arm, reverse, k, msg))
            if len(jobs) >= 8:
                infer(jobs)
                jobs = []
        infer(jobs)
        print(arm, "done, cumulative hits", hits, flush=True)


if __name__ == "__main__":
    main()
