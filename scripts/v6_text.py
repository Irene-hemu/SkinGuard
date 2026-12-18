"""Blind optical review and tool selection using local Qwen, with and without a card."""

import csv
import hashlib
import json
from pathlib import Path

from v6_optics import optics
import torch
import transformers as tf

MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
CARDS = Path("../期末项目/project/src/knowledge_lab_20261217/contrasts.psv")


def prompts(row, values, cards):
    card = cards["G02" if values["red"] > 40 else "G01"]
    observation = (
        "中心半宽半高区域占显著色差像素比例{center}，外围偏蓝占比{blue}，"
        "平均红绿差{red}，与外围色差标准差{spread}。"
    ).format(**values)
    note = f"备查 {card['id']} {card['compare']} {card['question']}。勿假定卡片描述已发生。"
    state = f"视觉模型分歧{float(row['conflict']):.2f}，两类各自最近参照中较低的相似度{float(row['quality']):.2f}。"
    task = "选择一种补查。分歧大优先独立五图评阅，参照弱优先全图新检索，色差集中且背景可靠可选局部复核。只答字母。"
    options = ["全图新检索", "局部复核", "独立五图评阅"]
    for with_card in (False, True):
        for reverse in (False, True):
            order = options[::-1] if reverse else options
            yield (
                observation
                + state
                + (note if with_card else "")
                + task
                + " ".join(k + v for k, v in zip("ABC", order))
            )
    yield (
        observation
        + note
        + "仅按已有光学观察评阅恶性倾向。无明确证据选中性。仅答字母 A很低 B低 C中性 D高 E很高。"
    )


@torch.inference_mode()
def main():
    with CARDS.open(encoding="utf-8-sig") as f:
        cards = {r["id"]: r for r in csv.DictReader(f, delimiter="|")}
    with open(".runtime/v6_increment.csv") as f:
        rows = list(csv.DictReader(f))
    tok = tf.AutoProcessor.from_pretrained(MODEL, local_files_only=True).tokenizer
    tok.padding_side = "left"
    model = tf.Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    ).eval()
    tokens = [tok.encode(k, add_special_tokens=False)[0] for k in "ABCDE"]
    path = Path(".runtime/v6_text.jsonl")
    previous = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )
    with path.open("a") as out:
        for start in range(0, len(rows), 4):
            batch = rows[start : start + 4]
            optical = [optics(int(row["id"])) for row in batch]
            messages = [
                tok.apply_chat_template(
                    [dict(role="user", content=p)],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for row, v in zip(batch, optical)
                for p in prompts(row, v, cards)
            ]
            digest = hashlib.sha256(json.dumps(messages).encode()).hexdigest()
            if start // 4 < len(previous):
                assert previous[start // 4]["digest"] == digest
                continue
            inputs = tok(messages, padding=True, return_tensors="pt").to("cuda")
            scores = (
                model(**inputs, use_cache=False, logits_to_keep=1)
                .logits[:, -1, tokens]
                .float()
            )
            print(
                json.dumps(
                    dict(
                        digest=digest,
                        optical=optical,
                        ids=[r["id"] for r in batch],
                        logits=scores.reshape(len(batch), 5, 5).tolist(),
                    )
                ),
                file=out,
                flush=True,
            )


if __name__ == "__main__":
    main()
