"""Denominated costs for the same cohort; no new inference or gateway calls."""

import csv
import json
from collections import defaultdict
import transformers as tf
from v6_mm_input import BASE, REPORT, RUN, MODEL, ARMS, cards, key, message
from v6_p0_qwen import prompt, digest


def main():
    proc = tf.AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    library = cards()
    totals = defaultdict(lambda: dict(directions=0, seconds=0, tokens=0))
    for r in json.loads((RUN / "inputs.json").read_text()):
        for arm in ["V", "L", *ARMS]:
            for rev in (0, 1):
                if arm in ["V", "L"]:
                    msg = prompt(r, arm, rev, library)
                    body = proc.apply_chat_template(
                        msg,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    data = json.loads(
                        (
                            BASE / "receipts" / f"{r['fold']}_{r['id']}_{arm}{rev}.json"
                        ).read_text()
                    )
                    assert data["prompt"] == digest(body)
                    assert data["key"] == digest(
                        [
                            MODEL.name,
                            tf.__version__,
                            "pad320bicubic",
                            r["fold"],
                            r["id"],
                            r["refs"],
                            r["images"],
                            arm,
                            rev,
                            body,
                        ]
                    )
                    n = (
                        len(proc.tokenizer.encode(body, add_special_tokens=False))
                        + body.count("<|image_pad|>") * 99
                    )
                else:
                    msg = message(r, arm, rev, library)
                    data = json.loads(
                        (RUN / "cache" / (key(r, msg) + ".json")).read_text()
                    )
                    n = data["tokens"]
                for variant in {"V": ["C", "F"], "L": ["F"]}.get(arm, [arm]):
                    u = totals[variant, r["role"]]
                    u["directions"] += 1
                    u["tokens"] += n
                    u["seconds"] += data["seconds"]
    with (REPORT / "resources.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "arm",
                "role",
                "directions",
                "tokens",
                "allocated_seconds",
                "tokens_vs_C",
                "directions_vs_F",
            ]
        )
        for (arm, role), u in totals.items():
            out.writerow(
                [
                    arm,
                    role,
                    u["directions"],
                    u["tokens"],
                    round(u["seconds"], 4),
                    u["tokens"] - totals["C", role]["tokens"],
                    u["directions"] - totals["F", role]["directions"],
                ]
            )


if __name__ == "__main__":
    main()
