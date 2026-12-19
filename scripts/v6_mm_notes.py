"""Short, local-only explanations. Never used for scoring or selecting weights."""

import json

from v6_mm_input import BASE, RUN, cards, key, message


def short_message(r, library):
    m = message(r, "M4", 0, library, True)
    m[0]["content"][-1]["text"] += (
        "只写四行，每行不超过30字，依次用图像、比较、冲突、局限开头。禁止猜测疾病名、尺寸、部位或病史。"
    )
    return m


def selection():
    import pandas as pd

    p = pd.read_csv(RUN / "predictions.csv").set_index(["arm", "id"])
    t = pd.read_csv(RUN / "trace.csv")
    m = t[(t.arm == "M4") & t.extra].set_index("id")
    y = pd.read_csv(BASE / "frozen.csv").set_index("id").y
    a = p.loc["M4"]
    c = p.loc["C"]
    fixed = (c.pred != y) & (a.pred == y) & ~m.handoff & (m.positive == y)
    candidates = abs(c.p - a.p)[fixed].sort_values(kind="stable")
    chosen = json.loads((RUN / "examples.json").read_text())
    if len(candidates):
        i = int(candidates.index[(len(candidates) - 1) // 2])
        if i not in chosen:
            chosen.append(i)
    (RUN / "explain_ids.json").write_text(json.dumps(chosen))


def audit():
    result = []
    selected = json.loads((RUN / "explain_ids.json").read_text())
    for r in json.loads((RUN / "inputs.json").read_text()):
        if r["role"] != "E" or r["id"] not in selected:
            continue
        m = short_message(r, cards())
        k = key(r, m)
        d = json.loads((RUN / "cache" / (k + ".json")).read_text())
        lines = d["note"].strip().splitlines()
        covered = len(lines) == 4 and all(
            line.startswith(tag)
            for line, tag in zip(lines, ["图像", "比较", "冲突", "局限"])
        )
        result.append(
            dict(
                id=r["id"],
                card=d["card"],
                text=d["note"],
                four_sections=covered,
                tokenizer_eos=d["finished"],
                seconds=d["seconds"],
            )
        )
    assert len(result) == len(selected)
    (RUN / "notes.json").write_text(json.dumps(result, ensure_ascii=False))
    print(
        "explanations",
        len(result),
        "four sections",
        sum(r["four_sections"] for r in result),
    )


if __name__ == "__main__":
    import sys

    if "--audit" in sys.argv:
        audit()
    else:
        selection()
