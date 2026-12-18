"""Replay the public V6 first decision using stored head outputs; no image export."""

import json
from math import isclose
from pathlib import Path
import sys

sys.path.insert(0, str(Path("../期末项目/project/src/film6").resolve()))
from fusion import gray, log_odds, sigmoid  # noqa: E402


def rescore(row, trusted, text):
    b = row["B"]

    def calibrated(value):
        return sigmoid(log_odds(value) - row["offset"])

    if not trusted:
        return calibrated(b)
    visual = calibrated(0.95 * b + 0.05 * row["Q"])
    if text is None or text == 50:
        return visual
    candidate = calibrated(0.93 * b + 0.05 * row["Q"] + 0.02 * text / 100)
    if (candidate >= row["cut"]) != (visual >= row["cut"]) or gray(candidate) != gray(
        visual
    ):
        return visual
    return candidate


def main():
    html = Path("../期末项目/录屏与演示素材/SkinGuard_V6_演示工作台.html").read_text()
    bundle, _ = json.JSONDecoder().raw_decode(
        html.split("window.__SG_STANDALONE__=")[1]
    )
    for case in bundle["cases"].values():
        flow = {r["action"]: r["response"]["data"] for r in case["flow"]}
        r = flow["combine"]
        assert isclose(rescore(r, True, r["T"]), r["p"], abs_tol=1e-12)
        assert isclose(rescore(r, True, None), r["visual"], abs_tol=1e-12)
        for score in [10, 25, 50, 75, 90]:
            p = rescore(r, True, score)
            assert gray(p) == r["gray"] and (p >= r["cut"]) == r["positive"]
        print(
            flow["report"]["case_id"],
            flow["knowledge"]["review"]["reason"],
            r["p"],
            r["visual"],
            rescore(r, False, None),
        )


if __name__ == "__main__":
    main()
