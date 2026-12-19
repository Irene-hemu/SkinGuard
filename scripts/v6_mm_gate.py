"""Engineering gate only: no labels or performance-based decisions."""

from v6_mm_input import RUN, ARMS, message, cards, key
import json
import numpy as np


def main():
    library = cards()
    rows = [r for r in json.loads((RUN / "inputs.json").read_text()) if r["pilot"]]
    assert len(rows) == 20
    for arm in ARMS:
        scores = []
        letters = 0
        for r in rows:
            pair = []
            for rev in (0, 1):
                m = message(r, arm, rev, library)
                k = key(r, m)
                a = json.loads((RUN / "cache" / (k + ".json")).read_text())
                assert a["key"] == k and a["rev"] == rev
                assert a["d"] == (a["a"] - a["b"]) * (1 if rev else -1)
                pair.append(a["d"])
                letters += int(a["top"] in [32, 33])
            scores.append(np.mean(pair))
        print(arm, letters, np.std(scores), flush=True)
        assert letters >= 36 and np.isfinite(scores).all() and np.std(scores) > 0


if __name__ == "__main__":
    main()
