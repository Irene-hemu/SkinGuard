"""Audit the independent 9B pass against the frozen 9B reference."""

import json
from pathlib import Path
import pandas as pd
from scripts.v6_p0_prepare import sha


def main():
    reference = Path(".runtime/v6_p0")
    new = Path(".runtime/v6_p0_9b")
    small = Path(".runtime/v6_p0_4b")
    for name in ["inputs.json", "banks.json", "frozen.csv"]:
        assert sha(reference / name) == sha(new / name) == sha(small / name)
    rows = []
    for path in sorted((reference / "receipts").glob("*.json")):
        a, b, c = [
            json.loads((root / "receipts" / path.name).read_text())
            for root in (reference, new, small)
        ]
        assert a["key"] == b["key"] != c["key"]
        assert a["prompt"] == b["prompt"] == c["prompt"]
        assert not any(r["error"] for r in [a, b, c])
        rows.append(
            dict(
                module=path.stem[-2],
                directions=1,
                same_score=int(a["d"] == b["d"]),
                same_pair=int(a["a"] == b["a"] and a["b"] == b["b"]),
                abs_delta=abs(a["d"] - b["d"]),
            )
        )
    assert len(rows) == 4204
    report = Path("reports/v6_p0_9b")
    pd.DataFrame(rows).groupby("module").sum().to_csv(report / "repeat.csv")
    for file in ["predictions.csv", "trace.csv", "examples.csv"]:
        print(file, "identical", sha(reference / file) == sha(new / file))
    for file in sorted(Path("reports/v6_p0").glob("*.csv")):
        if file.name != "cost.csv":
            print(file.name, "identical", sha(file) == sha(report / file.name))
    print(
        "zero L identical",
        sha(report / "reference_zero_llm.csv") == sha(report / "zero_llm.csv"),
    )


if __name__ == "__main__":
    main()
