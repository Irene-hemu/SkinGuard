"""Evaluate preselected heads against the original comparator after sealing."""
from phase6_history import REPORT, ROOT, PRIVATE, LOCK_NAME
from phase6_prepare import inputs
from phase6_select import metric
from phase6_traces import sealed
from skinguard.data import load_json, write_json


def main():
    groups = {}
    for rec, result, _, _, choice in sealed():
        if rec["track"] not in ("A","B") or rec["policy"] not in (0, 6, 19):
            continue
        for name, head in (("old","old"), ("selected",choice)):
            if head == rec["name"]:
                key = rec["track"] + str(rec["policy"]).zfill(2)
                groups.setdefault(key, {}).setdefault(name, []).append(result)
    cohort = inputs(ROOT, load_json(PRIVATE / "protocol" / LOCK_NAME))
    out = {}
    for key, pair in groups.items():
        assert all(len(r) == 4 for r in pair.values())
        out[key] = {n:metric(r, cohort) for n,r in pair.items()}
        for name, row in out[key].items():
            print(key, name, row["hits"], row["brier"], row["ap"], row["alarms"])
            for state in row["alarms"]:
                print(state, row["calibration"][state])
    write_json(REPORT / "primary_run1.json", out)


if __name__ == "__main__":
    main()
