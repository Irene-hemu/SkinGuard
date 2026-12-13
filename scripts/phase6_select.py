"""Fit on allowed upstream OOF rows, seal validation trajectories, then select."""
import numpy as np
from sklearn.metrics import average_precision_score

from phase6_history import REPORT, PRIVATE, ROOT, LOCK_NAME
from phase6_prepare import fingerprint, inputs
from phase6_register import main as verify
from skinguard.data import load_json, write_json
from skinguard.phase4_development import main_budget
from skinguard.phase6_heads import fit_heads, Head, D, M, MASKS
from skinguard.phase6_policy import run

TRACKS = ("A06", "A19", "B06", "B19")


def prepare(data, bank, labels):
    train = {c: r for c, r in data["risk_oof"].items() if not r["base"]}
    if labels.keys() != train.keys():
        raise ValueError("Only training negatives permitted")
    obs = {c: {D: r["second"], M: bank[c]} for c, r in train.items()}
    params = fit_heads(train, obs, labels)
    cases = {c: {field: r[field] for field in ("id", "p", "logit")}
             for c, r in data["outer_hold"].items() if not r["base"]}
    if data["risk_oof"].keys() & data["outer_hold"].keys():
        raise ValueError("Overlapping upstream roles")
    return cases, (train, obs), params


def check_states(head, cases, fetch):
    for c, row in cases.items():
        if head.name != "old" and head.score(row, {}) != row["p"]:
            raise ValueError("Empty state drift")
        for mask in MASKS.values():
            state = {t: fetch(c, t) for t in mask}
            a = head.score(row, state)
            b = head.score(row, dict(reversed(list(state.items()))))
            assert 0 <= a <= 1 and abs(a-b) <= 1e-8
            assert head.score(row, {t: state.get(t) for t in (D, M)}) == a


def simulate(key, data, bank, eligible, labels):
    cases, training, params = prepare(data, bank, labels)
    k, b = main_budget(len(cases))
    models = {name: Head(name, model) for name, model in params.items()}

    def fetch(c, t):
        return data["outer_hold"][c]["second"] if t == D else bank[c]

    results = {name: {} for name in models}
    for policy in (6, 19):
        old = run(policy, models["old"], cases, eligible, fetch, k, b)
        for name, head in models.items():
            fixed = run(policy, head, cases, eligible, fetch, k, b, fixed=old["rounds"])
            dynamic = old if name == "old" else run(policy, head, cases, eligible, fetch, k, b)
            results[name][f"A{policy:02}"] = fixed
            results[name][f"B{policy:02}"] = dynamic
    for head in models.values():
        check_states(head, cases, fetch)
    path = PRIVATE / "selection" / (key + ".json")
    write_json(path, dict(params=params, results=results, training=fingerprint([*training, labels]),
                          source=fingerprint(data["risk_oof"]), size={n:h.size for n,h in models.items()}))
    return path


def states(result):
    seen = {c: set() for c in result["scores"]}
    for step in result["rounds"]:
        for c, t, value in step["actions"]:
            if value is not None:
                seen[c].add(t)
    return {c: "F"+("D" if D in s else "")+("M" if M in s else "") for c, s in seen.items()}


def gap_ci(samples):
    """Fold-stratified component resampling of state-specific residual sums."""
    rng = np.random.default_rng(20261213)
    total = np.zeros((2200, 2))
    for fold in sorted({r[0] for r in samples}):
        groups = {}
        for i, g, p, y in samples:
            if i == fold:
                acc = groups.setdefault(g, [0., 0])
                acc[0] += p-y
                acc[1] += 1
        x = np.array(list(groups.values()))
        total += x[rng.integers(len(x), size=(2200, len(x)))].sum(axis=1)
    return np.quantile(total[:, 0]/total[:, 1], [.025, .975]).tolist()


def metric(runs, cohort):
    total, hits, fn, squared, ap, ap_n = 0, 0, 0, 0., 0., 0
    by_state, folds = {}, []
    for i, result in enumerate(runs):
        scores = result["scores"]
        y = np.array([cohort[c]["y"] for c in scores])
        pred = np.array(list(scores.values()))
        found = sum(cohort[c]["y"] for c in result["queue"])
        folds.append(dict(n=len(y), fn=int(y.sum()), hits=found))
        total += len(y)
        hits += found
        fn += int(y.sum())
        squared += float(np.sum((pred-y)**2))
        if y.sum():
            ap += float(average_precision_score(y, pred))*len(y)
            ap_n += len(y)
        for c, state in states(result).items():
            by_state.setdefault(state, []).append((i, cohort[c]["cluster"], scores[c], cohort[c]["y"]))
    alarms, calibration = [], {}
    for state, samples in by_state.items():
        n = len(samples)
        events = sum(y for _, _, _, y in samples)
        gap = sum(p-y for _, _, p, y in samples)/n
        ci = gap_ci(samples) if n >= 30 and min(events, n-events) >= 5 else None
        if ci and abs(gap) > .05 and ci[0]*ci[1] > 0:
            alarms.append(state)
        calibration[state] = dict(n=n, events=events, gap=gap, ci=ci)
    return dict(folds=folds, hits=hits, fn=fn, capture=hits/fn, brier=squared/total, ap=ap/ap_n,
                calibration=calibration, alarms=alarms)


def select(paths, cohort):
    sealed = [load_json(p) for p in paths]
    summary = {}
    for name, size in sealed[0]["size"].items():
        tracks = {t: metric([s["results"][name][t] for s in sealed], cohort) for t in TRACKS}
        def mean(field, keys):
            return sum(tracks[t][field] for t in keys)/len(keys)
        summary[name] = dict(tracks=tracks, fixed=mean("capture", TRACKS[:2]),
                             dynamic=mean("capture", TRACKS[2:]), brier=mean("brier", TRACKS[:2]),
                             ap=mean("ap", TRACKS[:2]), size=size)
    old = summary["old"]["tracks"]
    eligible = []
    for name, row in summary.items():
        reasons = []
        if name in ("old", "base"):
            reasons.append("diagnostic")
        for t, m in row["tracks"].items():
            if m["capture"] < old[t]["capture"]-.025:
                reasons.append(t+" capture")
            if t.startswith("A"):
                if m["brier"] > old[t]["brier"]+.005:
                    reasons.append(t+" Brier")
                if m["ap"] < old[t]["ap"]-.02:
                    reasons.append(t+" AP")
                if m["alarms"]:
                    reasons.append(t+" calibration "+",".join(m["alarms"]))
        row["excluded"] = reasons
        if not reasons:
            eligible.append(name)
    def rank(name):
        r = summary[name]
        return (-r["fixed"], -r["dynamic"], r["brier"], -r["ap"], r["size"], name)
    best = min(eligible, key=rank, default=None)
    if "ref" in eligible:
        r, v = summary["ref"], summary[best]
        better = all(v["tracks"][t]["brier"] <= r["tracks"][t]["brier"]-.002 and
                     v["tracks"][t]["hits"] >= r["tracks"][t]["hits"] for t in TRACKS[:2])
        if v["fixed"] < r["fixed"]+.025 and not (better and v["size"] < r["size"]):
            best = "ref"
    return dict(selected=best, summary=summary)


def main():
    verify()
    cohort = inputs(ROOT, load_json(PRIVATE / "protocol" / LOCK_NAME))
    plans = load_json(PRIVATE / "inner.json")
    bank = load_json(PRIVATE / "bank.json")
    eligible = load_json(PRIVATE / "eligible.json")
    choices = {}
    for f in range(4):
        paths, valid = [], {}
        for i in range(4):
            key = f"{f}-{i}"
            data = plans[key]
            labels = {c: cohort[c]["y"] for c,r in data["risk_oof"].items() if not r["base"]}
            paths.append(simulate(key, data, bank, eligible, labels))
            valid.update({c: cohort[c] for c in data["outer_hold"]})
        choices[str(f)] = res = select(paths, valid)
        print(f, res["selected"], {n:m["excluded"] for n,m in res["summary"].items()}, flush=True)
    write_json(REPORT / "selection.json", choices)


if __name__ == "__main__":
    main()
