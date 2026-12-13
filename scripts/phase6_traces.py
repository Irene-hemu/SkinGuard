"""Read-only, label-free verification and iteration over sealed trajectories."""


from phase6_history import PRIVATE, REPORT, ROOT
from phase6_prepare import fingerprint
from skinguard.data import digest, load_json
from skinguard.phase4_value import order
from skinguard.phase6_heads import D, M, Head


def checked(path, expected):
    if digest(path.read_bytes()) != expected:
        raise ValueError(f"Invalid receipt: {path.name}")
    return load_json(path)


def sealed(folder=PRIVATE / "run1"):
    seal = load_json(REPORT / (folder.name + "_seal.json"))
    assert seal == load_json(folder / "seal.json")
    selection = load_json(REPORT / "selection_lock.json")
    assert fingerprint(selection) == seal["selection"]
    for f, meta in seal["folds"].items():
        root = folder / f
        records = {p:checked(root / p, sha) for p,sha in meta["hashes"].items()}
        assert meta["choice"] == selection["folds"][f]["choice"]
        assert len(records["index.json"]) == meta["n"]
        for entry in records["index.json"]:
            assert f == entry["fold"]
            item = checked(root / entry["file"], entry["sha"])
            yield entry, item, records["public.json"], records["heads.json"], meta["choice"]


def verify():
    hashes = load_json(REPORT / "inner_receipt.json")["hashes"]
    bank = checked(PRIVATE / "bank.json", hashes["bank.json"])
    eligible = checked(PRIVATE / "eligible.json", hashes["eligible.json"])
    frozen = load_json(REPORT / "history_lock.json")["inputs"]["phase4/nested_predictions.json"]
    folds = checked(ROOT / "phase4/nested_predictions.json", frozen)["folds"]
    covered, baseline, n, spent = set(), {}, 0, 0
    for entry, result, cases, models, choice in sealed():
        f, name, p, seed, track = (entry[k] for k in ("fold","name","policy","seed","track"))
        held = folds[f]["outer_hold"]
        assert cases.keys() == {c for c,r in held.items() if not r["base"]}
        assert all(r == {k:held[c][k] for k in ("id","p","logit")} for c,r in cases.items())
        n += 1
        k = len(cases)//5
        cap = len(cases)*entry["percent"]//100
        if p == 0:
            cap = 0
        if p == 26:
            cap *= 2
        assert cap == result["budget"]
        tools = (D,) if p <= 7 or p in (18,24) else (M,) if p <= 12 or p == 25 else (D,M)
        allowed = {(c,t) for c in cases for t in tools if t == D or eligible[c]}
        head = Head(("base","direct","mean")[p], {}) if p < 3 else Head(name, models[name])
        scores = {c:head.score(row, {}) for c,row in cases.items()}
        state = {c:{} for c in cases}
        trace = []
        for step in result["rounds"]:
            actions = step["actions"]
            assert 1 <= len(actions) <= (5 if 18 <= p <= 23 else 1)
            assert len({c for c,_,_ in actions}) == len(actions)
            if 18 <= p <= 23 and track != "A":
                ranked = order(scores)
                priority = sorted(ranked, key=lambda c: abs(scores[c]-scores[ranked[k-1]]))
                available = [c for c in priority if any((c,t) in allowed for t in tools)]
                first = [c for c in available if state[c]][:2]
                slots = sorted((first+[c for c in available if c not in first])[:6], key=priority.index)
                assert step["slots"] == [[c,[t for t in tools if (c,t) in allowed]] for c in slots]
                assert all(c in slots for c,_,_ in actions)
            for c,t,value in actions:
                allowed.remove((c,t))
                assert value == (held[c]["second"] if t == D else bank[c])
                state[c][t] = value
                scores[c] = head.score(cases[c], state[c])
                assert 0 <= scores[c] <= 1 and step["updates"][c] == scores[c]
            trace.append(actions)
        key = (f, p, seed)
        if track == "B":
            if name == "old":
                baseline[key] = trace
            if name == choice:
                assert key not in covered
                covered.add(key)
        if track == "A":
            assert trace == baseline[key]
        count = sum(map(len, trace))
        assert count == result["spent"] <= cap
        assert not allowed or count == cap
        assert scores == result["scores"] and order(scores)[:k] == result["queue"]
        spent += count
    expected = {(str(f),p,s) for f in range(4) for p in range(24)
                for s in (range(20) if p in (4,9,14,22) else [None])}
    assert covered == expected and set(baseline) == expected
    print(dict(traces=n, actions=spent, primary=len(covered)))


if __name__ == "__main__":
    verify()
