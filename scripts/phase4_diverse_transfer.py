"""Check if the prespecified shortlist change transfers to existing PAD development folds."""
from collections import Counter
from pathlib import Path
from time import perf_counter

from phase4_diverse import shortlist
from phase4_value import profiles, interval
from skinguard.data import digest, load_json, write_json
from skinguard.evaluation import metrics
from skinguard.phase3_monet import MONET
from skinguard.phase4_development import DEV_ROLES, Acquisition, main_budget, evaluate, verify_roles
from skinguard.phase4_value import order
from skinguard.runtime import SECOND
from skinguard.store import encode


def replay_window(held, monet, profile, lock):
    cases = {c: {field:r[field] for field in ("p","id","base","logit")}
             for c,r in held.items() if r["base"] == 0}
    k,b = main_budget(len(cases))
    scores = {c: profile.predict(r, [{}])[0] for c,r in cases.items()}

    def acquire(c, tool):
        if tool == SECOND:
            return tuple(held[c]["second"])
        if tool == MONET:
            return monet[c]
        raise ValueError("Invalid tool")

    session = Acquisition({c:r["p"] for c,r in cases.items()}, {SECOND:1, MONET:1}, b, acquire)
    trace, tied, slots = [], 0, 0
    while session.spent < b:
        view, actions = shortlist(cases, session, scores, lock | {"k": k, "b": b})
        counts = Counter(encode({key:v for key,v in r.items() if key != "slot"}) for r in view["slots"])
        tied += sum(n for n in counts.values() if n > 1)
        slots += len(view["slots"])
        chosen = [actions[str(r["slot"])+r["tools"][0]] for r in view["slots"][:view["count"]]]
        if not chosen:
            raise ValueError("Empty eligible set")
        for case, tool in chosen:
            value = session.acquire(case, tool)
            trace.append((case, tool, value is not None))
            scores[case] = profile.predict(cases[case], [session.visible(case)[1]])[0]
    return {"trace": trace, "queue": order(scores)[:k], "spent": session.spent,
            "tied_slots": tied, "slots": slots}


def main():
    start = perf_counter()
    root, out = Path(".runtime"), Path("phase4")
    private = root / "phase4"
    spec = out / "policies/diverse_transfer.json"
    registration = load_json(spec)
    parent = out / "policies/diverse_window.json"
    proof = load_json(out / "dev_splits/nested_manifest.json")
    previous = load_json(out / "results/nested_evidence.json")
    if (registration["candidate_lock"] != digest(parent.read_bytes())
            or proof["lock_sha256"] != registration["nested_lock"]
            or previous["lock_sha256"] != registration["nested_lock"]):
        raise ValueError("Wrong parent lock")
    inputs = {}
    for name, expected in (("predictions",proof["predictions_sha256"]), ("monet",previous["bank"]["bank_sha256"]),
                           ("trajectories",previous["trace_sha256"])):
        path = private / f"nested_{name}.json"
        if digest(path.read_bytes()) != expected:
            raise ValueError("Nested bank mismatch")
        inputs[name] = load_json(path)
    folds, monet = inputs["predictions"]["folds"], inputs["monet"]
    cohort = {r["id"]:r for role in DEV_ROLES for r in load_json(root / f"data/truth/{role}.json")}
    verify_roles({f:[cohort[c] for c in data["outer_hold"]] for f,data in folds.items()})
    runs, all_held = {}, {}
    for fold, data in folds.items():
        train, held = data["risk_oof"], data["outer_hold"]
        verify_roles({"train":[cohort[c] for c in train], "held":[cohort[c] for c in held]})
        if all_held.keys() & held.keys():
            raise ValueError("Reused outer case")
        all_held.update(held)
        fit = {c:r for c,r in train.items() if r["base"] == 0}
        bank = {c:{SECOND:tuple(r["second"]), MONET:monet[c]} for c,r in fit.items()}
        model = profiles()["R3"].fit(fit, bank, {c:cohort[c]["y"] for c in fit})
        runs[fold] = {f"pool{size}":replay_window(held, monet, model, load_json(parent) | {"pool":size})
                      for size in (6,12)}
    if all_held.keys() != cohort.keys():
        raise ValueError("Incomplete development coverage")
    trace = private / "diverse_transfer.json"
    write_json(trace, runs)
    trace.chmod(0o600)
    runs = load_json(trace)
    negatives = [cohort[c] for c,r in all_held.items() if r["base"] == 0]
    truth = {r["id"]:r["y"] for r in negatives}
    report = {"scope": registration["scope"], "lock": digest(spec.read_bytes()), "trace": digest(trace.read_bytes()),
              "physical_forwards": 0, "api_requests": 0, "arms": {}, "pairs": {}}
    queues = {}
    for name in ["pool6","pool12",*registration["controls"]]:
        records = runs if name.startswith("pool") else inputs["trajectories"]
        queue, fold_counts, costs = [], [], Counter()
        for f, data in folds.items():
            local = {c:truth[c] for c in data["outer_hold"] if c in truth}
            k,b = main_budget(len(local))
            run = records[f][name]
            if len(run["trace"]) != b or run["spent"] != b:
                raise ValueError("Unequal costs")
            queue.extend(run["queue"])
            fold_counts.append(evaluate(local, run["queue"], k=k)["captured_fn"])
            costs.update(t for _,t,_ in run["trace"])
            costs["failures"] += sum(not ok for _,_,ok in run["trace"])
            if name.startswith("pool"):
                costs.update({key:run[key] for key in ("tied_slots","slots")})
        groups = {}
        for group in ("I–II", "III–IV", "V–VI", "unknown"):
            rows = [r for c,r in all_held.items() if cohort[c]["group"] == group]
            labels = {r["id"]:cohort[r["id"]]["y"] for r in rows}
            groups[group] = metrics(rows, set(queue) & labels.keys(), labels)
        queues[name] = set(queue)
        report["arms"][name] = evaluate(truth,queue,k=117) | {"fold_captured":fold_counts,
                                                               "costs":dict(costs),"groups":groups}
    fn = {c for c in truth if truth[c]}
    for ref in ("pool6",*registration["controls"]):
        a, b = queues["pool12"], queues[ref]
        report["pairs"][ref] = interval(a,b,negatives) | {
            "new_fn":len((a-b)&fn), "lost_fn":len((b-a)&fn), "delta":(len(a&fn)-len(b&fn))/len(fn)}
    report["elapsed_seconds"] = perf_counter()-start
    write_json(out / "results/diverse_transfer.json", report)
    for name,row in report["arms"].items():
        print(name,row["captured_fn"],row["fold_captured"],row["costs"])
    print(report["pairs"])


if __name__ == "__main__":
    main()
