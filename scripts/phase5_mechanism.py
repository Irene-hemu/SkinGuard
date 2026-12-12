"""Local check utility, learned only from development-training fold residuals."""
from collections import Counter
from time import perf_counter

import numpy as np

from phase5_probe import ROOT, OUT, PRIVATE, pool
from phase4_value import profiles, interval
from skinguard.data import digest, load_json, write_json
from skinguard.phase3_monet import MONET
from skinguard.phase4_development import Acquisition, DEV_ROLES, evaluate, main_budget, verify_roles
from skinguard.phase4_value import order, numeric_observation
from skinguard.phase4_window import TOOLS
from skinguard.phase5_feedback import retrieve, PANELS, window, rule
from skinguard.risk import head
from skinguard.runtime import SECOND


def utility(train, bank, labels, folds, columns):
    ids = sorted(c for c in train if bank[c][MONET] is not None)
    x = np.array([[train[c]["logit"], *bank[c][SECOND], *bank[c][MONET]] for c in ids])
    y = np.array([labels[c] for c in ids])
    groups = np.array([folds[c] for c in ids])
    baseline, extended = np.zeros(len(ids)), np.zeros(len(ids))
    features = [0,1,2]+[3+i for i in columns]
    for fold in np.unique(groups):
        test = groups == fold
        for dest, cols in ((baseline,[0,1,2]),(extended,features)):
            model = head().fit(x[~test][:,cols],y[~test])
            dest[test] = model.predict_proba(x[test][:,cols])[:,1]
    gain = (y-baseline)**2 - (y-extended)**2
    space = x[:,:2]
    scale = np.maximum(space.std(axis=0),.01)

    def benefit(logit, dino):
        distance = np.square((space-[logit,dino])/scale).sum(axis=1)
        return float(gain[np.argsort(distance,kind="stable")[:24]].mean())

    return benefit,float(gain.mean())


def simulate(data, acquire, profile, benefit, strategy):
    k,b = main_budget(len(data))
    scores = {c:profile.predict(r,[{}])[0] for c,r in data.items()}
    session = Acquisition({c:r["p"] for c,r in data.items()},dict.fromkeys(TOOLS,1),b,acquire)
    trace,cache = [],{}
    proposed = 0
    while session.spent < b:
        view,options,refs = window(data,scores,session,k,b-session.spent,strategy=="matched",cache)
        for row in view["slots"]:
            code = str(row["slot"])+"M"
            if code not in options or strategy == "empty":
                continue
            c,_ = options[code]
            dino = session.visible(c)[1].get(SECOND)
            if dino is None or abs(dino[0]-data[c]["p"]) < .10:
                continue
            if strategy == "matched" and code not in refs:
                continue
            if benefit is not None and benefit(data[c]["logit"],dino[0]) <= 0:
                row.pop("match",None)
                continue
            proposed += 1
            row["match"] = ["M"]
        plan = rule(view)
        for code in plan["actions"]:
            c,t = options[code]
            value = session.acquire(c,t)
            trace.append([c,t,value is not None])
            scores[c] = profile.predict(data[c],[session.visible(c)[1]])[0]
    return {"queue":order(scores)[:k],"trace":trace,"proposed":proposed}


def run_fold(train,bank,labels,folds,dev,acquire,sets):
    model = profiles()["R3"].fit(train,bank,labels)
    runs = {}
    for strategy,columns in sets.items():
        benefit,gain = utility(train,bank,labels,folds,columns) if columns else (None,None)
        runs[strategy] = simulate(dev,acquire,model,benefit,strategy) | {"oof_gain":gain}
    return runs


def summarize(traces,rows):
    truth = {r["id"]:r["y"] for r in rows}
    queues = {}
    summary = {}
    for name in next(iter(traces.values())):
        runs = [fold[name] for fold in traces.values()]
        queue = [c for run in runs for c in run["queue"]]
        queues[name] = queue
        calls = [a for run in runs for a in run["trace"]]
        summary[name] = evaluate(truth,queue,k=len(queue)) | {
            "tools":dict(Counter(t for _,t,_ in calls)), "failures":sum(not ok for _,_,ok in calls),
            "prioritized":sum(r["proposed"] for r in runs), "oof_brier_gain":[r["oof_gain"] for r in runs],
            "fold_hits":[sum(truth[c] for c in r["queue"]) for r in runs]}
    for name,queue in queues.items():
        if name != "matched":
            summary[name]["matched_minus_arm"] = interval(queues["matched"],queue,rows) | {
                "delta":summary["matched"]["capture"]-summary[name]["capture"],
                "queue_changes":len(set(queues["matched"])-set(queue))}
    return summary


def main():
    started = perf_counter()
    path = ROOT/"phase4"
    bank_path = path/"bank_full.json"
    if digest(bank_path.read_bytes()) != load_json(OUT/"lock.json")["bank"]:
        raise ValueError("Bank mismatch")
    raw = load_json(bank_path)
    columns = [r["concept_id"] for r in next(iter(raw.values()))[MONET]["concepts"]]
    if any([r["concept_id"] for r in obs[MONET]["concepts"]] != columns for obs in raw.values()):
        raise ValueError("Inconsistent feature order")
    features = {e["feature"] for panel in PANELS for e in retrieve(panel)}
    sets = {"matched":[i for i,c in enumerate(columns) if c in features],
            "remaining":[i for i,c in enumerate(columns) if c not in features],
            "all":list(range(len(columns))),"empty":[],"threshold":[]}
    if len(sets["matched"]) != len(features) or not features:
        raise ValueError("Missing measurement channel")
    train,dev = pool("riskfit"),pool("policy_validation")
    labels = {r["id"]:r["y"] for r in load_json(ROOT/"data/truth/riskfit.json") if r["id"] in train}
    folds = load_json(path/"split_manifest.json")["risk_fold_by_id"]

    def observe(c,t):
        return numeric_observation(t,raw[c][t])

    bank = {c:{t:observe(c,t) for t in TOOLS} for c in train}
    small = run_fold(train,bank,labels,folds,dev,observe,sets)
    binding = load_json(OUT/"controls.json")["binding"]
    for arm,control in (("threshold","rule_retrieval"),("empty","rule_masked")):
        ref = load_json(PRIVATE/binding/f"{control}.json")
        assert small[arm]["queue"] == ref["queue"]
        assert [a[:2] for a in small[arm]["trace"]] == [a for w in ref["windows"] for a in w["chosen"]]
    source = OUT.parent/"phase4"
    predictions = path/"nested_predictions.json"
    embeddings = path/"nested_monet.json"
    assert digest(predictions.read_bytes()) == load_json(source/"dev_splits/nested_manifest.json")["predictions_sha256"]
    assert digest(embeddings.read_bytes()) == load_json(source/"tool_value/nested_bank.json")["bank_sha256"]
    all_rows = {r["id"]:r for role in DEV_ROLES for r in load_json(ROOT/f"data/truth/{role}.json")}
    vectors = load_json(embeddings)
    outer = load_json(predictions)["folds"]
    verify_roles({f:[all_rows[c] for c in data["outer_hold"]] for f,data in outer.items()})
    negative, expanded = [],{}
    for fold,data in outer.items():
        held = data["outer_hold"]
        verify_roles({"train":[all_rows[c] for c in data["risk_oof"]],"held":[all_rows[c] for c in held]})
        fit = {c:r for c,r in data["risk_oof"].items() if r["base"] == 0}
        observations = {c:{SECOND:r["second"],MONET:vectors[c]} for c,r in fit.items()}
        targets = {c:all_rows[c]["y"] for c in fit}
        test = {c:{k:r[k] for k in ("p","logit")} for c,r in held.items() if r["base"] == 0}
        negative.extend(test)

        def acquire(c,t):
            return held[c]["second"] if t == SECOND else vectors[c]

        expanded[fold] = run_fold(fit,observations,targets,data["inner_fold_by_id"],test,acquire,sets)
    path = PRIVATE/"mechanism.json"
    write_json(path,{"small":small,"expanded":expanded})
    path.chmod(0o600)
    report = {"trace":digest(path.read_bytes()),"features":sorted(features),
              "small":summarize({"panel":small},[all_rows[c] for c in dev]),
              "expanded":summarize(expanded,[all_rows[c] for c in negative]),
              "seconds":perf_counter()-started,"remote_calls":0,"physical_forwards":0}
    write_json(OUT/"mechanism.json",report)
    for role in ("small","expanded"):
        print(role,[(a,x["captured_fn"],x["prioritized"],x["oof_brier_gain"]) for a,x in report[role].items()])


if __name__ == "__main__":
    main()
