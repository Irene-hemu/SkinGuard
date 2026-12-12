"""Post-lock attribution of discordant FN membership using actual acquired observations."""
from phase5_probe import PRIVATE, ROOT, OUT, pool
from phase4_value import profiles
from skinguard.data import digest, load_json, write_json
from skinguard.phase4_value import order, numeric_observation
from skinguard.phase4_window import TOOLS


def main():
    result = load_json(OUT/"results.json")
    traces = {}
    for name in ("GPT_retrieval","GPT_masked","rule_retrieval"):
        path = PRIVATE/result["binding"]/f"{name}.json"
        assert digest(path.read_bytes()) == result["arms"][name]["trace"]
        traces[name] = load_json(path)
    train,dev = pool("riskfit"),pool("policy_validation")
    bank = load_json(ROOT/"phase4/bank_full.json")
    labels = {r["id"]:r["y"] for r in load_json(ROOT/"data/truth/riskfit.json") if r["id"] in train}
    observations = {c:{t:numeric_observation(t,bank[c][t]) for t in TOOLS} for c in train}
    model = profiles()["R3"].fit(train,observations,labels)
    fn = {r["id"] for r in load_json(ROOT/"data/truth/policy_validation.json") if r["id"] in dev and r["y"]}
    report = {}
    for reference in ("GPT_masked","rule_retrieval"):
        lost = fn & (set(traces[reference]["queue"])-set(traces["GPT_retrieval"]["queue"]))
        report[reference] = []
        for case in sorted(lost):
            comparison = {}
            for name in ("GPT_retrieval",reference):
                trace = traces[name]
                seen = {c:{} for c in dev}
                scores = {c:model.predict(r,[{}])[0] for c,r in dev.items()}
                ranks = [order(scores).index(case)+1]
                actions = []
                for i,w in enumerate(trace["windows"],1):
                    for (c,t),code in zip(w["chosen"],w["plan"]["actions"],strict=True):
                        seen[c][t] = numeric_observation(t,bank[c][t])
                        scores[c] = model.predict(dev[c],[seen[c]])[0]
                        if c == case:
                            actions.append({"round":i,"tool":TOOLS[t],"match":code in w["evidence"]})
                    ranks.append(order(scores).index(case)+1)
                assert order(scores)[:13] == trace["queue"]
                comparison[name] = {"ranks":ranks,"actions":actions}
            report[reference].append(comparison)
    write_json(OUT/"discordance.json",report)
    print(report)


if __name__ == "__main__":
    main()
