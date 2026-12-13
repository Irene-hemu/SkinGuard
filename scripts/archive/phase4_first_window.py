"""Replay the first validated plan alongside its matched E0 without opening validation truth."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from phase4_diverse import shortlist
from phase4_value import profiles
from skinguard.data import digest, load_json, write_json
from skinguard.phase3_monet import MONET
from skinguard.phase4_development import Acquisition
from skinguard.phase4_matched import matched_views
from skinguard.phase4_medical import proposal
from skinguard.phase4_review import ReviewStore, reviewed_rag_actions
from skinguard.phase4_value import numeric_observation, order
from skinguard.phase4_window import TOOLS, validate_plan
from skinguard.store import encode
from skinguard.vision import real_cases


def main():
    root, out = Path(".runtime"), Path("phase4")
    control = load_json(out / "llm/diverse_control.json")
    lock = load_json(out / "policies/diverse_window.json")
    dbpath = root / "phase2_llm.sqlite"
    with closing(sqlite3.connect(dbpath.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT fingerprint,receipt FROM phase2_calls WHERE scope=? ORDER BY rowid LIMIT 2",
                          (lock["scope"],)).fetchall()
    first, next_request = rows
    receipt = json.loads(first[1])
    if not receipt["stream_complete"] or receipt["code"] != "VALIDATED":
        raise ValueError("First window lacks a complete decision")
    path = root / "phase4/bank_full.json"
    if digest(path.read_bytes()) != load_json(out / "tool_value/bank_full.json")["bank_sha256"]:
        raise ValueError("Observation provenance mismatch")
    bank = load_json(path)
    train, dev = [{r["id"]:r for r in real_cases(root, role) if r["base"] == 0}
                  for role in ("riskfit","policy_validation")]
    labels = {r["id"]:r["y"] for r in load_json(root / "data/truth/riskfit.json") if r["id"] in train}
    if train.keys() & dev.keys() or train.keys() | dev.keys() != bank.keys():
        raise ValueError("Invalid split")

    def acquire(case, tool):
        return numeric_observation(tool, bank[case][tool])

    training = {c:{t:acquire(c,t) for t in TOOLS} for c in train}
    profile = profiles()["R3"].fit(train, training, labels)
    initial = {c:profile.predict(r,[{}])[0] for c,r in dev.items()}
    k = lock["k"]
    report = {"scope":"first observed window, no FN endpoint; post hoc retrieval was not part of E1",
              "binding":control["binding"], "new_api_attempts":0, "physical_forwards":0}
    mapping = reviewed_rag_actions(ReviewStore(root), development_only=True)
    before = set(order(initial)[:k])
    after = {}
    for arm in ("E0","E1"):
        scores = initial.copy()
        session = Acquisition({c:r["p"] for c,r in dev.items()},dict.fromkeys(TOOLS,1),lock["b"],acquire)
        view, options = shortlist(dev,session,scores,lock)
        if digest(encode([control["binding"],0,encode(view),0]).encode()) != first[0]:
            raise ValueError("Initial candidate fingerprint changed")
        actions = ([str(r["slot"])+r["tools"][0] for r in view["slots"]] if arm == "E0"
                   else validate_plan(encode(receipt["action"]),view)["actions"])
        chosen = [options[a] for a in actions]
        for case, tool in chosen:
            session.acquire(case,tool)
            scores[case] = profile.predict(dev[case],[session.visible(case)[1]])[0]
        following, _ = shortlist(dev,session,scores,lock)
        if arm == "E1" and digest(encode([control["binding"],1,encode(following),0]).encode()) != next_request[0]:
            raise ValueError("Feedback fingerprint changed")
        after[arm] = set(order(scores)[:k])
        observed_cases = {c for c,_ in chosen}
        report[arm] = {"logical_checks":session.spent, "distinct_cases":len(observed_cases),
                       "tools":dict(Counter(t for _,t in chosen)), "queue_replacements":len(after[arm]-before),
                       "remaining_tools_on_selected_cases":sum(len(TOOLS)-len(session.visible(c)[1])
                                                               for c in observed_cases)}
        if arm == "E1":
            audit = Counter()
            for case in sorted(observed_cases):
                observations = {t:bank[case][t] for t in session.visible(case)[1]}
                plan = proposal(dev[case] | {"observations":observations,"excluded":[]}, lock["b"]-session.spent)
                audit["candidate_actions_after"] += len(plan["candidates"])
                audit["post_queries"] += plan["retrieval"]["requests"]
                audit["post_supported_refs"] += len(matched_views(plan,reviewed_actions=mapping)["E4"]["evidence"])
                audit["no_remaining_check"] += int(not plan["candidates"])
            report["post_observation_audit"] = dict(audit)
    report["between_arm_queue_replacements"] = len(after["E0"]-after["E1"])
    sequence = {}
    for name in ("diverse_control", "e1_controls", "diverse_transfer"):
        path = root / f"phase4/{name}.json"
        folder = "results" if name == "diverse_transfer" else "llm"
        if digest(path.read_bytes()) != load_json(out / folder / f"{name}.json")["trace"]:
            raise ValueError("Control trace mismatch")
        data = load_json(path)
        if name == "diverse_transfer":
            for pool in ("pool6", "pool12"):
                sequence[pool] = [(c,t) for fold in data.values() for c,t,ok in fold[pool]["trace"] if ok]
        else:
            control_run = data if name == "diverse_control" else data["traces"]["E0"]
            sequence[name] = [item for w in control_run["windows"] for item in w["chosen"]]
    report["control_sequence_audit"] = {}
    for name, steps in sequence.items():
        seen = set()
        first_monet = 0
        for case,tool in steps:
            if tool == MONET and case not in seen:
                first_monet += 1
            seen.add(case)
        report["control_sequence_audit"][name] = {
            "monet_successes": sum(tool == MONET for _,tool in steps),
            "monet_first":first_monet, "distinct_checked_cases":len(seen)}
    write_json(out / "llm/first_window.json",report)
    print(report)


if __name__ == "__main__":
    main()
