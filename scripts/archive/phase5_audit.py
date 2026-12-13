"""Read-only trajectory, accounting, evidence-confounding and subgroup audit."""
from contextlib import closing
import json
import sqlite3
from collections import Counter

from phase5_probe import PRIVATE, ROOT, OUT
from skinguard.data import load_json, digest, write_json
from skinguard.evaluation import metrics
from skinguard.phase4_window import TOOLS
from skinguard.phase5_feedback import PANELS, retrieve, rule
from skinguard.phase5_gpt import validate
from skinguard.store import encode
from skinguard.vision import real_cases


def audit(trace, knowledge, sources):
    actions = set()
    counts = Counter()
    decisions = []
    for window in trace["windows"]:
        view,plan = window["view"],window["plan"]
        assert validate(encode(plan),view) == plan
        assert len(view["slots"]) <= 6 and view["remaining"] == 33-len(actions)
        chosen = window["chosen"]
        assert len(set(c for c,t in chosen)) == len(chosen) == len(plan["actions"])
        assert len(plan["actions"]) <= 5
        for code,(c,t) in zip(plan["actions"],chosen,strict=True):
            assert TOOLS[t] == code[-1] and (c,t) not in actions
            if any(case == c for case,_ in actions):
                counts["followups"] += 1
            actions.add((c,t))
        masked = []
        for row in view["slots"]:
            masked.append({k:v for k,v in row.items() if k != "match"})
            key = str(row["slot"])+"M"
            if row.get("match"):
                assert knowledge and row["match"] == ["M"]
                assert window["evidence"][key] == sources
                counts["matched_slots"] += 1
                counts["selected_matches"] += key in plan["actions"]
            if "dino" in row:
                counts["dino_feedback_slots"] += 1
                gap = abs(row["base"]-row["dino"])
                if abs(gap-.10) <= .010001:
                    counts["rounded_near_threshold"] += 1
                elif knowledge:
                    assert bool(row.get("match")) == (gap >= .10)
        bare = view | {"slots":masked}
        counts["same_state_rule_set_changes"] += set(rule(view)["actions"]) != set(rule(bare)["actions"])
        decisions.append({"checks":len(chosen),"matched":len(window["evidence"]),
                          "selected_matches":sum(a in window["evidence"] for a in plan["actions"]),
                          "queue_replacements":window["replaced"],
                          "D":sum(a.endswith("D") for a in plan["actions"]),
                          "M":sum(a.endswith("M") for a in plan["actions"])})
    assert len(actions) == trace["spent"] <= 33
    return {"mechanism":dict(counts),"windows":decisions}


def main():
    result = load_json(OUT/"results.json")
    lock = load_json(OUT/"lock.json")
    rows = load_json(ROOT/"data/truth/policy_validation.json")
    truth = {r["id"]:r["y"] for r in rows}
    all_cases = real_cases(ROOT,"policy_validation")
    cases = {c["id"]:c for c in all_cases if c["base"] == 0}
    assert len(cases) == 67 and sum(truth[c] for c in cases) == 11
    sources = [source for p in PANELS for source in retrieve(p)]
    assert sources
    report = {"binding":result["binding"],"source_count":len({r["source"] for r in sources}),
              "feature_counts":dict(Counter(s["feature"] for s in sources)), "arms":{}}
    traces = {}
    for name in lock["arms"]:
        path = PRIVATE/result["binding"]/f"{name}.json"
        assert digest(path.read_bytes()) == result["arms"][name]["trace"]
        trace = load_json(path)
        traces[name] = trace
        info = audit(trace,name.endswith("_retrieval"),sources)
        if trace["status"] == "complete":
            queue = set(trace["queue"])
            assert len(queue) == 13 and queue <= cases.keys()
            assert sum(truth[c] for c in queue) == result["arms"][name]["captured_fn"]
            info["groups"] = {}
            for group in sorted(set(r["group"] for r in rows)):
                ids = {r["id"] for r in rows if r["group"] == group}
                group_rows = [c for c in all_cases if c["id"] in ids]
                info["groups"][group] = metrics(group_rows,queue & ids,truth)
        report["arms"][name] = info

    ledger = ROOT/"phase2_llm.sqlite"
    with closing(sqlite3.connect(ledger.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        receipts = db.execute("SELECT fingerprint,receipt,reserved_tokens FROM phase2_calls WHERE scope=? ORDER BY rowid",
                              (lock["scope"],)).fetchall()
    assert len(receipts) == len(result["receipts"]) <= 18
    cursor = 0
    for arm in lock["arms"][:2]:
        for i,w in enumerate(traces[arm]["windows"]):
            for retry in range(5):
                fingerprint,raw,reserved = receipts[cursor]
                cursor += 1
                r = json.loads(raw)
                assert r["provider"] == lock["provider"] and r["model_requested"] == lock["model"]
                assert r["stream"] and reserved >= (r["total_tokens"] or 0)
                assert fingerprint == digest(encode([result["binding"],arm,i,encode(w["view"]),retry]).encode())
                if r["code"] == "VALIDATED":
                    assert r["stream_complete"] and r["action"] == w["plan"]
                    break
            else:
                raise ValueError("No validated response")
    assert cursor == len(receipts)
    report["reservations"] = sum(r[2] for r in receipts)
    report["reported_tokens"] = sum(json.loads(r[1])["total_tokens"] or 0 for r in receipts)
    report["tokens_unknown"] = sum(json.loads(r[1])["total_tokens"] is None for r in receipts)
    report["network_seconds"] = sum(json.loads(r[1])["elapsed_ms"] for r in receipts)/1000
    write_json(OUT/"audit.json",report)
    print({arm:data["mechanism"] for arm,data in report["arms"].items()})
    print({k:v for k,v in report.items() if k != "arms"})


if __name__ == "__main__":
    main()
