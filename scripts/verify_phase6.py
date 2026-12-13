"""Read-only gate audit. Run with python -B from project root."""
from collections import defaultdict
from math import isclose
from pathlib import Path


from phase6_diagnostics import replay_check
from phase6_history import REPORT, ROOT, PRIVATE, LOCK_NAME
from phase6_prepare import inputs, check_edges
from phase6_register import verify_inner
from phase6_supplement import table
from phase6_traces import sealed, verify
from skinguard.data import load_json, digest
from skinguard.phase4_development import verify_roles
from skinguard.phase6_heads import D, M


def history(cohort, folds):
    audit = load_json(REPORT/"data_audit.json")
    for path, sha in audit["files"].items():
        assert digest(Path(path).read_bytes())==sha
    assert check_edges(cohort)==audit["edges"]
    verify_roles({f:[cohort[c] for c in data["outer_hold"]] for f,data in folds.items()})
    verify_inner(cohort,folds)
    lock = load_json(REPORT/"history_lock.json")
    for p,sha in lock["inputs"].items():
        root = ROOT if p.startswith(("data/","phase4/")) else Path("phase4")
        assert digest((root/p).read_bytes())==sha
    for root in (ROOT,PRIVATE):
        assert digest((root/"phase4/nested_trajectories.json").read_bytes())==lock["expected"]
    original = load_json(ROOT/"phase4/nested_trajectories.json")
    for p,report in (("phase4/diverse_transfer","phase4/results/diverse_transfer"),
                     ("phase5/mechanism","phase5/mechanism")):
        src = ROOT/(p+".json")
        assert digest(src.read_bytes())==load_json(Path(report+".json"))["trace"]
        bundle = load_json(src)
        for f,group in bundle.get("expanded",bundle).items():
            original[f].update(group)
    actual = load_json(PRIVATE/"history.json")
    rows = table("HISTORICAL_REPLAY")
    assert len(rows)==64
    for row in rows:
        f,policy = row["fold"],row["policy"]
        old,new = original[f][policy],actual[f][policy]
        assert old["trace"]==new["trace"] and old["queue"]==new["queue"]
        assert sum(cohort[c]["y"] for c in old["queue"])==int(row["hits"])
        assert len(old["trace"])==int(row["actions"])
    print("G0",len(cohort),len(rows),"historical runs and nested roles checked")


def check_metrics(y, scores, queue, row):
    assert int(row["N"])==len(y) and int(row["FN"])==sum(y.values())
    assert len(queue)==len(y)//5==int(row["K"])
    hits = sum(y[c] for c in queue)
    assert hits==int(row["captured"]) and int(row["remaining_FN"])==sum(y.values())-hits
    assert isclose(float(row["precision"]),hits/len(queue))
    assert isclose(float(row["capture_rate"]),hits/sum(y.values()))
    assert isclose(float(row["brier"]),sum((scores[c]-y[c])**2 for c in y)/len(y))
    # Independent AP with equal scores grouped.
    bins = defaultdict(list)
    for c,v in scores.items():
        bins[v].append(y[c])
    seen = events = 0
    ap = 0.
    for v in sorted(bins,reverse=True):
        seen += len(bins[v])
        events += sum(bins[v])
        ap += sum(bins[v])*events/seen
    assert isclose(ap/sum(y.values()),float(row["ap"]))


def audit_reports(cohort, folds):
    rows = table("BASELINES")
    by_hash = defaultdict(list)
    grouped = defaultdict(list)
    key = lambda r: tuple(r[t] for t in ("track","strategy","head","seed","percent"))
    for r in rows:
        by_hash[r["trace_hash"]].append(r)
        grouped[key(r)].append(r)
    summaries = {key(r):r for r in table("BASELINES_SUMMARY")}
    assert summaries.keys()==grouped.keys()
    pool, queues = {},defaultdict(set)
    for rec,r,cases,models,choice in sealed():
        f,p,h,t,s = (rec[k] for k in ("fold","policy","name","track","seed"))
        associated = by_hash.pop(rec["sha"])
        y = {c:cohort[c]["y"] for c in cases}
        pool.update(y)
        assert len(y)==[148,150,160,132][int(f)]
        assert sum(y.values())==[19,18,24,20][int(f)]
        for row in associated:
            assert row["fold"]==f and row["track"]==t and int(row["strategy"][1:])==p
            assert row["head"]==h or (row["head"]=="H*" and choice==h)
            assert row["seed"]==("" if s is None else str(s))
            assert int(row["percent"])==rec["percent"]
            check_metrics(y,r["scores"],r["queue"],row)
            assert int(row["spent"])==int(row["cache_hits"])==r["spent"]
            assert int(row["api"])==int(row["tokens"])==int(row["physical_forwards"])==0
            for tool,code in ((D,"D"),(M,"M")):
                assert int(row[code+"_attempt"])==sum(a[1]==tool for step in r["rounds"] for a in step["actions"])
            queues[key(row)].update(r["queue"])
    assert not by_hash and len(pool)==590 and sum(pool.values())==81
    for k,group in grouped.items():
        total = summaries[k]
        assert {r["fold"] for r in group}==set("0123") and len(group)==4
        for name in ("captured","N","FN","spent","K","D_attempt","M_attempt","remaining_FN"):
            assert sum(int(r[name]) for r in group)==int(total[name])
        for name in ("ap","brier","auc","log_loss","ece"):
            assert isclose(sum(float(r[name])*int(r["N"]) for r in group)/590,float(total[name]))
    print("G1",len(grouped),"complete groups with independent AP, Brier, hits and ledger")
    for r in table("PAIRWISE"):
        def retrieve(prefix):
            return queues[(r[prefix+"track"],"B"+r[prefix+"policy"].zfill(2),r[prefix+"head"],r[prefix+"seed"],
                           "100" if r[prefix+"track"]=="full" else "50")]
        a,b = retrieve(""),retrieve("ref_")
        assert len(a)==len(b)==117 and len(a&b)==int(r["overlap"])
        for ids,field in ((a-b,"new"),(b-a,"lost"),(a&b,"common")):
            assert sum(pool[c] for c in ids)==int(r[field])
        assert int(r["valid"])==2200
    for r in table("PROMPTS"):
        assert all(r[k]=="True" for k in ("same_queue","slots","marked","actions","updates"))
    for r in table("RISK_CALIBRATION"):
        if r["head"]=="H*" and r["bin"]=="-1" and r["strategy"] not in ("B01","B02"):
            if r["alarm"]=="True":
                assert r["seed"]!="" and r["strategy"] in ("B14","B22")
    for r in table("RANDOM_CALIBRATION"):
        assert int(r["seeds"])==20 and abs(float(r["gap"]))<=.05 and float(r["lo"])<=0<=float(r["hi"])
    print("G2 deterministic matched states clear, random seed alerts checked in aggregate")
    for t in ("A","B"):
        for p in ("B06","B19"):
            a,b = [summaries[t,p,h,"","50"] for h in ("H*","old")]
            assert float(a["capture_rate"])>=float(b["capture_rate"])-.025
            if t=="A":
                assert float(a["brier"])<=float(b["brier"])+.005
                assert float(a["ap"])>=float(b["ap"])-.02
            assert int(a["captured"])>int(summaries["B","B00","H*","","50"]["captured"])
    print("G3 fixed and dynamic point estimates pass, uncertainty retained")


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    freeze = load_json(REPORT/"frozen.json")
    for path,sha in freeze["files"].items():
        assert digest(Path(path).read_bytes())==sha,path
    verify()
    print("Deterministic repeat",replay_check())
    cohort = inputs(ROOT,load_json(PRIVATE/"protocol"/LOCK_NAME))
    folds = load_json(ROOT/"phase4/nested_predictions.json")["folds"]
    history(cohort,folds)
    audit_reports(cohort,folds)
    assert "136 passed" in (REPORT/"regression.txt").read_text()
    assert all((REPORT/p).stat().st_size>300 for p in
               ["P0_ACCEPTANCE.md","P0_ITERATIONS.md","AGENT_REVIEW_PHASE6_P0.md"])
    print("G4 frozen files verified",len(freeze["files"]))


if __name__=="__main__":
    main()
