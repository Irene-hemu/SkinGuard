"""Reconstruct generation receipts and seal rankings before opening evaluation labels."""
import json
from collections import Counter
from phase7_common import OUT, RUN, K, N, P0, load, fp, order, seal, table, filehash
from phase7_agent import context, prompt, schema
from phase7_permissions import check_receipt
from phase7_baselines import replay, slot
from phase7_rag import verify_doc, retrieve, GENERIC

MAIN = ["A0","A1","A2","A3","A4","A5"]
EXTRA = ["masked","threshold","hidden","shift"]


def stage_result(folder,lock,key,case,arm,stage,h):
    info,docs,queries,request = context(case,arm,stage,h)
    assert len(docs)<=5 and all(verify_doc(d) for d in docs)
    spec = schema(stage,len(docs),info["signals"]["M"] is not None)
    logs = []
    for attempt in range(3):
        rec = load(folder/f"{key}-{stage}-{attempt}.json")
        logs.append(rec)
        msg = prompt(info,request,attempt)
        assert rec["fingerprint"]==fp([lock,key,stage,msg,spec])
        assert rec["docs"]==docs and rec["queries"]==queries
        assert rec["output"]<=384 and rec["input"]+rec["output"]<=4096 and rec["panel_tokens"]<=1000
        try:
            obj = check_receipt(json.loads(rec["raw"]),spec)
        except ValueError:
            assert rec["error"]
            continue
        assert rec["error"] is None
        return obj,logs
    raise ValueError("missing legal receipt")


def historical(f):
    root = P0/"run1"/str(f)
    choice = load("phase6/P0/selection_lock.json")["folds"][str(f)]["choice"]
    for i in [0,6,19,24,25,26,99]:
        filename = (f"full-{i}-{choice}-100-None" if 24<=i<=26 else
                    "B-19-old-50-None" if i==99 else f"B-{i:02}-{choice}-50-None")
        rec = load(root/(filename+".json"))
        yield "old_Feedback" if i==99 else f"B{i:02}",rec


def audit_fold(f,lock,diagnostics=True):
    base = load(RUN/f"base{f}.json")
    scores = base["scores"]
    scores["S10"],scores["S10_union"] = {},{}
    rows,stats,ablations = {},[],[]
    n = len(base["cases"])
    assert n==N[f]
    for arm in MAIN+(EXTRA if diagnostics else []):
        folder = RUN/(f"fold{f}" if arm in MAIN else f"diag{f}")
        results = load(folder/"final.json")
        assert len(results)==n*(len(MAIN) if arm in MAIN else len(EXTRA))
        rows[arm],scores[arm] = {},{}
        cost = Counter()
        query_counts,panels,sources,patterns = Counter(),Counter(),Counter(),set()
        panel_hashes = {}
        for s,case in base["cases"].items():
            key = arm+"_"+s
            history = list(rows["A4"][s]["history"]) if arm=="masked" else []
            receipts = []
            prior = []
            if arm in ("A4","A5"):
                plan,logs = stage_result(folder,lock,key,case,arm,"plan",history)
                history.append(plan)
                receipts.extend(logs)
                if plan["queries"]:
                    feedback,logs = stage_result(folder,lock,key,case,arm,"feedback",history)
                    prior = logs[-1]["docs"]
                    receipts.extend(logs)
                    history.append(feedback)
            obj,logs = stage_result(folder,lock,key,case,arm,"decision",history)
            receipts.extend(logs)
            assert obj==results[key]
            r = logs[-1]
            docs,qs = r["docs"],r["queries"]
            if arm in ("A0","A1","A5","masked","threshold","hidden","shift"):
                assert not docs
            if arm=="A2":
                assert docs==base["panels"][s]["docs"]
            if arm=="A4":
                scores["S10"][s] = replay(case,docs,base["transfer"])
                union = {d["id"]:d for d in prior+docs}
                scores["S10_union"][s] = replay(case,list(union.values()),base["transfer"])
            scores[arm][s] = obj["review_priority"]
            queries = qs if arm!="masked" else []
            query_counts.update(queries)
            panels[tuple(d["id"] for d in docs)] += 1
            sources.update(d["chapter"] for d in docs)
            panel_hashes[s] = fp(docs)
            patterns.add(tuple(sorted(d["chapter"] for d in docs)))
            raw = [d["id"] for q in ([GENERIC] if arm=="A3" else queries) for d in retrieve(q)]
            cost.update(dict(calls=len(receipts),errors=sum(a["error"] is not None for a in receipts),
                             input_tokens=sum(a["input"] for a in receipts),generated=sum(a["output"] for a in receipts),
                             panel_tokens=sum(a["panel_tokens"] for a in receipts),
                             decision_panel_tokens=r["panel_tokens"],seconds_share=sum(a["batch_seconds_share"] for a in receipts),
                             queries=len(queries),query_cases=int(bool(queries)),feedback=int(len(history)==2 and arm!="masked"),
                             extra=int(len(history)==2 and bool(history[1]["queries"]) and arm!="masked"),
                             repeats=len(queries)-len(set(queries)),empty=int(not docs),returned=len(docs),
                             raw_hits=len(raw),duplicate_hits=len(raw)-len(set(raw)),citing=int(bool(obj["evidence_ids"])),
                             repeated_citation=int(len(set(obj["evidence_ids"]))<len(obj["evidence_ids"]))))
            rows[arm][s] = dict(history=history,docs=docs,queries=qs,decision=obj,receipt=fp(receipts),
                                tokens=sum(a["input"]+a["output"] for a in receipts),calls=len(receipts))
        assert cost["calls"]==len(list(folder.glob(arm+"_*-*-*.json")))
        stats.append(dict(fold=f,arm=arm,n=n,model="Qwen2.5-VL-7B-Instruct BF16",**cost,
                          panel_hash=fp(panel_hashes),receipt_hash=fp(rows[arm])))
        ablations.append(dict(fold=f,arm=arm,distinct_queries=len(query_counts),distinct_panels=len(panels),
                              source_sets=len(patterns),chapters=len(sources),modal_panel=max(panels.values()),
                              **{k:cost[k] for k in ("queries","query_cases","feedback","extra","repeats","empty",
                                                   "returned","raw_hits","duplicate_hits","citing","decision_panel_tokens")}))
    queues = {name:order(values)[:K[f]] for name,values in scores.items()}
    for name,rec in historical(f):
        scores[name] = {slot(c):v for c,v in rec["scores"].items()}
        queues[name] = [slot(c) for c in rec["queue"]]
    for name,q in queues.items():
        assert len(set(q))==K[f] and set(q)<=base["cases"].keys()==scores[name].keys()
    return dict(scores=scores,queues=queues,rows=rows),stats,ablations


def main():
    lock = load(OUT/"P1_AGENT_SCHEMA.json")
    assert all(filehash(p)==h for p,h in lock["files"].items())
    hashes,stats,ablations = {},[],[]
    for f in range(4):
        pack,st,ab = audit_fold(f,fp(lock))
        seal(RUN/f"sealed{f}.json",pack)
        hashes[str(f)] = fp(pack)
        stats.extend(st)
        ablations.extend(ab)
    table("AGENT_RUNS",stats)
    table("RETRIEVAL_ABLATION",ablations)
    seal(OUT/"P1_RANKING_SEAL.json",dict(folds=hashes,agent=fp(lock)))


if __name__=="__main__":
    main()
