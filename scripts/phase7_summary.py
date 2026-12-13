"""Aggregate only. No excerpts or identifiable slot-level rows are published."""
from collections import Counter,defaultdict
import csv
from statistics import mean
from phase7_common import OUT, RUN, NAMES, REG, load, fp, seal, table
from phase7_evaluate import open_sealed
from phase7_roles import cohort
from phase7_baselines import slot
from phase7_rag import db,verify_doc,STATIC
from phase7_seal import MAIN,EXTRA


def main():
    packs=open_sealed()
    bases=[load(RUN/f"base{f}.json") for f in range(4)]
    cases={s:e for b in bases for s,e in b["cases"].items()}
    groups=defaultdict(set)
    for s,e in cases.items():
        groups["missing" if e["pct"] is None else NAMES[e["pct"].index(max(e["pct"]))]].add(s)
    channels=[]
    for j,rec in enumerate(load(REG)["concepts"]):
        values=[e["M"][j] for e in cases.values() if e["M"] is not None]
        assert rec["id"]==NAMES[j]
        channels.append(dict(channel=j,name=rec["id"],translation=rec["label"],prompt=rec["prompt"],
                             n=len(values),min=min(values),mean=mean(values),max=max(values),
                             distinct=len(set(values)),top_pct=len(groups[rec["id"]])))
    table("CHANNELS",channels)
    truth={slot(c) for c,r in cohort().items() if r["y"]}
    mech,diversity=[],[]
    for arm in MAIN+EXTRA:
        rows={s:r for p in packs for s,r in p["rows"][arm].items()}
        panels={s:tuple(d["id"] for d in r["docs"]) for s,r in rows.items()}
        queries=[q for r in rows.values() for q in r["queries"]]
        sources=[d["chapter"] for r in rows.values() for d in r["docs"]]
        decision=[r["decision"] for r in rows.values()]
        modal=Counter(panels.values()).most_common(1)[0]
        stats=[r for r in csv.DictReader((OUT/"P1_AGENT_RUNS.csv").open()) if r["arm"]==arm]
        keys="calls errors input_tokens generated panel_tokens seconds_share queries query_cases feedback extra repeats empty returned raw_hits duplicate_hits citing repeated_citation decision_panel_tokens".split()
        mech.append(dict(arm=arm,unique_queries=len(set(queries)),distinct_panels=len(set(panels.values())),
                         modal_panel_n=modal[1],distinct_chapters=len(set(sources)),
                         distinct_source_sets=len({tuple(sorted(d["chapter"] for d in r["docs"])) for r in rows.values()}),
                         unique_chunks=len(set(x for v in panels.values() for x in v)),
                         repeated_decision_signals=sum(o["supporting_facts"]==o["counterevidence"] for o in decision),
                         M_unreliable=sum(o["reason"]=="M unreliable" for o in decision),
                         **{k:sum((float if k=="seconds_share" else int)(r[k]) for r in stats) for k in keys}))
        if arm in ("A2","A3","A4"):
            for group,ids in groups.items():
                diversity.append(dict(arm=arm,top=group,n=len(ids),panels=len({panels[s] for s in ids}),
                                      modal_n=Counter(panels[s] for s in ids).most_common(1)[0][1],
                                      sources=len({d["chapter"] for s in ids for d in rows[s]["docs"]})))
    table("MECHANISMS",mech)
    table("PANEL_DIVERSITY",diversity)
    failure=[]
    for f,p in enumerate(packs):
        for ref in ("S_nonLLM","A5","S10","B25"):
            a,b=set(p["queues"]["A4"]),set(p["queues"][ref])
            for label,ids in (("gain",a-b),("loss",b-a),("both",a&b),("missed",cases.keys()-a-b)):
                ids=ids & truth & p["scores"]["A4"].keys()
                decisions=[p["rows"]["A4"][s]["decision"] for s in ids]
                failure.append(dict(fold=f,ref=ref,bucket=label,n=len(ids),
                                    tied_at20=sum(o["review_priority"]==20 for o in decisions),
                                    abstain=sum(o["classification"]=="indeterminate" for o in decisions),
                                    citing=sum(bool(o["evidence_ids"]) for o in decisions),
                                    disagreement=sum(abs(cases[s]["F"][0]-cases[s]["D"][0])>=.1 for s in ids)))
    table("FAILURE_BUCKETS",failure)
    anchors=[]
    for t in STATIC:
        chunks=list(db().execute("select chunk_id,content from passages where title=? and heading='History and Physical' order by chunk_id",(t,)))
        anchors.append(dict(title=t,ids=[r[0] for r in chunks],hash=fp([r[1] for r in chunks])))
    seal(OUT/"P1_STATIC_SOURCES.json",anchors)


if __name__=="__main__":
    main()
