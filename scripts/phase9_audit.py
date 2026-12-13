"""Read-only replay of earlier unlabelled panels. Public cost and control summaries."""
from time import perf_counter
from phase8_cards import state, cards, GENERIC, search, decision, encode, ARMS
from phase8_report import mechanism
from phase9_signal import audit
from phase9_core import *


def rag():
    start = perf_counter()
    same = repeated = total = 0
    for f in range(4):
        cases,base = state(f)
        real,hidden = [load(P8/f"{i}-follow.paths") for i in (f,f+4)]
        jobs = {j["id"]:j for j in load(P8/f"{f}-mechanism.jobs")}
        generic = []
        search(GENERIC,set(),generic)
        for i,(s,e) in enumerate(cases.items()):
            docs = real[s]["docs"]
            other = real[list(cases)[i-1]]["docs"]
            same += other==docs
            repeated += real[s]["log"]==["added","reject"]
            for a in ARMS:
                panel = {"matched":docs,"generic":generic[:len(docs)],"mismatch":other}.get(a,[])
                total += len(panel)
                key = a+"_"+s
                j = decision(key,e,"B",base[s],None if a=="none" else cards(e,panel))
                if a!="none":
                    choices = (hidden if a=="masked_start" else real)[s]["choices"]
                    j["messages"][0]["content"] += " Query option history "+encode(choices)
                assert jobs[key]==j
    assert all(not row["cites"] for row in mechanism())
    assert perf_counter()-start<1800
    return dict(identical=same,repeat_rejected=repeated,verified_cards=total)


def costs():
    _,_,rows = audit()
    rows.extend([dict(source="F/D/M outer cache",F=1512,D=590,M=587,M_missing=3,physical=0),
                 dict(source="deeper OOF CPU including additional MONET",physical=load(R/"deep.time")["count"],
                      worker_seconds=load(R/"deep.time")["seconds"]),
                 dict(source="outer V subset of GPUs above",sequences=1180,physical=590),
                 dict(source="new generation / external / new RAG",sequences=0,tokens=0,physical=0,remote_cost=0)])
    return rows


if __name__=="__main__":
    check()
    print(rag())
    table("COSTS",costs())
    table("GPT_COMPARISON",[dict(arm=a,description=d,status=status,hits=h) for a,d,status,h in [
        ("G00","S04","frozen",44),("G01","FD rule","control",43),("G02","20 rule-matched seeds","control mean",42.3),
        ("G03","batch 9B","NOT_EVALUATED",None),("G04","gpt-6-luna","GPT_CASE_BLOCKED",None),
        ("G05","reversal","BLOCKED",None)]])
