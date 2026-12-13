"""Export aggregate receipt diagnostics only."""
import csv
from collections import defaultdict,Counter
from phase7_common import RUN, filehash, INDEX
from phase7_agent import schema
from phase7_rag import verify_doc,retrieve,GENERIC
from phase8_core import R,O,seal,fp,load,order,SEED,K
from phase8_select import table
from phase8_cards import ARMS,state,route,cards,search
from phase8_retry import collect
from phase8_tasks import TASK,SCALE,REF,ADJUST,STRUCT,decision,ranks,windows
from phase8_rank import graph
from phase8_evidence import QUESTIONS,norm


def costs():
    counts=defaultdict(Counter)
    for p in sorted(R.glob("*.receipt")):
        rec=load(p)
        name=p.name.split(".")[0]
        c=counts[name.split("-",1)[1].replace("inner"+name[2:8][-1],"inner") if "-inner" in name else name[2:]]
        c["seconds"]+=rec["seconds"]
        c["batches"]+=1
        for r in rec["rows"]:
            c["generations"]+=1
            c["input"]+=r["tokens"][0]
            c["output"]+=r["tokens"][1]
            c["truncated"]+=r["finish"]!="stop"
    return [dict(name=k,**v) for k,v in sorted(counts.items())]


def mechanism():
    out=[]
    for a in ARMS:
        moves=Counter()
        count=changed=citations=tokens=nc=0
        for f in range(4):
            cases,_=state(f)
            d=collect(f"{f}-mechanism")
            paths=load(R/f"{f+4*(a=='masked_start')}-follow.paths")
            jobs={j["id"]:j for j in load(R/f"{f}-mechanism.jobs")}
            rec=load(R/f"{f}-mechanism.0.receipt")
            for s,e in cases.items():
                key=a+"_"+s
                x=d[key]
                moves[x["move"]]+=1
                changed+=x["move"]!=d["matched_"+s]["move"]
                count+=1
                citations+=x.get("cite","none")!="none"
                tokens+=next(row["tokens"][0] for row in rec["rows"] if row["id"]==key)
                if a!="none":
                    nc+=len(jobs[key]["schema"]["properties"]["cite"]["enum"])-1
                docs,log=route(e,paths[s]["choices"])
                assert docs==paths[s]["docs"] and log==paths[s]["log"]
                assert all(verify_doc(doc) for doc in docs)
        out.append(dict(arm=a,n=count,changed_vs_matched=changed,cites=citations,input=tokens,cards=nc,**moves))
    return out


def technical():
    paths=[r for f in range(4) for r in load(R/f"{f}-follow.paths").values()]
    print("RAG",Counter(tuple(r["choices"]) for r in paths),len({fp(r["docs"]) for r in paths}),
          len({d["chapter"] for r in paths for d in r["docs"]}))
    accepted=0
    for q,t in QUESTIONS:
        docs=[]
        search(q,set(),docs)
        accepted+=any(d["title"]==t for d in docs)
    print("top two",accepted)
    return [dict(query=r["query"],target=r["target"] or "reject",success=r["hit"],status=r["status"])
            for r in load(R/"technical.json")]


def export():
    c=costs()
    table("COSTS",c)
    print("local",sum(x["generations"] for x in c),sum(x["input"] for x in c),sum(x["output"] for x in c))
    table("EVIDENCE_ABLATION",mechanism())
    table("TECHNICAL",technical())
    api=[]
    for kind in ("pair","color"):
        rec=load(R/f"{kind}.end")
        api.append(dict(kind=kind,**{k:rec[k] for k in ("model_actual","code","http_status","seconds","prompt_tokens",
                        "completion_tokens","total_tokens","stream_complete")},cost="unknown",start=fp(load(R/f"{kind}.start"))))
    table("API_LEDGER",api)
    summary=list(csv.DictReader((O/"P8_SUMMARY.csv").open()))
    table("MODEL_COMPARISON",[dict(model="7B historical" if r["arm"]=="A1" else "Qwen3.5-9B",**r)
              for r in summary if r["arm"] in ("A1","T0","T1")]+[dict(model="gpt-6-luna",arm="T0-T3 unapproved fields / tariff unknown")])
    image=[dict(source="same local VLM" if r["arm"]!="S04" else "cached photo encoders and trained head",**r)
           for r in summary if r["arm"] in ("T1","I2","S04")]
    for row in csv.DictReader(open("reports/phase7_p1/P1_SUMMARY.csv")):
        if row["arm"] in ("S06","S07"):
            image.append(dict(source="frozen PAD image features",**row))
    table("IMAGE_ABLATION",image)
    pool=list(csv.DictReader((O/"P8_ARCHITECTURES.csv").open()))
    table("PROMPT_ABLATION",[r for r in pool if r["arm"].startswith("V")])
    e=dict(F=[0.,0.],D=[0.,0.],M=None)
    seal(O/"P8_AGENT_SCHEMA.json",dict(task=TASK,scale=SCALE,structure=STRUCT,reference=REF,adjust=ADJUST,
         legacy=schema("decision",0,True),absolute=decision("",e)["schema"],correction=decision("",e,"B",.5)["schema"],
         notes="M included only if observed. Dynamic options and card IDs in scripts/phase8_tasks.py and phase8_cards.py.",
         index=filehash(INDEX),jobs=fp({p.name:filehash(p) for p in R.glob("*.jobs")})))
    print("exif",sum(v["exif"] for f in range(4) for v in load(R/f"image{f}.json").values()))


if __name__=="__main__":
    export()
