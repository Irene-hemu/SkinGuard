"""Build all diagnostic rankings before evaluating outcomes."""
from phase7_common import RUN,filehash
from phase8_core import R,O,fp,seal,load,order,K,N
from phase8_retry import collect
from phase8_rank import hybrid,window
from phase8_tasks import decision,ranks
from phase7_agent import observation,prompt,context,schema


def build(f):
    d=load(RUN/f"base{f}.json")
    prior=load(RUN/f"sealed{f}.json")
    cases=d["cases"]
    k=K[f]
    ref=d["scores"]["S04"]
    ids=window(ref,k)
    selected=load(O/"P8_SELECTION_LOCK.json")["selected"][f]
    assert len(cases)==N[f]
    scores={a:prior["scores"][a] for a in ("S04","S05","S_visual","S_nonLLM","S10","A0","A1","A4","A5","masked","B25","B19","old_Feedback")}
    assert scores["S04"]==ref
    runs={m:collect(f"{f}-{m}") for m in ("T0","T1","I2")}
    for mode,rows in runs.items():
        scores[mode]={s:v["review_priority" if mode=="T0" else "priority"] for s,v in rows.items()}
    for m in ("T0","T1","I2"):
        for j in load(R/f"{f}-{m}.jobs"):
            s=j["id"]
            e=cases[s]
            if m=="T0":
                info,_,_,request=context(e,"A1","decision",[])
                assert j["messages"]==prompt(info,request,0) and j["schema"]==schema("decision",0,e["M"] is not None)
            else:
                original=decision(s,e)
                if m=="I2":
                    parts=j["messages"][0]["content"]
                    assert parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
                    j["messages"][0]["content"]=parts[1]["text"].removeprefix("One aligned clinical photograph. ")
                assert j==original
    for a,p in [("named",f),("anon",f+4)]:
        rows=collect(f"{p}-outer{f}-{a}")
        assert rows.keys()==cases.keys()
        runs[a]=rows
        h=hybrid(d,k,{s:v["move"] for s,v in rows.items()})
        scores[a]=h[selected]
        if a=="named":
            scores.update(h)
    assert all(v.keys()==cases.keys() for v in scores.values())
    queues={a:order(x)[:k] for a,x in scores.items()}
    for a in scores.keys()&prior["queues"].keys():
        assert set(queues[a])==set(prior["queues"][a])
    return dict(scores=scores,queues=queues,window=ids,selected=selected,runs=runs)


def main():
    hashes=[]
    for f in range(4):
        pack=build(f)
        seal(R/f"rank{f}.json",pack)
        hashes.append(fp(pack))
    seal(O/"P8_RANKING_SEAL.json",dict(hashes=hashes,protocol=filehash(O/"P8_PROTOCOL_LOCK.json"),
         selection=filehash(O/"P8_SELECTION_LOCK.json"),receipts=fp({p.name:filehash(p) for p in R.glob("*.receipt")})))


if __name__=="__main__":
    main()
