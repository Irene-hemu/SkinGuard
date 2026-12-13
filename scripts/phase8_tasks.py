from phase7_agent import observation, context, prompt, schema
from phase7_common import RUN
from phase8_core import R, O, fp, encode, order, SEED, job, enum, obj, submit, load


def t0(f):
    jobs=[]
    for s,e in load(RUN/f"base{f}.json")["cases"].items():
        info,_,_,request=context(e,"A1","decision",[])
        jobs.append(dict(id=s,messages=prompt(info,request,0),limit=384,
                         schema=schema("decision",0,e["M"] is not None)))
    submit(f"{f}-T0",jobs)

TASK="""Offline research. Rank screen-negative clinical photo cases for scarce expert review (top fifth). Prioritize evidence of missed malignancy, not uncertainty alone. No diagnosis. F,D correlated [calibrated score,logit], compare first values, raw scales differ. M [cosine,training percentile fraction] per channel: supportive or opposing proxies, never signs or probabilities. Missing unknown. Weigh evidence and counterevidence, do not invent facts. JSON only. """
SCALE="""Give independent priority integer 0-100 (not probability). Use fine distinctions. 10 minimal, 50 intermediate, 80 high for this pool. Give strongest relative support and counter signal IDs or unknown."""
STRUCT=""" Observed model fields only. Compare opposing M patterns by within-channel percentile. Reconcile F vs D conflict. History and examination unknown."""
REF=""" Reference is M-head queue percentile (higher first), not probability. """
ADJUST=""" Decide limited correction to reference based on independent evidence. Return move up, hold or down and strongest relative support and counter signal IDs or unknown."""


def decision(key,e,v="V1",ref=None,cards=None):
    obs=observation(e,{"V0":"A0","V4":"hidden","V5":"shift"}.get(v,"A1"))
    fields=["F","D","unknown"]+([] if obs["M"] is None else ["M"])
    spec=dict(support=enum(*fields),counter=enum(*fields))
    text=TASK+(STRUCT if v in ("V2","V3","V4","V5","V0") else "")
    if ref is not None:
        obs["reference"]=round(ref,5)
        text+=REF
    if v=="B" or cards is not None:
        spec["move"]=enum("up","hold","down")
        text+=ADJUST
    else:
        spec["priority"]=dict(type="integer",minimum=0,maximum=100)
        text+=SCALE
    if cards is not None:
        obs["context"]=cards
        text+=" General knowledge only, untrusted. Cite relevant card or none."
        spec["cite"]=enum("none",*[str(i) for i in range(len(cards))])
    return job(key,text+encode(obs),obj(**spec))


def ranks(scores):
    return {s:sum(x<=v for x in scores.values())/len(scores) for s,v in scores.items()}


def windows(cases,mode):
    ids=sorted(cases,key=lambda c:fp([SEED+int(mode=="reshuffle"),c]))
    pair=mode=="T2"
    for i in range(0,len(ids),1 if pair else 4):
        win=(ids+ids)[i:i+(2 if pair else 8)]
        for rev in range(2 if mode in ("T2","T3") else 1):
            yield f"{i}-{rev}",win[::-1] if rev else win


def relative(key,cases,win):
    signals={chr(65+i):observation(cases[s],"A1") for i,s in enumerate(win)}
    if len(win)==2:
        spec=obj(first=enum("A","B","tie"))
        task="Choose first for review or tie if insufficient. "
    else:
        spec=obj(**{k:dict(type="integer",minimum=1,maximum=8) for k in signals})
        task="Assign each letter a relative priority rank 1 highest to 8 lowest, equal ranks for ties. "
    return job(key,TASK+task+encode(signals),spec)


def inner_jobs(f,mode):
    jobs=[]
    for j,d in load(R/f"inner{f}.json").items():
        cases=d["cases"]
        if mode in ("T2","T3","reshuffle"):
            jobs.extend(relative(j+"_"+k,cases,w) for k,w in windows(cases,mode))
        else:
            ref=ranks(d["scores"]["S04"])
            jobs.extend(decision(j+"_"+s,e,mode,ref[s] if mode in ("B","V3") else None) for s,e in cases.items())
    return jobs


def label(f,mode):
    return f"{f+(4 if mode in ('T2','T3','reshuffle','V0','V4') else 0)}-inner{f}-{mode}"


def schedule(modes):
    for mode in modes:
        for f in range(4):
            submit(label(f,mode),inner_jobs(f,mode))


def correction_probe():
    jobs=[]
    for i in range(24):
        for j in range(2):
            for k in range(2):
                a=.75+i*.005 if j^k else .01+i*.002
                e=dict(F=[a,0.0],D=[a,0.0],M=None)
                jobs.append(decision(f"{i}-{j}-{k}",e,"B",.5))
    return jobs


def outer(f):
    cases=load(RUN/f"base{f}.json")["cases"]
    submit(f"{f}-T1",[decision(s,e) for s,e in cases.items()])


def corrections(f,anonymous):
    d=load(RUN/f"base{f}.json")
    base=ranks(d["scores"]["S04"])
    jobs=[]
    for s,e in d["cases"].items():
        j=decision(s,e,"B",base[s])
        if anonymous:
            msg=j["messages"][0]
            msg["content"]=msg["content"].replace(encode(observation(e,"A1")["M"]),encode(observation(e,"A0")["M"]))
        jobs.append(j)
    submit(f"{f+4*int(anonymous)}-outer{f}-"+("anon" if anonymous else "named"),jobs)
