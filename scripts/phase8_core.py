import json
from phase7_common import Path, load, seal, fp, encode, order, K, N, NAMES, SEED

R = Path(".runtime/phase8_p1_repair")
O = Path("reports/phase8_p1_repair")


def obj(**fields):
    return dict(type="object",properties=fields,required=list(fields),additionalProperties=False)


def enum(*options):
    return dict(type="string",enum=list(options))


def job(key,text,schema):
    return dict(id=key,messages=[dict(role="user",content=text)],schema=schema)


def submit(name,jobs):
    assert len(set(j["id"] for j in jobs))==len(jobs)>0
    seal(R/(name+".jobs"),jobs)


def results(name):
    jobs=load(R/(name+".jobs"))
    assert load(R/(name+".done"))==fp(jobs)
    data={}
    for i in range(0,len(jobs),64):
        chunk=jobs[i:i+64]
        rec=load(R/f"{name}.{i}.receipt")
        assert rec["hash"]==fp(chunk)
        for j,row in zip(chunk,rec["rows"],strict=True):
            assert row["id"]==j["id"] and row["finish"]=="stop"
            data[j["id"]]=json.loads(row["raw"])
    return data


def probes():
    for i in range(24):
        a=10+i
        b=a+20
        x,y=[a,a,None],[b,b,None]
        if i//4==1:
            x[1]=b
        if i//4==2:
            x[1]=a+25
            y[1]=a+15
        if i//4==3:
            x,y=[a,a,a],[a,a,b]
        if i//4==4:
            x=y
        if i//4==5:
            x[0]=None
        for j in range(3):
            vals=[x,y] if j!=1 else [y,x]
            text="Synthetic only. Compare sums of available scores F,D,M. If F or D missing return invalid. Optional M ignored if absent. Which has higher sum? Equal sums tie. "
            yield job(f"{i}-{j}",text+json.dumps(dict(zip("AB",vals)),indent=2 if j==2 else None),
                      obj(choice=enum("A","B","tie","invalid")))


if __name__=="__main__":
    submit("7-synthetic",list(probes()))


def probe_metrics(name="7-synthetic"):
    d=results(name)
    rows=[[d[f"{i}-{j}"]["choice"] for j in range(3)] for i in range(24)]
    flip={"A":"B","B":"A","invalid":"invalid","tie":"tie"}
    print(rows)
    print("correct",sum(a=="B" for a,b,c in rows[:16])+sum(b=="A" for a,b,c in rows[:16]),"/32",
          "reverse",sum(a==flip[b] for a,b,c in rows),"format",sum(a==c for a,b,c in rows))


def repair():
    jobs=list(probes())
    for j in jobs:
        j["messages"][0]["content"]="Report A and B totals separately first. null F or D makes that total X, forcing invalid. null M counts as zero. "+j["messages"][0]["content"]
        num=dict(type="string",pattern="^([0-9]{1,3}|X)$")
        j["schema"]=obj(A=num,B=num,choice=enum("A","B","tie","invalid"))
    submit("7-repair",jobs)
