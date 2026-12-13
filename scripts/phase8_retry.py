from phase8_core import load, R, submit, fp, json
from phase7_agent import validate


def collect(name,queue=False):
    data={}
    for step in range(3):
        path=R/(name+".jobs")
        jobs=load(path)
        if not path.with_suffix(".done").exists():
            return None
        assert load(path.with_suffix(".done"))==fp(jobs)
        bad=[]
        for i in range(0,len(jobs),64):
            chunk=jobs[i:i+64]
            rec=load(R/f"{name}.{i}.receipt")
            assert rec["hash"]==fp(chunk)
            for j,row in zip(chunk,rec["rows"],strict=True):
                assert row["id"]==j["id"]
                if row["finish"]!="stop":
                    msg=j["messages"][-1]
                    extra=" Return compact JSON. No whitespace or padding."
                    if isinstance(msg["content"],str):
                        msg["content"]+=extra
                    else:
                        msg["content"][-1]["text"]+=extra
                    bad.append(j)
                else:
                    data[j["id"]]=validate(json.loads(row["raw"]),j["schema"])
        if not bad:
            return data
        name+="-retry"
        if queue and step<2:
            submit(name,bad)
        if not (R/(name+".jobs")).exists():
            return None
    raise ValueError("invalid after retries")


if __name__=="__main__":
    for p in sorted(R.glob("*.done")):
        if p.stem not in ("7-synthetic","7-repair") and "retry" not in p.stem:
            if collect(p.stem,True) is None:
                print("pending",p.stem)
