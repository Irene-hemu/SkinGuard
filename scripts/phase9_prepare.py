"""Trusted splitter exports component IDs only. Match historical compressed inputs byte for byte."""
import base64
import io
import numpy as np
from PIL import Image
from phase7_roles import cohort
from phase8_images import photo
from phase9_core import *


def prepare():
    check()
    groups = {slot(c):fp(r["cluster"]) for c,r in cohort().items()}
    assert len(groups)==1512
    seal(R/"components.json",groups)
    panel, old, windows = [], {}, []
    for f in range(4):
        x = load(RUN/f"base{f}.json")["scores"]["S04"]
        keys = sorted(x,key=lambda s:fp([9,s]))
        windows.extend([keys[i:i+10] for i in range(0,len(keys),10)])
        panel.extend(str(min(chunk,key=lambda s:fp([9,str(s)]))) for chunk in np.array_split(order(x),6))
        for j in load(P8/f"{f}-I2.jobs"):
            old[j["id"]] = sha(base64.b64decode(j["messages"][0]["content"][0]["image_url"]["url"].split(",")[1]))
    assert len(old)==590 and len(windows)==60
    seal(R/"windows.json",windows)
    audit = {}
    for r in load(".runtime/data/runtime.json"):
        s = slot(r["id"])
        if s not in groups:
            continue
        code,meta = photo(r)
        data = base64.b64decode(code)
        assert s not in audit and old.get(s,sha(data))==sha(data)
        im = Image.open(io.BytesIO(data)).convert("RGB")
        a = np.asarray(im.convert("L"),float)
        edge = np.abs(np.diff(a,axis=1))>48
        border = np.concatenate([a[:15],a[-15:]])
        audit[s] = dict(meta,jpeg=sha(data),pixels=sha(im.tobytes()),source=r["sha"],
                        text_or_marks=bool(max(edge.mean(1))>.15),line=bool(max((np.abs(np.diff(a,axis=0))>48).mean(1))>.15),
                        background=float(border.std()))
        with (R/(s+".jpg")).open("xb") as stream:
            stream.write(data)
    assert audit.keys()==groups.keys()
    seal(R/"images.json",audit)
    seal(R/"panel.json",mismatch(panel,groups))
    print(len(audit))


if __name__=="__main__":
    prepare()
