"""Local images only. No URL or path is exposed to the model."""
import base64
import hashlib
import io
from zipfile import ZipFile
from PIL import Image,ImageOps
from phase7_common import RUN, fp
from phase8_tasks import decision,load,submit,R
from phase8_core import seal


def photo(r):
    assert r["valid"] and r["split"] in {"base_train","riskfit","policy_validation","base_calibration"}
    path,member=r["source"]
    with ZipFile(path) as z:
        raw=z.read(member)
    assert hashlib.sha256(raw).hexdigest()==r["file_hash"]
    with Image.open(io.BytesIO(raw)) as src:
        img=ImageOps.exif_transpose(src).convert("RGB")
        assert list(img.size)==r["dimensions"]
        assert hashlib.sha256(str(img.size).encode()+img.tobytes()).hexdigest()==r["sha"]
        img.thumbnail((512,512),Image.Resampling.LANCZOS)
        buf=io.BytesIO()
        Image.frombytes("RGB",img.size,img.tobytes()).save(buf,"JPEG",quality=95)
        assert not Image.open(buf).getexif()
        return base64.b64encode(buf.getvalue()).decode(),dict(original=src.size,size=img.size,exif=bool(src.getexif()))


def run(f):
    cases=load(RUN/f"base{f}.json")["cases"]
    index={fp(["phase7",r["id"]])[:16]:r for r in load(".runtime/data/runtime.json")
           if r["split"] in {"base_train","riskfit","policy_validation","base_calibration"}}
    jobs=[]
    audit={}
    for s,e in cases.items():
        im,audit[s]=photo(index[s])
        j=decision(s,e)
        msg=j["messages"][0]
        msg["content"]=[dict(type="image_url",image_url=dict(url="data:image/jpeg;base64,"+im)),
                        dict(type="text",text="One aligned clinical photograph. "+msg["content"])]
        jobs.append(j)
    seal(R/f"image{f}.json",audit)
    submit(f"{f}-I2",jobs)


if __name__=="__main__":
    import sys
    run(int(sys.argv[1]))
