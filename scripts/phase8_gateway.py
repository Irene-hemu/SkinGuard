"""Two fixed synthetic requests only. No patient payload interface."""
import asyncio
import base64
import io
import time
import httpx
from PIL import Image
from phase7_common import Path, fp, seal, load
from skinguard.phase5_gpt import GPTStream
from skinguard.phase2_provider import DEFAULT_PROFILES, stream_request

ROOT = Path(".runtime/phase8_p1_repair")


def synthetic(kind):
    if kind not in ("pair", "color"):
        raise PermissionError
    choices = ["A","B"] if kind=="pair" else ["red","blue"]
    spec = dict(type="object",properties=dict(answer=dict(type="string",enum=choices)),
                additionalProperties=False,required=["answer"])
    content = "JSON answer: which value is larger? A=.13 B=.42"
    if kind=="color":
        buf = io.BytesIO()
        Image.new("RGB",(128,128),"blue").save(buf,"PNG")
        content = [dict(type="text",text="JSON answer: solid color red or blue?"),
                   dict(type="image_url",image_url=dict(url="data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()))]
    return dict(messages=[dict(role="user",content=content)],model="gpt-6-luna",
                response_format=dict(type="json_schema",json_schema=dict(name="pick",strict=True,schema=spec)),
                stream=True,stream_options=dict(include_usage=True),max_tokens=256,temperature=0)


def run():
    profile = object.__new__(GPTStream)
    profile.config_path = DEFAULT_PROFILES
    endpoint,model,key = profile._profile()
    for kind in ("pair","color"):
        payload = synthetic(kind)
        start = time.time()
        seal(ROOT/f"{kind}.start",dict(at=start,endpoint=endpoint,hash=fp(payload)))
        rec = dict(code="pending",time_to_first_token_ms=None,stream_complete=False)
        result,metadata = asyncio.run(stream_request(endpoint,key,payload,rec,connect_timeout=10,idle_timeout=60,
            total_timeout=90,transport=httpx.AsyncHTTPTransport(proxy="http://127.0.0.1:27898"),
            cancelled=lambda:False,emit=lambda *a,**k:None))
        profile._record_metadata(metadata,key,rec)
        rec.update(seconds=time.time()-start,answer=result)
        if result is not None:
            rec["code"]="complete"
        seal(ROOT/f"{kind}.end",rec)
        if not rec["stream_complete"] or rec["model_actual"]!=model:
            break
        time.sleep(10)


if __name__=="__main__":
    run()
