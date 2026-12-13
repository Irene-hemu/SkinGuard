"""One independent shard per local GPU. Both tokens read from a single full vocabulary forward."""
import os
import time
from phase9_core import *


def run():
    start = time.time()
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    assert gpu in range(4)
    check()
    import torch
    import transformers as tf
    from PIL import Image, ImageDraw
    processor = tf.AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    tok = processor.tokenizer
    tok.padding_side = "left"
    def encode(t):
        return tok.encode(t,add_special_tokens=False)
    prompts = [processor.apply_chat_template([dict(role="user",content=[dict(type="image"),dict(type="text",text=t)])],
               tokenize=False,add_generation_prompt=True,enable_thinking=False) for t in TEXT]
    ids = [encode(a)[0] for a in "AB"]
    for t in prompts:
        for a,i in zip("AB",ids):
            assert encode(t+a)==encode(t)+[i]
    assert len(set(ids))==2
    model = tf.Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,device_map="cuda:0",local_files_only=True).eval()
    index = load(R/"images.json")
    panel = load(R/"panel.json")
    tasks = [("real",s) for s in sorted(index)[gpu::4]]
    tasks += [(kind,s) for kind in ("repeat","gray","wrong") for s in sorted(panel)[gpu::4]]
    if gpu==0:
        tasks.extend([("solid","test"),("shape","test")])
    def image(kind,s):
        if s=="test":
            im = Image.new("RGB",(384,384),"gray")
            if kind=="shape":
                ImageDraw.Draw(im).ellipse((70,70,300,260),fill="brown")
            return im
        key = panel[s] if kind=="wrong" else s
        im = Image.open(R/(key+".jpg")).convert("RGB")
        assert sha(im.tobytes())==index[key]["pixels"]
        return Image.new("RGB",im.size,"gray") if kind=="gray" else im
    seal(R/f"gpu{gpu}.meta",dict(ids=ids,prompts=prompts,torch=torch.__version__,tf=tf.__version__,
         gpu=torch.cuda.get_device_name(),start=start,script=filehash(__file__)))
    with torch.inference_mode():
        for j in range(0,len(tasks),6):
            batch = tasks[j:j+6]
            path = R/f"gpu{gpu}-{j}.out"
            if path.exists():
                continue
            ims = [image(*pair) for pair in batch]
            x = processor(text=prompts*len(batch),images=[im for im in ims for _ in prompts],padding=True,return_tensors="pt").to("cuda")
            check(2*(j+len(batch))*4,(time.time()-start)/900)
            with path.with_suffix(".started").open("x") as f:
                f.write(str(len(batch)*2))
            t = time.time()
            logits = model(**x,use_cache=False,logits_to_keep=1).logits[:, -1, ids].float().cpu().tolist()
            seal(path,dict(tasks=batch,logits=logits,tokens=x.attention_mask.sum(1).tolist(),grid=x.image_grid_thw.tolist(),
                 seconds=time.time()-t,peak=torch.cuda.max_memory_allocated(),at=now()))
            print(j,flush=True)
    seal(R/f"gpu{gpu}.end",dict(seconds=time.time()-start,time=now()))


if __name__=="__main__":
    run()
