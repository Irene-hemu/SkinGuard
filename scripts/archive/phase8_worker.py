"""Private, single GPU, file queue. No network listeners."""
import os
import sys
import time
from phase7_common import Path, load, fp, seal, SEED
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

if __name__ == "__main__":
    root = Path(".runtime/phase8_p1_repair")
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    llm = LLM(model=sys.argv[1],max_model_len=8192,max_num_seqs=64,gpu_memory_utilization=.86,
              seed=SEED,enforce_eager=True,limit_mm_per_prompt={"image":1,"video":0})
    print("ready",flush=True)
    while not (root/"stop").exists():
        for path in sorted(root.glob(f"{gpu}-*.jobs")):
            out = path.with_suffix(".done")
            if out.exists():
                continue
            jobs = load(path)
            for i in range(0,len(jobs),64):
                chunk = jobs[i:i+64]
                dest = root/(path.stem+f".{i}.receipt")
                if dest.exists():
                    assert load(dest)["hash"]==fp(chunk)
                    continue
                params = [SamplingParams(temperature=0,seed=SEED,max_tokens=j.get("limit",192),
                            structured_outputs=StructuredOutputsParams(json=j["schema"])) for j in chunk]
                start=time.time()
                results=llm.chat([j["messages"] for j in chunk],params,use_tqdm=False,
                                 chat_template_kwargs={"enable_thinking":False})
                rows=[dict(id=j["id"],raw=x.outputs[0].text,finish=x.outputs[0].finish_reason,
                           tokens=[len(x.prompt_token_ids),len(x.outputs[0].token_ids)])
                      for j,x in zip(chunk,results,strict=True)]
                seal(dest,dict(hash=fp(chunk),rows=rows,seconds=time.time()-start))
                print(path.stem,i,len(rows),flush=True)
            seal(out,fp(jobs))
        time.sleep(1)
