"""Offline structured generation. Private append-only receipts, no rule fallback."""
import json
import os
import sys
import time
from phase7_common import OUT, RUN, SEED, encode, filehash, fp, load, seal
from phase7_agent import context, prompt, schema, validate
from phase7_rag import visible


def engine():
    from vllm import LLM
    return LLM(model=os.environ["P1_MODEL"],max_model_len=4096,max_num_seqs=64,
               gpu_memory_utilization=.72,enforce_eager=True,limit_mm_per_prompt={"image":0,"video":0},seed=SEED)


def batch(llm, folder, jobs, stage, lock):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    tokenizer = llm.get_tokenizer()
    completed = {}
    for attempt in range(3):
        pending = []
        for key,(case,arm,history) in jobs.items():
            if key in completed:
                continue
            info,docs,queries,request = context(case,arm,stage,history)
            spec = schema(stage,len(docs),info["signals"]["M"] is not None)
            msg = prompt(info,request,attempt)
            fingerprint = fp([lock,key,stage,msg,spec])
            path = folder/f"{key}-{stage}-{attempt}.json"
            if path.exists():
                rec = load(path)
                assert rec["fingerprint"]==fingerprint
                if rec["error"] is None:
                    completed[key] = validate(json.loads(rec["raw"]),spec)
                continue
            pt = len(tokenizer.encode(encode(info["quotes"])))
            assert pt<=1000
            sampling = SamplingParams(temperature=0,seed=SEED,max_tokens=384,
                                      structured_outputs=StructuredOutputsParams(json=spec))
            pending.append((key,path,msg,sampling,spec,dict(fingerprint=fingerprint,panel_tokens=pt,
                                                           docs=docs,queries=queries)))
        for start in range(0,len(pending),64):
            chunk = pending[start:start+64]
            t = time.time()
            outputs = llm.chat([r[2] for r in chunk],[r[3] for r in chunk],use_tqdm=False)
            elapsed = time.time()-t
            for (key,path,msg,_,spec,rec),result in zip(chunk,outputs,strict=True):
                out = result.outputs[0]
                error = None
                try:
                    completed[key] = validate(json.loads(out.text),spec)
                except (ValueError,TypeError) as exc:
                    error = str(exc)
                rec.update(raw=out.text,error=error,finish=out.finish_reason,input=len(result.prompt_token_ids),
                           output=len(out.token_ids),batch_seconds_share=elapsed/len(chunk))
                seal(path,rec)
            print(stage,attempt,start,len(chunk),len(completed),round(elapsed,2),flush=True)
    if completed.keys()!=jobs.keys():
        raise RuntimeError(f"{len(jobs)-len(completed)} exhausted; no imputation")
    return completed


def run(llm,folder,cases,arms,lock):
    folder.mkdir(exist_ok=True)
    jobs = {arm+"_"+s:(case,arm,[]) for s,case in cases.items() for arm in arms}
    auto = {k:v for k,v in jobs.items() if v[1] in ("A4","A5")}
    plans = batch(llm,folder,auto,"plan",lock)
    follow = {}
    for key,row in plans.items():
        auto[key][2].append(row)
        if row["queries"]:
            follow[key] = auto[key]
    for key,row in batch(llm,folder,follow,"feedback",lock).items():
        follow[key][2].append(row)
    results = batch(llm,folder,jobs,"decision",lock)
    seal(folder/"final.json",results)


def main():
    t = time.time()
    llm = engine()
    cold = time.time()-t
    if sys.argv[1]=="probe":
        folder = RUN/"probe"
        cases = {str(i):dict(F=[.05*i,-2.1],D=[.45-.05*i,-1.7],M=[.29]*12 if i else None,
                             pct=[((i+j)%12)/12 for j in range(12)] if i else None) for i in range(8)}
        run(llm,folder,cases,["A0","A1","A2","A3","A4","A5"],"synthetic")
        logs = [load(p) for p in folder.glob("*-*.json")]
        seconds = sum(r["batch_seconds_share"] for r in logs)
        seal(OUT/"P1_PROBE.json",dict(cold=cold,seconds=seconds,calls=len(logs),errors=sum(r["error"]!=None for r in logs),
             tokens_per_second=sum(r["output"] for r in logs)/seconds,max_context=max(r["input"]+r["output"] for r in logs),
             projected_5900=5900*seconds/len(logs)))
        return
    lock = load(OUT/"P1_AGENT_SCHEMA.json")
    assert all(filehash(path)==h for path,h in lock["files"].items())
    for f in range(4):
        cases = load(RUN/f"base{f}.json")["cases"]
        run(llm,RUN/f"fold{f}",cases,["A0","A1","A2","A3","A4","A5"],fp(lock))
    print("elapsed",time.time()-t,flush=True)


if __name__=="__main__":
    main()
