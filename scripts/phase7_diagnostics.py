"""Optional predeclared comparisons on all slots, without outcomes."""
import json
from phase7_common import OUT, RUN, load, filehash, fp, seal
from phase7_run import batch, engine


def history(folder,key):
    rows = []
    for stage in ("plan","feedback"):
        for path in sorted(folder.glob(f"{key}-{stage}-*.json")):
            rec = load(path)
            if rec["error"] is None:
                rows.append(json.loads(rec["raw"]))
    return rows


if __name__=="__main__":
    lock = load(OUT/"P1_AGENT_SCHEMA.json")
    assert all(filehash(path)==h for path,h in lock["files"].items())
    llm = engine()
    for f in range(4):
        cases = load(RUN/f"base{f}.json")["cases"]
        folder = RUN/f"diag{f}"
        folder.mkdir(exist_ok=True)
        jobs = {}
        for s,case in cases.items():
            h = history(RUN/f"fold{f}","A4_"+s)
            assert h
            for arm in ("masked","threshold","hidden","shift"):
                jobs[arm+"_"+s] = (case,arm,h if arm=="masked" else [])
        results = batch(llm,folder,jobs,"decision",fp(lock))
        seal(folder/"final.json",results)
