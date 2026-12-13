"""Post-seal resolution check. Synthetic only, no outcome access."""
from collections import Counter
from time import perf_counter
import phase7_agent
from phase7_run import batch, engine
from phase7_common import RUN, OUT, seal, fp


def main():
    llm = engine()
    root = RUN/"resolution"
    root.mkdir(exist_ok=True)
    jobs = {}
    for i in range(32):
        case = dict(F=[.01+.009*i,-6+.12*i],D=[.01+.12*(i%8),-8+1.5*(i%8)],
                    M=[.25+.005*((i+j)%12) for j in range(12)] if i%8 else None,
                    pct=[((i+j)%12)/12 for j in range(12)] if i%8 else None)
        jobs[str(i)] = (case,"A4",[])
    t = perf_counter()
    key = fp(jobs)
    plans = batch(llm,root,jobs,"plan",key)
    follow = {}
    for k,row in plans.items():
        jobs[k][2].append(row)
        if row["queries"]:
            follow[k]=jobs[k]
    for k,row in batch(llm,root,follow,"feedback",key).items():
        jobs[k][2].append(row)
    stats = {}
    for name in ("original","resolution"):
        folder = root/name
        folder.mkdir(exist_ok=True)
        if name=="resolution":
            phase7_agent.DECIDE += " Avoid rounding to multiples of ten. Use the units digit to distinguish close cases."
        results = batch(llm,folder,jobs,"decision",key)
        counts = Counter(r["review_priority"] for r in results.values())
        stats[name]=dict(distinct=len(counts),modal=max(counts.values()),scores=counts)
    print(stats)
    seal(OUT/"P1_RESOLUTION.json",dict(results=stats,seconds=perf_counter()-t,planning=32,
                                       feedback=len(follow),decisions=64))


if __name__=="__main__":
    main()
