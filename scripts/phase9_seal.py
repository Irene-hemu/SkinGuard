"""Append all promoted secondary comparisons before opening any outer outcomes."""
from phase9_select import *


def expanded(f,lock,labels):
    v,groups = load(R/"signal.json"),load(R/"components.json")
    pack = queues(f,lock["chosen"][f],labels,v,groups,lock["primary"])
    assert fp(pack)==lock["hashes"][f]
    data = load(R/f"refs{f}.json")[str(f)]
    scores = pack["scores"]
    scores["V03_wrong"] = {s:v[t] for s,t in mismatch(data["valid"],groups).items()}
    for a,g in lock["gates"].items():
        if a==lock["primary"] or not g["pass_gate"]:
            continue
        x,p = fusion(data,{slot(c):b for c,b in labels.items()},v,groups,a,lock["chosen"][f][a])
        pack["params"][a] = p
        scores.update({a:x["real"],a+"_noV":x["noV"],a+"_wrong":x["wrong"]})
    pack["queues"] = {a:order(z) for a,z in scores.items()}
    return pack


if __name__=="__main__":
    check()
    path = O/"P9_SELECTION_LOCK.json"
    lock = load(path)
    assert "all_queues" not in lock
    seal(O/"P9_PRIMARY_LOCK.json",lock)
    proofs = []
    for f in range(4):
        pack = expanded(f,lock,load(RUN/f"fit{f}.json"))
        seal(R/f"full{f}.json",pack)
        proofs.append(fp(pack))
    lock.update(all_queues=proofs,arms=list(pack["scores"]),sealed=now(),seal_code=filehash(__file__),
                comparisons="all vs S04, V00 and matched ablations, fold conditional component 2200 P8 seed")
    path.write_text(__import__("json").dumps(lock,indent=2)+"\n")
