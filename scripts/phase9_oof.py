"""Fourth level upstream fits for training the stacker inside each inner validation split."""
from time import perf_counter
from phase4_nested import train_and_score, get_embeddings, group_folds
from skinguard.phase3_monet import MONET, assets_directory, load_encoder, observation
from skinguard.phase4_value import numeric_observation
from skinguard.vision import read_image
from phase9_core import *


def deep():
    start = perf_counter()
    root = Path(".runtime")
    vectors = [get_embeddings(root,k)["values"] for k in ("base","second")]
    groups = load(R/"components.json")
    needed = set()
    for key,data in load(P0/"inner.json").items():
        check()
        labels = load(RUN/f"fit{key[0]}.json")
        roles = data["inner_fold_by_id"]
        for j in range(4):
            path = R/f"deep-{key}-{j}.json"
            if not path.exists():
                rows = [dict(id=c,cluster=groups[slot(c)],patient=groups[slot(c)],y=labels[c])
                        for c in sorted(roles) if roles[c]!=j]
                split = group_folds(rows,{r["id"]:r["y"] for r in rows})
                out = {}
                logs = []
                for k in range(4):
                    parts = [[r for r in rows if (split[r["id"]]-k)%4 in indices] for indices in ((2,3),(1,),(0,))]
                    (base,bcal),(second,dcal) = [train_and_score(v,*parts) for v in vectors]
                    logs.append([bcal,dcal])
                    for c,(p,l,b) in base.items():
                        if not b:
                            out[c] = dict(p=p,logit=l,second=list(second[c][:2]))
                seal(path,dict(split=split,train=out,calibration=logs))
            needed.update(load(path)["train"])
        print(key,len(needed),flush=True)
    bank = load(P0/"bank.json")
    eligible = load(P0/"eligible.json")
    meta = {r["id"]:r for r in load(root/"data/runtime.json") if r["id"] in needed}
    encoder = None
    extra = {}
    for c in sorted(needed-bank.keys()):
        check()
        if not eligible[c]:
            extra[c] = None
        else:
            if encoder is None:
                encoder = load_encoder(assets_directory(root))
            rec = observation(meta[c]["file_hash"],encoder.score(read_image(meta[c])))
            extra[c] = numeric_observation(MONET,rec)
    seal(R/"extra.json",extra)
    seal(R/"deep.time",dict(seconds=perf_counter()-start,count=sum(x is not None for x in extra.values())))
    print(load(R/"deep.time"))


if __name__=="__main__":
    deep()
