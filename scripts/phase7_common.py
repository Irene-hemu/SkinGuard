"""Offline P1 protocol and write-once evidence utilities. Run from project/."""
import csv
import hashlib
import json
from pathlib import Path

OUT = Path("reports/phase7_p1")
RUN = Path(".runtime/phase7_p1")
P0 = Path(".runtime/phase6_p0")
INDEX = Path(".runtime/phase3/medrag/index.sqlite")
REG = Path("phase3/monet/concept_registry.json")
N = [148, 150, 160, 132]
K = [29, 30, 32, 26]
SEED = 20261213
SEEDS = list(range(SEED, SEED + 20))
NAMES = "scale crust erosion ulcer erythema pigmented plaque papule fissure asymmetry irregular_border color_variation".split()


def read(path):
    return Path(path).read_text(encoding="utf8")


def load(path):
    return json.loads(read(path))


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fp(value):
    return sha(encode(value).encode())


def filehash(path):
    return sha(Path(path).read_bytes())


def seal(path, value):
    data = encode(value) + "\n"
    if path.exists():
        if read(path) != data:
            raise ValueError(f"sealed file mismatch {path}")
    else:
        tmp = path.with_suffix(".pending")
        tmp.write_text(data)
        tmp.replace(path)


def table(name, rows):
    import io
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = OUT / ("P1_" + name + ".csv")
    if path.exists():
        assert read(path) == buf.getvalue(), name
    else:
        path.write_text(buf.getvalue())


def order(scores, seed=SEED):
    return sorted(scores, key=lambda slot: (-scores[slot], fp([seed, slot])))


def register():
    public = load(RUN / "public.json")
    weights = {name: h for h, name in (s.split() for s in read(OUT / "weights.sha256").splitlines())}
    official = {a["rfilename"]: a["lfs"]["sha256"] for a in public["siblings"] if "lfs" in a}
    assert len(official) == 5 and all(weights[k] == v for k, v in official.items())
    files = [INDEX, REG, P0/"bank.json", P0/"inner.json", P0/"roles.json", P0/"eligible.json",
             P0/"run1/seal.json", Path(".runtime/phase4/nested_predictions.json"),
             Path("phase6/P0/frozen.json"), Path("phase6/P0/selection_lock.json"),
             Path("phase7/SkinGuard_Phase7_P1_Implementation.md"), OUT/"weights.sha256", Path(__file__).relative_to(Path.cwd())]
    seal(OUT/"P1_PROTOCOL_LOCK.json", dict(
        p0="e334aff1f4c1e47417c00ac98b8028a1326d64fb", files={str(p):filehash(p) for p in files},
        scope="PAD development only", cases=1512, N=N, FN=[19,18,24,20], K=K, D=590, M=587,
        semantic_status="assumed_for_development", channels=NAMES,
        fields=["local slot","F,D probability and logit","M cosine and train negative ECDF or unknown",
                "clinical_photo","limitations","allowed local panels and own plan"],
        authorization="User permits API calls without old quota. Local only for this study. Old ledger preserved.",
        model=public["id"], revision=public["sha"], license="Apache-2.0", backend="vLLM 0.20.2 BF16 text only",
        seed=SEED, random=SEEDS, ties="ascending SHA256 compact JSON [seed,opaque slot]", bootstrap=2200,
        targets_net_FN={"A4-S_nonLLM":5,"A4-A5":5,"A4-S10":3}, K_percent=[10,15,20,25,30],
        limits=dict(seconds=21600,iterations=4,queries=3,panel=5,panel_tokens=1000,context=4096,
                    calls=[1,1,1,1,3,3],retries=2,max_new_tokens=384,concurrency=64,temperature=0),
        arms=["anonymous","semantic","fixed","generic","autonomous","autonomous masked"],
        baselines=["F","D","mean","H*D","H*M","H*DM","standardized logistic C=.1",
                   "gradient boosting depth 2 40 trees lr=.05 min_leaf=15",
                   "logistic + static chapter interactions","logistic + dynamic chapter interactions",
                   "S09 weights on A4 panel","hash random x20"],
        selection="per outer fold inner pooled hits at floor(.2 n) per split, n weighted AP, lower standalone visual seconds + queries, complexity then ID; S00-07 and S00-09",
        rag="BM25 local StatPearls, photo exclusion, chapter diversity. 20/10 technical questions. 80% source and refusal, 100% anchors and hard modality",
        diagnostics="threshold, empty, generic, cyclic name shift, M hidden. No outer label tuning."))


if __name__ == "__main__":
    register()
