"""Immutable offline protocol. No network client."""
from datetime import datetime, timezone
import csv
from phase7_common import Path, RUN, P0, fp, sha, load, filehash, seal, order, K, N, SEED


def _report(path, fallback):
    """Follow a git symlink text pointer when the checkout left a plain file."""
    path = Path(path)
    if path.is_dir():
        return path
    if path.is_file():
        try:
            target = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            target = ""
        if target and "\n" not in target and len(target) < 500:
            resolved = (path.parent / target).resolve()
            if resolved.is_dir():
                return resolved
    return Path(fallback)


O = _report("reports/phase9_final_rescue", "phase9/Final_rescue")
R = Path(".runtime/phase9_final_rescue")
P8 = Path(".runtime/phase8_p1_repair")
OLD = _report("reports/phase8_p1_repair", "phase8/P1_repair")
P7 = _report("reports/phase7_p1", "phase7/P1")
MODEL = Path.home()/".cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
OPTIONS = ["additional review for possible missed malignancy is warranted by the visual evidence",
           "visible evidence does not particularly support missed malignancy"]
TEXT = ["Offline research on clinical photographs. True label unknown. Based only on the visible photograph, "
        f"which hypothesis is more supported? A: {OPTIONS[i]}. B: {OPTIONS[1-i]}. "
        "These are comparative research labels, not a clinical diagnosis or a declaration of safety. "
        "Select A or B. Do not infer history, palpation, biopsy, or unobserved features." for i in range(2)]


def now():
    return datetime.now(timezone.utc).isoformat()


def check(sequences=0, gpu_hours=0, generations=0):
    d = load(O/"P9_DEADLINE.json")
    if now() >= d["stop_experiments"] or sequences > 16000 or gpu_hours > 24 or generations > 3000:
        raise RuntimeError("experiment cap")


def remote():
    raise PermissionError("GPT_CASE_BLOCKED")


def slot(c):
    return fp(["phase7", c])[:16]


def table(name, rows):
    with (O/f"P9_{name}.csv").open("x") as stream:
        w = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def mismatch(ids, groups):
    keys = sorted(ids, key=lambda c: fp(["P9", c]))
    for i in range(1, len(keys)):
        pairs = dict(zip(keys, keys[i:]+keys[:i]))
        if all(groups[a] != groups[b] for a,b in pairs.items()):
            return pairs
    raise ValueError("no derangement")


if __name__ == "__main__":
    check()
    weights = {p.name:filehash(p) for p in sorted(MODEL.glob("*")) if p.is_file()}
    assert sorted(v for k,v in weights.items() if k.endswith(".safetensors")) == sorted(load(OLD/"P8_PROTOCOL_LOCK.json")["weights"])
    seal(O/"P9_PROTOCOL_LOCK.json", dict(time=now(), deadline=filehash(O/"P9_DEADLINE.json"),
         model=MODEL.name, weights=weights, prompt=TEXT, backend="HF direct bf16 final raw logits (A-B + reversed B-A)/2, no thinking",
         sample="all 1512. six S04 strata per fold min fp([9,slot]); same image repeat, gray same size, shifted panel other component, solid and shape",
         gate="finite >=95%, repeat max abs <=1, median abs real-gray and real-swapped >0.1, K tie seats <=20%",
         fusion="S04 and S06 (fixed FDM) direct standardized OOF. L2 C=.1,1 and percentile ranks w=.1,.25,.5. controls same parameters noV and per-pool component derangement. No missing allowed",
         selection="within each family and base per outer maximize inner hits then weighted AP then minimum fold delta then smaller parameter. primary first eligible S04 L2, S06 L2, S04 rank, S06 rank. none -> diagnostic S04 L2 only plus controls",
         gates="spec 3.2/3.3 pooled >=2.5pp, >=3 nonnegative, worst>=-2.5pp, beat mismatch, AP loss<=.02. outer +5/+3/+3 and beat mismatch",
         gpt="BLOCKED zero requests. S04, fold fp([9,slot]) groups ten, .05, spec 4.3, 20 seeds",
         rag="existing only unless decision mechanism passes", prior={str(p):filehash(p) for p in
         [OLD/"P8_FROZEN.json",P7/"P1_FROZEN.json",Path("phase6/P0/frozen.json"),Path("scripts/phase8_images.py"),Path("scripts/phase9_core.py")]}))
