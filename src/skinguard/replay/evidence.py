"""Phase8 joint image and numeric decisions under the frozen DDI protocol."""
import fcntl
import json
import random
import subprocess
import sys

import httpx
import numpy as np
from PIL import Image

from .base import ROOT, dataset, dmy, require, sha
from .gateway import Gateway, MODEL, RETURNED, URL, digest
from .numeric import HEADS
from .pace import PacedGateway
from .readout import TAILS, messages, paired, parse, vlm
from .run import baseline_gate
from .trials import Inputs

OUT = ROOT / "joint"
REG = "phase3/monet/concept_registry.json"
INTRO = ("Jointly weigh the photographs and these correlated target model outputs, "
         "including counterevidence. Classifiers give [malignancy score, logit], "
         "higher means more suspicious. TTA is an augmented view. "
         "These are research proxies, not clinical probabilities. ")
EXTRA = ("DINOv2 also gives its training percentile fraction as third value. "
         "MONET concepts give [cosine, training percentile fraction], higher means "
         "stronger text similarity, not proven findings or malignancy probabilities. ")


def percent(train, test):
    return (train[:, None] <= test[None, :]).mean(axis=0)


def packets(z, dn, pct, mon, ranks, names):
    require(len(names) == len(set(names)) == len(mon) == len(ranks) == 12, "concept order")
    require(len(z) == 4 and np.isfinite([*z, dn, pct, *mon, *ranks]).all(), "bad features")
    require(0 <= pct <= 1 and all(0 <= x <= 1 for x in ranks), "bad ranks")

    def pair(x):
        return [round(float(dmy.expit(x)), 6), round(float(x), 6)]

    base = {k: pair(v) for k, v in zip(HEADS, z)}
    ext = dict(base, DINOv2=pair(dn) + [round(float(pct), 6)],
               MONET={k: [round(float(x), 6), round(float(p), 6)]
                      for k, x, p in zip(names, mon, ranks)})
    return {"P": "", "N": INTRO + json.dumps(base), "E": INTRO + EXTRA + json.dumps(ext)}


def prepare():
    from pathlib import Path
    df, _, splits, _, pool = dataset()
    tools = dict(np.load(ROOT / "tools.npz"))
    probs = np.load(ROOT / "probabilities.npy")
    baseline_gate(df, pool, probs, tools)
    names = [c["id"] for c in json.loads(Path(REG).read_text())["concepts"]]
    dino, mon = [np.load(ROOT / (k + ".npy")) for k in ("dino", "monet")]
    cohort = json.loads((ROOT / "cohort.json").read_text())
    for k, arr in [("dino", dino), ("monet", mon)]:
        require(np.array_equal(arr, np.stack([np.load(ROOT/k/(r[3]+".npy")) for r in cohort])),
                "tool order drift")
    data = {}
    for f, (tr, te) in enumerate(splits):
        fold = np.load(ROOT / f"fold{f}.npz")
        require(np.array_equal(fold["train"], tr) and np.array_equal(fold["test"], te)
                and not np.intersect1d(tr, te).size, "split drift")
        z = fold["xte"]
        y, tone = df.y.to_numpy()[tr], df.skin_str.to_numpy()[tr]
        head = dmy.fit_vision_head(dino[tr], y, tone, dino[te])
        require(np.allclose(dmy.expit(z), probs[te,:4], atol=1e-10, rtol=0)
                and np.allclose(dmy.expit(head[3]), tools["D"][te], atol=1e-10, rtol=0), "head drift")
        ex = dmy.fit_stack_on_train(np.column_stack((fold["xtr"], head[1], mon[tr])), y, tone,
                                    np.column_stack((z, head[3], mon[te])))
        require(np.allclose(ex[3], tools["E0"][te], atol=1e-9, rtol=0), "extended drift")
        dp, mp = percent(head[1], head[3]), percent(mon[tr], mon[te])
        for j, i in enumerate(te):
            data[int(i)] = packets(z[j], head[3][j], dp[j], mon[i], mp[j], names)
    require(set(data) == set(range(651)), "missing cases")
    return data


def inject(msg, evidence):
    system = [dict(role="system", content="Strict output protocol. Reply with exactly one ASCII letter, A or B. Never include explanations, reasoning, prefixes, punctuation or whitespace. Start immediately with the answer letter.")] if msg[0]["content"][-1]["text"].endswith("capital letter A or B.") else []
    parts = msg[0]["content"]
    require(len(parts) == 11 and parts[-1]["type"] == "text", "unexpected prompt")
    if not evidence:
        return system + msg if system else msg
    return system + [dict(role="user", content=parts[:-1] + [
        dict(type="text", text=evidence + "\n" + parts[-1]["text"])])]


def synthetic(client):
    imgs = [vlm.preprocess_image(Image.new("RGB", (384,384), c), max_side=384, jpeg_quality=90)[0]
            for c in ("purple","black","red","gray","blue")]
    refs = [dict(b64=p, malignant=i%2==0, disease="synthetic", skin_tone="12", cosine_sim=.5)
            for i,p in enumerate(imgs[:4])]
    fixture = packets([.2,-.3,.4,-.5], .2, .55, [.2]*12, [.7]*12, list(map(str, range(12))))
    for group in "NE":
        for arm in TAILS:
            msg = inject(messages(imgs[-1], refs, arm), fixture[group])
            resp = client.call(arm, msg, group)
            require(resp == client.call(arm, msg, group), "cache")
            val = parse(arm, resp)
            require(not val.get("censored") and not val.get("abstain"), "synthetic AB")
            print("synthetic", group, arm, "ok", flush=True)
    require(client.db.execute("select count(response) from attempts").fetchone()[0] == 8, "fixture count")


def batch(inputs, data, client, pilot, groups):
    selected = [e for e in inputs.entries if e["pilot"] == pilot]
    result = {g: {} for g in groups}
    for n, e in enumerate(selected, 1):
        i = e["index"]
        payload = inputs.payload(e)
        tasks = [(g, a) for g in groups for a in TAILS]
        random.Random(digest([42, e, "joint"])).shuffle(tasks)
        detail = {g: {} for g in groups}
        for g, a in tasks:
            msg = inject(payload[a], data[i][g])
            detail[g][a] = parse(a, client.call(a, msg, digest([g,e])))
        for g in groups:
            result[g][str(i)] = dict(scores=paired(detail[g]), detail=detail[g])
        if n % 10 == 0 or n == len(selected):
            print("pilot" if pilot else "full", n, flush=True)
            for g in groups:
                clean = sum(all(not r["detail"][a]["abstain"] and not r["detail"][a]["censored"]
                                for a in ("C+","C-")) for r in result[g].values())
                if n >= 20:
                    require(clean >= .95*n, "AB coverage")
    require(len(selected) == (20 if pilot else 631), "case count")
    return result


def save(name, obj, verify=False):
    path = OUT / name
    if verify or path.exists():
        require(json.loads(path.read_text()) == obj, "artifact mismatch " + name)
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj))
        tmp.replace(path)


def execute(stage):
    from pathlib import Path
    verify = stage == "verify"
    require(sha(ROOT/"preflight.json") == "fd9f2651936ba457e7a2c60f1c80fb7532b616c674d4e64320528385949aa52a",
            "preflight drift")
    manifest = json.loads((ROOT/"preflight.json").read_text())
    require(manifest.pop("tails") == digest(TAILS)
            and all(sha(ROOT/name) == val for name,val in manifest.items()), "input drift")
    revision = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    if verify:
        revision = json.loads((OUT/"run.json").read_text())["revision"]
    else:
        require(subprocess.check_output(["git","branch","--show-current"],text=True).strip()
                == "experiment/architecture-replay" and not subprocess.check_output(["git","status","--porcelain"]),
                "wrong branch or dirty tree")
    data = prepare()
    sign = dict(revision=revision, inputs=manifest, protocol=sha(Path("docs/evidence_replay.md")),
                code=sha(Path(__file__)), packets=digest(data), registry=sha(Path(REG)), tails=TAILS,
                model=MODEL, returned=RETURNED, endpoint=URL, seed=42, max_success=7812,
                previous=sha(ROOT/"formal/values.json"))
    save("run.json", sign, verify)
    version = digest(sign)

    def offline(request):
        raise AssertionError("unmatched key in offline verification")

    def connect(directory):
        if verify:
            return Gateway(directory, version, transport=httpx.MockTransport(offline))
        return PacedGateway(directory, version)

    fixture = OUT / "fixture"
    fixture.mkdir(exist_ok=True)
    synthetic(connect(fixture))
    if stage == "synthetic":
        return
    inputs = Inputs()
    client = connect(OUT)
    result = batch(inputs, data, client, True, "PNE")
    previous = json.loads((ROOT/"formal/values.json").read_text())
    changes = sum(r != previous[i] for i,r in result["P"].items())
    print("pilot pure changed", changes, flush=True)
    save("pilot.json", result, verify)
    if stage == "pilot":
        return
    groups = "PNE"
    rest = batch(inputs, data, client, False, groups)
    for g in groups:
        result[g].update(rest[g])
    if "P" not in groups:
        result["P"] = previous
    require(all(set(v) == set(previous) for v in result.values()), "case mismatch")
    expected = 7812
    require(client.db.execute("select count(response),count(distinct key) from attempts").fetchone()
            == (expected,expected), "ledger mismatch")
    save("values.json", result, verify)
    print("verified" if verify else "completed", expected, flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    require(stage in ("synthetic", "pilot", "full", "verify"), "stage")
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(stage)
