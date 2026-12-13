"""Development component audit and strictly nested upstream scores."""
import csv
from collections import Counter
from pathlib import Path
from subprocess import check_output
from time import perf_counter

from phase4_nested import inputs, group_folds, train_and_score, get_embeddings
from phase6_history import ROOT, PRIVATE, REPORT, LOCK_NAME
from skinguard.data import LABELS, digest, load_json, write_json
from skinguard.phase4_development import main_budget, verify_roles
from skinguard.store import encode


def fingerprint(obj):
    return digest(encode(obj).encode())


def check_edges(cohort):
    images = load_json(ROOT / "data/image_audit.json")["images"]
    links, counts, seen = {}, Counter(), set()
    with Path("../Data/PAD-UFES-20/metadata.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            patient, lesion = row["patient_id"], row["lesion_id"]
            key = digest(f"pad-v1:{patient}:{lesion}".encode())[:24]
            if key not in cohort:
                continue
            rec = cohort[key]
            assert patient == rec["patient"] and LABELS[row["diagnostic"]] == rec["y"]
            seen.add(key)
            file_hash, pixel, _, dhash = images[row["img_id"]]
            for field, val in dict(patient=patient, raw_lesion=lesion, sha=pixel or file_hash,
                                   duplicate=dhash).items():
                if not val:
                    continue
                pair = field, val
                counts[field] += int(pair in links)
                if links.setdefault(pair, rec["cluster"]) != rec["cluster"]:
                    raise ValueError(f"Split historical edge: {field}")
            counts["views"] += 1
    assert seen == cohort.keys()
    return dict(counts)


def audit():
    history = load_json(REPORT / "history_lock.json")
    for path, expected in history["inputs"].items():
        source = ROOT if path.startswith(("phase4/", "data/")) else Path("phase4")
        assert digest((source / path).read_bytes()) == expected
    for root in (ROOT, PRIVATE):
        assert digest((root / "phase4/nested_trajectories.json").read_bytes()) == history["expected"]
    cohort = inputs(ROOT, load_json(Path("phase4") / LOCK_NAME))
    folds = load_json(ROOT / "phase4/nested_predictions.json")["folds"]
    manifest = load_json(Path("phase4/dev_splits/nested_manifest.json"))
    meta = {r["id"]: r for r in load_json(ROOT / "data/runtime.json") if r["id"] in cohort}
    assert meta.keys() == cohort.keys()
    assert all(r["valid"] and r["split"] == cohort[c]["role"] for c, r in meta.items())
    eligible = {c: min(r["dimensions"]) >= 224 for c, r in meta.items()}
    vectors = load_json(ROOT / "phase4/nested_monet.json")
    assert len(vectors) == 826 and sum(v is None for v in vectors.values()) == 6
    assert all(eligible[c] == (v is not None) for c, v in vectors.items())
    y = {c: r["y"] for c, r in cohort.items()}
    outer = group_folds(list(cohort.values()), y)
    stats = []
    for f, data in folds.items():
        held, fit = data["outer_hold"], data["risk_oof"]
        assert held.keys() == {c for c in cohort if outer[c] == int(f)}
        assert fit.keys() == cohort.keys() - held.keys()
        assert group_folds([cohort[c] for c in fit], y) == data["inner_fold_by_id"]
        proof = manifest["folds"][int(f)]
        for c, r in (held | fit).items():
            src = proof["outer_fit_cal"] if c in held else proof["inner"][data["inner_fold_by_id"][c]]
            assert r["base"] == int(r["p"] >= src["base_threshold"])
            assert r["base"] or c in vectors
        neg = sorted(c for c in held if not held[c]["base"])
        n = len(neg)
        counts = [n, sum(y[c] for c in neg), *main_budget(n)]
        assert counts == [[148,19,29,74],[150,18,30,75],[160,24,32,80],[132,20,26,66]][int(f)]
        stats.append(dict(fold=f, n_fn_k_b=counts, negative_sha=fingerprint(neg),
                          m_unavailable=sum(not eligible[c] for c in neg), outer_sha=fingerprint(held),
                          groups_sha=fingerprint(data["inner_fold_by_id"])))
    paths = [ROOT / f"models/{k}_embeddings.joblib" for k in ("base", "second")]
    paths += [ROOT / f"data/{name}.json" for name in ("image_audit", "runtime", "split_manifest")]
    paths += [Path("phase5/mechanism.json"), Path("phase4/results/diverse_transfer.json"),
              Path("phase4/results/nested_evidence.json"), REPORT / "history_lock.json",
              Path("../Data/PAD-UFES-20/metadata.csv")]
    result = dict(commit=check_output(["git", "rev-parse", "77517867^{commit}"], text=True).strip(),
                  files={str(p): digest(p.read_bytes()) for p in paths}, folds=stats,
                  edges=check_edges(cohort), labels=LABELS, known_crossings=0,
                  pending="23 near-duplicate pairs, watermark and ruler review",
                  eligible_sha=fingerprint(eligible), monet_missing_in_bank=6,
                  components=len({r["cluster"] for r in cohort.values()}))
    target = REPORT / "data_audit.json"
    if target.exists() and load_json(target) != result:
        raise ValueError("Development inputs changed")
    write_json(target, result)
    write_json(PRIVATE / "eligible.json", eligible)
    return cohort, folds


def nested(cohort, folds):
    start = perf_counter()
    vectors = {kind: get_embeddings(ROOT, kind)["values"] for kind in ("base", "second")}
    plans, logs = {}, []
    for f, data in folds.items():
        inner = data["inner_fold_by_id"]
        for i in range(4):
            key = f"{f}-{i}"
            validation = {c: data["risk_oof"][c] for c in inner if inner[c] == i}
            train = [cohort[c] for c in sorted(inner) if inner[c] != i]
            split = group_folds(train, {r["id"]: r["y"] for r in train})
            oof = {}
            for j in range(4):
                roles = {"outer": list(data["outer_hold"]), "validation": list(validation),
                         "score": [c for c in split if split[c] == j],
                         "cal": [c for c in split if split[c] == (j+1) % 4],
                         "fit": [c for c in split if split[c] not in (j, (j+1) % 4)]}
                rows = {role: [cohort[c] for c in ids] for role, ids in roles.items()}
                verify_roles(rows)
                outputs = [train_and_score(v, rows["fit"], rows["cal"], rows["score"])
                           for v in vectors.values()]
                (base, bcal), (second, dcal) = outputs
                logs.append(dict(key=key, fold=j, roles=roles, base=bcal, second=dcal))
                for c, (p, logit, flag) in base.items():
                    assert c not in oof
                    oof[c] = dict(id=c, p=p, logit=logit, base=flag, second=list(second[c][:2]))
            assert oof.keys() == split.keys()
            plans[key] = dict(risk_oof=oof, outer_hold=validation, inner_fold_by_id=split)
    write_json(PRIVATE / "inner.json", plans)
    write_json(PRIVATE / "roles.json", logs)
    needed = {c for data in plans.values() for c, r in data["risk_oof"].items() if not r["base"]}
    missing = needed - load_json(ROOT / "phase4/nested_monet.json").keys()
    print(len(plans), len(logs), len(missing), perf_counter()-start, flush=True)


def supplement():
    from skinguard.phase3_monet import REVISION, MONET, provenance, assets_directory, load_encoder, observation
    from skinguard.phase4_value import numeric_observation
    from skinguard.vision import read_image

    start = perf_counter()
    registry = provenance()["registry_sha256"]
    bank = load_json(ROOT / "phase4/nested_monet.json")
    plans = load_json(PRIVATE / "inner.json")
    needed = {c for data in plans.values() for c, r in data["risk_oof"].items() if not r["base"]}
    meta = {r["id"]: r for r in load_json(ROOT / "data/runtime.json") if r["id"] in needed}
    eligible = load_json(PRIVATE / "eligible.json")
    cache = PRIVATE / "monet"
    cache.mkdir(exist_ok=True)
    encoder = None
    counts = Counter()
    for c in sorted(needed - bank.keys()):
        if not eligible[c]:
            bank[c] = None
            counts["unavailable"] += 1
            continue
        version = meta[c]["file_hash"]
        name = digest("||".join((version, REVISION, registry, "whole-image-v1")).encode()) + ".json"
        for folder in (cache, ROOT / "phase4/tool_cache/monet", ROOT / "phase3/monet_observations"):
            if (folder / name).exists():
                payload = load_json(folder / name)
                counts["hits"] += 1
                break
        else:
            if encoder is None:
                encoder = load_encoder(assets_directory(ROOT))
            image = read_image(meta[c])
            payload = observation(version, encoder.score(image))
            write_json(cache / name, payload)
            counts["forwards"] += 1
        assert payload["image_version"] == version
        bank[c] = numeric_observation(MONET, payload)
        assert len(bank[c]) == 12
    write_json(PRIVATE / "bank.json", bank)
    proof = {name: digest((PRIVATE / name).read_bytes()) for name in
             ("bank.json", "inner.json", "roles.json", "eligible.json")}
    receipt = dict(hashes=proof, counts=dict(counts), registry=registry, seconds=perf_counter()-start)
    path = REPORT / "inner_receipt.json"
    if path.exists():
        assert load_json(path)["hashes"] == proof
    else:
        write_json(path, receipt)
    print(receipt)


if __name__ == "__main__":
    nested(*audit())
    supplement()
