"""Reproduce the sealed PAD phase-one experiment and audit its interpretation."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import secrets
import subprocess
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from skinguard.data import LABELS, SPLITS, load_json, skin_group, write_json
from skinguard.policy import context, schema
from skinguard.risk import MASKS, features, gain_function, head
from skinguard.runtime import SECOND, STABILITY, queues
from skinguard.vision import real_cases, real_tool, tool_version
from verify_experiment import verify

POLICIES = ("B1", "B2", "B3", "B5", "REF")
TOOLS = (SECOND, STABILITY)
SEED = 20261210


def sha(value):
    return hashlib.sha256(value).hexdigest()


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run_file(root, policy, omitted=None):
    suffix = f"-no-{omitted}" if omitted else ""
    return load_json(root / "sealed" / f"{policy}-0.2-1.0{suffix}.json")


def screen_near_pairs(raw, pairs):
    archives = {}
    names = {item[0] for a, b, _ in pairs for item in (a, b)}
    for archive in (raw.parent / "images").glob("*.zip"):
        with zipfile.ZipFile(archive) as z:
            for entry in z.namelist():
                name = PurePosixPath(entry).name
                if name in names and not entry.startswith("__MACOSX/"):
                    archives[name] = archive, entry
    thumbnails = {}
    for name, (archive, entry) in archives.items():
        with zipfile.ZipFile(archive) as z, Image.open(io.BytesIO(z.read(entry))) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
            thumbnails[name] = np.asarray(rgb, dtype=np.float32) / 255
    for i, (a, b, distance) in enumerate(pairs, 1):
        left, right = thumbnails[a[0]], thumbnails[b[0]]
        correlation = float(np.corrcoef(left.flatten(), right.flatten())[0, 1])
        diff = float(np.abs(left - right).mean())
        yield {"candidate": f"DH{i:03d}", "split_a": a[2], "split_b": b[2],
               "hamming_distance": distance, "downsampled_rgb_correlation": round(correlation, 5),
               "mean_absolute_rgb_difference": round(diff, 5), "same_dimensions": a[3] == b[3],
               "pixel_hash_equal": a[5] == b[5],
               "screen_high_similarity": correlation >= .95 and diff <= .08}


def image_audit(root, raw):
    with raw.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    official = load_json(root / "data" / "image_audit.json")["images"]
    manifest = load_json(root / "data" / "runtime.json")
    by_case = {row["id"]: row for row in manifest}
    by_image = {PurePosixPath(row["source"][1]).name: row for row in manifest if row["source"]}
    truth = {split: load_json(root / "data" / "truth" / f"{split}.json") for split in SPLITS}
    cluster_splits, patient_splits = defaultdict(set), defaultdict(set)
    disagreements = 0
    for split, labels in truth.items():
        for label in labels:
            cluster_splits[label["cluster"]].add(split)
            patient_splits[label["patient"]].add(split)
            disagreements += by_case[label["id"]]["split"] != split
    aggregate = Counter()
    owners, lesion_splits, duplicate_splits = defaultdict(set), defaultdict(set), defaultdict(set)
    items, diagnoses = [], {}
    for row in rows:
        patient, lesion = row["patient_id"], row["lesion_id"]
        case = by_case.get(sha(f"pad-v1:{patient}:{lesion}".encode())[:24])
        name = row["img_id"]
        _, pixels, dimensions, dhash = official[name]
        split = case["split"] if case else "not_registered"
        group = skin_group(row["fitspatrick"])
        attributes = row["diagnostic"], LABELS[row["diagnostic"]], group, group == "unknown", row["biopsed"]
        aggregate["image", split, *attributes] += 1
        if name in by_image:
            aggregate["case", split, *attributes] += 1
            diagnoses[by_image[name]["id"]] = row["diagnostic"]
        owners[lesion].add(patient)
        lesion_splits[lesion].add(split)
        if case and dimensions and dhash:
            items.append((name, case["id"], split, dimensions, int(dhash, 16), pixels))
            duplicate_splits["pixels", pixels].add(split)
            duplicate_splits["dhash", dhash].add(split)
    fields = ("unit", "split", "diagnosis", "malignant", "skin_group", "skin_missing", "biopsied")
    table = [dict(zip(fields, key), n=count) for key, count in sorted(aggregate.items())]
    near = Counter()
    pairs = []
    for left, right in itertools.combinations(items, 2):
        if left[1] == right[1] or left[2] == right[2]:
            continue
        distance = (left[4] ^ right[4]).bit_count()
        if 0 < distance <= 4:
            near[distance] += 1
            if distance <= 2:
                pairs.append((left, right, distance))
    screen = list(screen_near_pairs(raw, pairs))
    write_json(root / "phase2" / "audit" / "near_duplicate_review_local.json",
               [row | {"image_a": a[0], "image_b": b[0]} for row, (a, b, _) in zip(screen, pairs)])
    missing = [r for r in table if r["unit"] == "image" and r["skin_missing"]]
    counts = {
        "image_rows": len(rows), "case_rows": len(manifest),
        "patients": len({r["patient_id"] for r in rows}), "raw_lesion_ids": len(owners),
        "cross_patient_reused_lesion_ids": sum(len(x) > 1 for x in owners.values()),
        "raw_lesion_ids_cross_split": sum(len(x) > 1 for x in lesion_splits.values()),
        "patients_cross_split": sum(len(x) > 1 for x in patient_splits.values()),
        "components_cross_split": sum(len(x) > 1 for x in cluster_splits.values()),
        "exact_pixel_hashes_cross_split": sum(kind == "pixels" and len(s) > 1 for (kind, _), s in duplicate_splits.items()),
        "equal_perceptual_hashes_cross_split": sum(kind == "dhash" and len(s) > 1 for (kind, _), s in duplicate_splits.items()),
        "cross_split_near_dhash_pairs_by_distance": dict(sorted(near.items())),
        "near_candidates_with_high_screen_similarity": sum(row["screen_high_similarity"] for row in screen),
        "truth_manifest_split_disagreements": disagreements,
        "unknown_skin_images": sum(r["n"] for r in missing),
        "unknown_skin_images_malignant": sum(r["n"] for r in missing if r["malignant"]),
        "unknown_skin_images_biopsied": sum(r["n"] for r in missing if r["biopsied"] == "True"),
        "split_distribution": {split:{"n":len(labels),"malignant":sum(r["y"] for r in labels),
                             "groups":dict(Counter(r["group"] for r in labels))} for split, labels in truth.items()},
    }
    return counts, table, screen, diagnoses, truth


def summarize_actions(run, policy):
    cases = [case for case in run["cases"] if case["base"] == 0]
    masks = Counter("+".join(a for a in TOOLS if a in c["observations"]) or "none" for c in cases)
    for tool in TOOLS:
        observed = [c["observations"][tool] for c in cases if tool in c["observations"]]
        yield {
            "policy": policy, "tool": tool, "calls": len(observed), "failed": sum(o["status"] != "ok" for o in observed),
            "logical_forwards": sum(o["cost"] for o in observed), "physical_forwards": sum(o.get("physical_forwards", 0) for o in observed),
            "cache_hits": sum(bool(o.get("cache_hit")) for o in observed),
            "total_tool_receipt_seconds": sum(o.get("seconds", 0) for o in observed),
            "negatives": len(cases), "count_mask_empty": masks["none"], "count_mask_second": masks[SECOND],
            "count_mask_stability": masks[STABILITY], "count_mask_both": masks["+".join(TOOLS)],
            "run_spent": run["spent"], "budget": run["budget"], "cursor": run["cursor"],
        }


def compare_cases(runs, truth, diagnoses):
    # Omit non-needed identifiers and use an ephemeral random salt for case aliases.
    salt = secrets.token_bytes(32)
    cases = {p:{c["id"]:c for c in runs[p]["cases"]} for p in POLICIES}
    ranks = {}
    reviews = {}
    for p in POLICIES:
        queue = queues(runs[p])
        ranks[p] = {c["id"]: j for j,c in enumerate(queue["reviews"] + queue["remaining"],1)}
        reviews[p] = {c["id"] for c in queue["reviews"]}
    b3, b5 = reviews["B3"], reviews["B5"]
    y = {row["id"]:row["y"] for row in truth}
    negative = list(ranks["B1"])
    fn = {case for case in negative if y[case]}
    cohort = cases["B1"]
    comparison = []
    for id_ in negative:
        row = {"audit_case_token":hashlib.blake2b(id_.encode(),key=salt,digest_size=8).hexdigest(),
               "diagnosis_category":diagnoses.get(id_,"unknown"),"initial_fn":y[id_]}
        for p in POLICIES:
            case = cases[p][id_]
            observations = case["observations"]
            second = observations.get(SECOND,{})
            stability = observations.get(STABILITY,{})
            row.update({
                f"{p}_reviewed":int(id_ in reviews[p]),f"{p}_rank":ranks[p][id_],
                f"{p}_rank_change_vs_B1":ranks["B1"][id_] - ranks[p][id_], f"{p}_risk":round(case["risk"],4),
                f"{p}_evidence_mask":"+".join(a for a in TOOLS if a in observations) or "none",
                f"{p}_second_score":round(second["score"],4) if second.get("status") == "ok" else None,
                f"{p}_stability_std":round(stability["std"],4) if stability.get("status") == "ok" else None,
            })
        comparison.append(row)
    confusion = {cell:sum(c["base"]==p and y[i]==label for i,c in cohort.items())
                 for cell,p,label in [("TP",1,1),("FP",1,0),("FN",0,1),("TN",0,0)]}
    return comparison, {
        "cohort_size":len(cohort),"initial_negative":len(negative),"false_negative":len(fn),
        "k":runs["B3"]["k"],"budget":runs["B3"]["budget"],"confusion":confusion,
        "sensitivity":confusion["TP"] / (confusion["TP"] + confusion["FN"]),
        "specificity":confusion["TN"] / (confusion["TN"] + confusion["FP"]),
        "accuracy":(confusion["TP"] + confusion["TN"]) / len(cohort),
        "both_review_queues_total":confusion["TP"] + confusion["FP"] + runs["B3"]["k"],
        "B3_B5_review_intersection":len(b3 & b5),"B3_B5_review_jaccard":len(b3 & b5)/len(b3 | b5),
        "B3_B5_FN_intersection":len(b3 & b5 & fn),"B3_only_FN":len((b3-b5)&fn),"B5_only_FN":len((b5-b3)&fn),
        "B3_B5_swapped_diagnoses":{"B3_only":dict(Counter(diagnoses[i] for i in b3-b5)),
                                  "B5_only":dict(Counter(diagnoses[i] for i in b5-b3))},
        "B5_FN_unobserved_DINO":sum(SECOND not in cases["B5"][i]["observations"] for i in fn),
        "B2_B1_review_intersection":len(reviews["B1"] & reviews["B2"]),
        "B2_FN_gained":len((reviews["B2"]-reviews["B1"]) & fn),
        "B2_FN_lost":len((reviews["B1"]-reviews["B2"]) & fn),
    }


def metric_row(name, scope, observed, probability):
    binary = len(set(observed)) == 2
    return {"score":name,"scope":scope,"n":len(observed),"malignant":int(sum(observed)),
            "brier":float(brier_score_loss(observed,probability)),"nll":float(log_loss(observed,probability,labels=[0,1])),
            "auroc":float(roc_auc_score(observed,probability)) if binary else None,
            "auprc":float(average_precision_score(observed,probability)) if binary else None}


def risk_diagnostics(root, runs, truth):
    manifest = {row["id"]:row for row in load_json(root / "data" / "runtime.json")}
    labels = {r["id"]:r for r in truth["riskfit"]}
    cases = [c for c in real_cases(root,"riskfit") if c["p"] is not None]
    for tool in TOOLS:
        version = tool_version(root, tool)
        for case in cases:
            key = sha(str((manifest[case["id"]]["file_hash"],tool,version,None)).encode())
            path = root / "tool_cache" / f"{key}.json"
            if path.is_file():
                case["observations"][tool] = load_json(path)
    y = np.array([labels[c["id"]]["y"] for c in cases])
    groups = [labels[c["id"]]["cluster"] for c in cases]
    negative = np.array([c["base"] == 0 for c in cases])
    splits = list(StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(np.zeros((len(cases),1)),y,groups))
    prior = np.zeros(len(cases))
    for train,val in splits:
        assert not {groups[i] for i in train} & {groups[i] for i in val}
        prior[val] = y[train].mean()
    probability_stats = []
    metadata = {}

    def add_scopes(name, scores):
        probability_stats.append(metric_row(name,"riskfit_all",y,scores))
        probability_stats.append(metric_row(name,"riskfit_initial_negative",y[negative],scores[negative]))

    add_scopes("OOF_training_fold_prevalence",prior)
    add_scopes("frozen_base_p",np.array([c["p"] for c in cases]))
    complete = all(all(c["observations"].get(t,{}).get("status") == "ok" for t in TOOLS) for c in cases)
    for mask in MASKS if complete else [()]:
        x = np.array([features(c,mask) for c in cases])
        name = "+".join(mask) or "empty_mask"
        oof = np.empty(len(cases))
        for j,(train,val) in enumerate(splits,1):
            fit = head().fit(x[train],y[train])
            oof[val] = fit.predict_proba(x[val])[:,1]
            probability_stats.append(metric_row(name,f"riskfit_fold_{j}",y[val],oof[val]))
        add_scopes(name,oof)
        if not mask:
            names = ("base_logit","log1p_blur","overexposure","underexposure","aspect_ratio")
            fitted = head().fit(x,y)
            metadata["empty_mask_coefficients_standardized"] = dict(zip(names,fitted[-1].coef_[0].tolist()))
            metadata["empty_mask_quality_moments_riskfit"] = {
                k:{"mean":float(np.mean(v)),"std":float(np.std(v))} for k,v in zip(names,x.T)}
    test = {r["id"]:r["y"] for r in truth["internal_test"]}
    for p in POLICIES:
        pool = [c for c in runs[p]["cases"] if c["base"] == 0]
        probability_stats.append(metric_row(p,"historic_test_initial_negative",
                                            np.array([test[c["id"]] for c in pool]),
                                            np.array([c["risk"] for c in pool])))
    metadata.update(riskfit_shared_rows_all_masks=complete,group_disjoint_folds=len(splits),
                    riskfit_initial_negative=int(negative.sum()),riskfit_initial_negative_malignant=int(y[negative].sum()))
    return probability_stats,metadata


def observable_boundary(run):
    forbidden = {"y","diagnosis","diagnostic","biopsed","fitspatrick","skin_tone",
                 "patient","patient_id","source","path","filename","cache"}
    observations = {k for c in run["cases"] for o in c["observations"].values() for k in o}
    case_keys = set().union(*(c.keys() for c in run["cases"]))
    candidate = next(c for c in run["cases"] if c["base"] == 0 and c["observations"])
    marker = "__INJECTED_OFFLINE_TRUTH__"
    injected = candidate | {k:marker for k in forbidden}
    injected["observations"] = {action:v | {k:marker for k in forbidden}
                                for action,v in candidate["observations"].items()}
    permitted = context(injected,run,[])
    assert marker not in json.dumps(permitted)
    assert schema("runtime_context").is_valid(permitted)
    assert not forbidden & (observations | case_keys)
    audited = len(run["cases"])
    return {"sealed_case_count_audited":audited,"blacklisted_key_matches_in_frozen_cases_or_observations":0,
            "injected_sentinel_visible_in_schema_filtered_context":False,"legacy_context_accepts_schema":True,
            "first_phase_remote_real_requests":0}


def cold_warm_observation(root):
    """Measure a development case with an isolated tool cache."""
    root = root.resolve()
    case = next(c for c in real_cases(root,"policy_validation") if c["base"] == 0)
    records = []
    with tempfile.TemporaryDirectory(prefix="skinguard-g10-") as directory:
        temp = Path(directory)
        for name in ("data","models","weights"):
            (temp/name).symlink_to(root/name,target_is_directory=True)
        for tool in TOOLS:
            for stage in ("cold_first_in_process","warm_tool_cache"):
                begin = time.perf_counter()
                result = real_tool(temp,case,tool)
                records.append({"tool":tool,"stage":stage,"wall_seconds":time.perf_counter()-begin,
                                "receipt_seconds":result["seconds"],"cache_hit":result["cache_hit"],
                                "physical_forwards":result["physical_forwards"],"logical_forwards_at_reservation":1 if tool==SECOND else 3})
    return records


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--runtime",type=Path,default=Path(".runtime"))
    args.add_argument("--data-root",type=Path,default=Path("../Data"))
    args.add_argument("--out",type=Path,default=Path("phase2/audit"))
    ns = args.parse_args()
    out,root = ns.out,ns.runtime
    out.mkdir(parents=True,exist_ok=True)
    commits = {rev:subprocess.check_output(["git","rev-parse",rev],text=True).strip()
               for rev in ("422b4c8","32018ba","eae0a0b")}
    receipts = verify(root,Path("results"))
    assert receipts == load_json(Path("results/experiment_receipts.json")), "Phase 1 receipts differ from archived values"
    metadata,table,near,diagnoses,truth = image_audit(root,ns.data_root/"PAD-UFES-20/metadata.csv")
    runs = {p:run_file(root,p) for p in POLICIES}
    trace,paired = compare_cases(runs,truth["internal_test"],diagnoses)
    risk,diagnostics = risk_diagnostics(root,runs,truth)
    alternative = run_file(root,"B5",STABILITY)
    gain = gain_function(root)
    untouched = [c for c in alternative["cases"] if c["base"] == 0 and not c["observations"]]
    alternative_summary = {"logical_forwards":alternative["spent"],"scheduled_slot_count":alternative["cursor"],
                           "negatives_without_second":len(untouched),"unobserved_second_gain_nonpositive":sum(gain(c,SECOND)<=0 for c in untouched)}
    csv_write(out/"case_comparison.csv",trace)
    csv_write(out/"action_breakdown.csv",[line for p in POLICIES for line in summarize_actions(runs[p],p)] +
              list(summarize_actions(alternative,"B5_without_stability")))
    csv_write(out/"cold_warm_probe.csv",cold_warm_observation(root))
    csv_write(out/"risk_head_diagnostics.csv",risk)
    csv_write(out/"pad_metadata_audit.csv",table)
    csv_write(out/"near_duplicate_candidates.csv",near)
    write_json(out/"pad_metadata_audit.json",metadata)
    response = {"verified_commits":commits,"parent_lock_sha256":receipts["lock_sha256"],
                "verified_trajectories":receipts["count"],"matches_committed_receipts":True,
                "primary":paired,"risk_diagnostics":diagnostics,"B5_without_stability":alternative_summary,
                "observable_boundary":observable_boundary(runs["B5"])}
    write_json(out/"reproduction.json",response)
    print(json.dumps(response,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
