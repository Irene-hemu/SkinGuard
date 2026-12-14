"""Phase 10 Round 2 DDI multimodal benchmark: CaseRAG, Vision/VLM skin-tone estimation, FairCal, and selective routing."""
import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights, resnet50, vit_b_16

from skinguard.vlm_audit import (
    PROMPT_VER_BRIEF,
    PROMPT_VER_CASERAG,
    PROMPT_VER_SKINTONE,
    JsonlCache,
    _to_rgb,
    llm_old_discrete_score,
    peri_lesional_ita_stats,
    preprocess_image,
    softgate_alpha,
    vlm_anchored_skin_tone,
    vlm_caserag_logodds_score,
    vlm_grounded_brief,
    vlm_logodds_score,
)

PROJECT = Path(__file__).resolve().parents[1]
DDI_ROOT = Path(r"D:\大三上\医学统计与数据分析\project\ddi_data")
RUNTIME_DIR = PROJECT / ".runtime" / "phase10_vlm"
CACHE_PATH = RUNTIME_DIR / "cache.jsonl"
EMB_PATH = RUNTIME_DIR / "ddi_embeddings.npz"
OUT_DIR = PROJECT / "phase10"

EXCLUDE_IDS = {291, 292, 293, 297, 546}
TEST_QUOTA = {"12": {True: 7, False: 23}, "34": {True: 9, False: 21}, "56": {True: 7, False: 23}}
CAL_QUOTA = {"12": {True: 5, False: 10}, "34": {True: 5, False: 10}, "56": {True: 5, False: 10}}
SEED = 42
GROUPS = ("12", "34", "56")
CROP_BOX = (0.08, 0.08, 0.92, 0.92)


def load_clean_split():
    df = pd.read_csv(DDI_ROOT / "ddi_metadata.csv")
    clean = df[~df["DDI_ID"].isin(EXCLUDE_IDS)].sort_values("DDI_ID").reset_index(drop=True)
    assert len(clean) == 651
    clean["skin_str"] = clean["skin_tone"].astype(str)
    clean["y"] = clean["malignant"].astype(int)

    rng = np.random.default_rng(SEED)
    test_ids = set()
    for tone, counts in TEST_QUOTA.items():
        for mal, k in counts.items():
            pool = clean.loc[(clean["skin_str"] == tone) & (clean["malignant"] == mal), "DDI_ID"].to_numpy()
            picked = rng.choice(pool, size=k, replace=False)
            test_ids.update(int(x) for x in picked)
    clean["split"] = np.where(clean["DDI_ID"].isin(test_ids), "test", "train")
    assert int((clean["split"] == "test").sum()) == 90
    assert int((clean["split"] == "train").sum()) == 561

    cal_rng = np.random.default_rng(SEED)
    cal_ids = set()
    train_only = clean[clean["split"] == "train"]
    for tone, counts in CAL_QUOTA.items():
        for mal, k in counts.items():
            pool = train_only.loc[(train_only["skin_str"] == tone) & (train_only["malignant"] == mal), "DDI_ID"].to_numpy()
            picked = cal_rng.choice(pool, size=k, replace=False)
            cal_ids.update(int(x) for x in picked)
    clean["is_cal45"] = clean["DDI_ID"].isin(cal_ids)
    assert int(clean["is_cal45"].sum()) == 45
    return clean


def build_cv5_splits(clean_df, seed=SEED):
    """Build 5-fold stratified splits on y x skin_tone with strictly disjoint indices."""
    strata = [f"{int(y)}_{t}" for y, t in zip(clean_df["y"], clean_df["skin_str"])]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(skf.split(clean_df, strata))


def _tta_views(img):
    w, h = img.size
    box90 = (int(round(0.05 * w)), int(round(0.05 * h)), int(round(0.95 * w)), int(round(0.95 * h)))
    return [img, ImageOps.mirror(img), ImageOps.flip(img), img.crop(box90)]


def extract_or_load_embeddings(clean_df):
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    ddi_ids = clean_df["DDI_ID"].to_numpy(dtype=np.int64)
    if EMB_PATH.is_file():
        npz = np.load(EMB_PATH)
        if np.array_equal(npz["ddi_ids"], ddi_ids):
            return {k: npz[k] for k in npz.files}

    ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    res_model = resnet50(weights=None)
    res_model.load_state_dict(torch.load(ckpt_dir / "resnet50-11ad3fa6.pth", map_location="cpu", weights_only=True))
    res_model.eval().to(device)
    res_tf = ResNet50_Weights.IMAGENET1K_V2.transforms()

    vit_model = vit_b_16(weights=None)
    vit_model.load_state_dict(torch.load(ckpt_dir / "vit_b_16-c867db91.pth", map_location="cpu", weights_only=True))
    vit_model.eval().to(device)
    vit_tf = ViT_B_16_Weights.IMAGENET1K_V1.transforms()

    res_raw_list, res_tta_list = [], []
    vit_raw_list, vit_tta_list = [], []
    with torch.inference_mode():
        for _, row in clean_df.iterrows():
            with Image.open(DDI_ROOT / "Files_files" / row["DDI_file"]) as src:
                img = _to_rgb(src)
            views = _tta_views(img)

            xr = torch.stack([res_tf(v) for v in views]).to(device)
            fr = res_model.avgpool(
                res_model.layer4(res_model.layer3(res_model.layer2(res_model.layer1(
                    res_model.maxpool(res_model.relu(res_model.bn1(res_model.conv1(xr))))
                ))))
            ).flatten(1).cpu().numpy()
            res_raw_list.append(fr[0])
            res_tta_list.append(fr.mean(axis=0))

            xv = torch.stack([vit_tf(v) for v in views]).to(device)
            x = vit_model._process_input(xv)
            cls_tok = vit_model.class_token.expand(x.shape[0], -1, -1)
            fv = vit_model.encoder(torch.cat([cls_tok, x], dim=1))[:, 0].cpu().numpy()
            vit_raw_list.append(fv[0])
            vit_tta_list.append(fv.mean(axis=0))

    payload = {
        "ddi_ids": ddi_ids,
        "resnet_raw": np.stack(res_raw_list).astype(np.float32),
        "resnet_tta": np.stack(res_tta_list).astype(np.float32),
        "vit_raw": np.stack(vit_raw_list).astype(np.float32),
        "vit_tta": np.stack(vit_tta_list).astype(np.float32),
    }
    np.savez_compressed(EMB_PATH, **payload)
    return payload


def _balanced_weights(y_train, tone_train):
    cells = [f"{int(y)}_{t}" for y, t in zip(y_train, tone_train)]
    counts = Counter(cells)
    n_cells = len(counts)
    total = len(cells)
    w = np.array([total / (n_cells * counts[c]) for c in cells], dtype=np.float64)
    return w / w.mean()


def fit_vision_head(x_train, y_train, tone_train, x_test, *, balanced=False):
    weights = _balanced_weights(y_train, tone_train) if balanced else None
    strata = [f"{int(y)}_{t}" for y, t in zip(y_train, tone_train)]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(x_train, strata))

    c_grid = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.05, 0.1, 1.0)
    best_c, best_loss = 0.01, float("inf")
    oof_probs = np.zeros(len(y_train), dtype=np.float64)
    oof_logits = np.zeros(len(y_train), dtype=np.float64)

    for c in c_grid:
        cur_p = np.zeros(len(y_train), dtype=np.float64)
        cur_l = np.zeros(len(y_train), dtype=np.float64)
        losses = []
        for fit_idx, val_idx in folds:
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=SEED))
            kw = {"logisticregression__sample_weight": weights[fit_idx]} if weights is not None else {}
            pipe.fit(x_train[fit_idx], y_train[fit_idx], **kw)
            p_val = pipe.predict_proba(x_train[val_idx])[:, 1]
            cur_p[val_idx] = p_val
            cur_l[val_idx] = pipe.decision_function(x_train[val_idx])
            sw = weights[val_idx] if weights is not None else None
            losses.append(log_loss(y_train[val_idx], p_val, sample_weight=sw, labels=[0, 1]))
        mean_loss = float(np.mean(losses))
        if mean_loss < best_loss:
            best_loss, best_c = mean_loss, c
            oof_probs, oof_logits = cur_p, cur_l

    final_pipe = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=2000, random_state=SEED))
    kw = {"logisticregression__sample_weight": weights} if weights is not None else {}
    final_pipe.fit(x_train, y_train, **kw)
    test_probs = final_pipe.predict_proba(x_test)[:, 1]
    test_logits = final_pipe.decision_function(x_test)
    return oof_probs, oof_logits, test_probs, test_logits, best_c


def fit_stack_on_train(x_tr, y_tr, tone_tr, x_te, c_grid=(0.01, 0.05, 0.1, 0.5, 1.0)):
    strata = [f"{int(y)}_{t}" for y, t in zip(y_tr, tone_tr)]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(x_tr, strata))
    best_c, best_loss = c_grid[0], float("inf")
    oof_p = np.zeros(len(y_tr), dtype=np.float64)
    oof_l = np.zeros(len(y_tr), dtype=np.float64)
    for c in c_grid:
        cur_p = np.zeros(len(y_tr), dtype=np.float64)
        cur_l = np.zeros(len(y_tr), dtype=np.float64)
        losses = []
        for fit_idx, val_idx in folds:
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=SEED))
            pipe.fit(x_tr[fit_idx], y_tr[fit_idx])
            p_val = pipe.predict_proba(x_tr[val_idx])[:, 1]
            cur_p[val_idx] = p_val
            cur_l[val_idx] = pipe.decision_function(x_tr[val_idx])
            losses.append(log_loss(y_tr[val_idx], p_val, labels=[0, 1]))
        mean_loss = float(np.mean(losses))
        if mean_loss < best_loss:
            best_loss, best_c = mean_loss, c
            oof_p, oof_l = cur_p, cur_l

    final_pipe = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=2000, random_state=SEED))
    final_pipe.fit(x_tr, y_tr)
    te_p = final_pipe.predict_proba(x_te)[:, 1]
    te_l = final_pipe.decision_function(x_te)
    return oof_p, oof_l, te_p, te_l, best_c


def _l2_norm(arr):
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def combined_norm_vecs(emb, indices):
    vit_n = _l2_norm(emb["vit_tta"][indices].astype(np.float64))
    res_n = _l2_norm(emb["resnet_tta"][indices].astype(np.float64))
    return _l2_norm(np.concatenate([vit_n, res_n], axis=1))


def compute_knn_logits(tr_vecs, y_tr, te_vecs):
    # Train LOO
    sim_tr = tr_vecs @ tr_vecs.T
    np.fill_diagonal(sim_tr, -np.inf)
    knn_tr = np.zeros(len(y_tr), dtype=np.float64)
    for i in range(len(y_tr)):
        top4 = np.argsort(-sim_tr[i])[:4]
        w = np.exp(10.0 * sim_tr[i, top4])
        p = float(np.sum(w * y_tr[top4]) / np.sum(w))
        knn_tr[i] = float(logit(np.clip(p, 1e-4, 1.0 - 1e-4)))

    # Test vs train_561
    sim_te = te_vecs @ tr_vecs.T
    knn_te = np.zeros(len(te_vecs), dtype=np.float64)
    for i in range(len(te_vecs)):
        top4 = np.argsort(-sim_te[i])[:4]
        w = np.exp(10.0 * sim_te[i, top4])
        p = float(np.sum(w * y_tr[top4]) / np.sum(w))
        knn_te[i] = float(logit(np.clip(p, 1e-4, 1.0 - 1e-4)))
    return knn_tr, knn_te


def fit_vision_skin_tone_estimator(tr_vecs, tr_ita_deg, tone_tr, te_vecs, te_ita_deg):
    ita_tr = np.array([0.0 if v is None or np.isnan(v) else float(v) / 50.0 for v in tr_ita_deg], dtype=np.float64)[:, None]
    ita_te = np.array([0.0 if v is None or np.isnan(v) else float(v) / 50.0 for v in te_ita_deg], dtype=np.float64)[:, None]
    x_tr = np.concatenate([tr_vecs, ita_tr], axis=1)
    x_te = np.concatenate([te_vecs, ita_te], axis=1)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(x_tr, tone_tr))
    best_c, best_f1 = 0.05, -1.0
    oof_probs = None
    oof_preds = None
    for c in (0.005, 0.01, 0.05, 0.1, 0.5):
        cur_p = np.zeros((len(tone_tr), 3), dtype=np.float64)
        for fit_idx, val_idx in folds:
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=SEED))
            pipe.fit(x_tr[fit_idx], tone_tr[fit_idx])
            probs = pipe.predict_proba(x_tr[val_idx])
            col_map = [list(pipe.classes_).index(g) for g in GROUPS]
            cur_p[val_idx] = probs[:, col_map]
        cur_pred = np.array([GROUPS[i] for i in np.argmax(cur_p, axis=1)])
        mf1 = float(f1_score(tone_tr, cur_pred, labels=list(GROUPS), average="macro", zero_division=0))
        if mf1 > best_f1:
            best_f1, best_c = mf1, c
            oof_probs, oof_preds = cur_p, cur_pred

    final_pipe = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=2000, random_state=SEED))
    final_pipe.fit(x_tr, tone_tr)
    col_map = [list(final_pipe.classes_).index(g) for g in GROUPS]
    te_probs = final_pipe.predict_proba(x_te)[:, col_map]
    te_preds = np.array([GROUPS[i] for i in np.argmax(te_probs, axis=1)])
    return oof_preds, oof_probs, te_preds, te_probs, best_c, best_f1


def select_train_anchors(train_df, tr_vecs):
    anchors = []
    for g in GROUPS:
        mask_all = (train_df["skin_str"] == g).to_numpy()
        centroid = _l2_norm(tr_vecs[mask_all].mean(axis=0, keepdims=True))[0]
        mask_agree = mask_all & (train_df["auto_ita"] == g).to_numpy()
        pool_idx = np.where(mask_agree if mask_agree.any() else mask_all)[0]
        best_pos = pool_idx[int(np.argmax(tr_vecs[pool_idx] @ centroid))]
        row = train_df.iloc[best_pos]
        b64, sha = preprocess_image(DDI_ROOT / "Files_files" / row["DDI_file"], max_side=384, jpeg_quality=90)
        anchors.append({"skin_tone": g, "ddi_id": int(row["DDI_ID"]), "b64": b64, "sha": sha})
    return anchors


def retrieve_refs(query_id, query_vec, query_est_tone, train_df, tr_vecs, mode, ref_encoded):
    sims = tr_vecs @ query_vec
    not_self = (train_df["DDI_ID"].to_numpy() != query_id)

    if mode == "top4":
        cand = np.where(not_self)[0]
        picked = cand[np.argsort(-sims[cand])[:4]].tolist()
    elif mode == "contrastive_2m2b":
        mal_mask = not_self & (train_df["y"].to_numpy() == 1)
        ben_mask = not_self & (train_df["y"].to_numpy() == 0)
        m_cand = np.where(mal_mask)[0]
        b_cand = np.where(ben_mask)[0]
        m_top = m_cand[np.argsort(-sims[m_cand])[:2]].tolist()
        b_top = b_cand[np.argsort(-sims[b_cand])[:2]].tolist()
        picked = []
        for i in range(2):
            if i < len(m_top):
                picked.append(m_top[i])
            if i < len(b_top):
                picked.append(b_top[i])
    elif mode == "same_tone_2plus2":
        same = not_self & (train_df["skin_str"].to_numpy() == query_est_tone)
        m_same = np.where(same & (train_df["y"].to_numpy() == 1))[0]
        b_same = np.where(same & (train_df["y"].to_numpy() == 0))[0]
        picked = []
        if len(m_same):
            picked.append(int(m_same[np.argmax(sims[m_same])]))
        if len(b_same):
            picked.append(int(b_same[np.argmax(sims[b_same])]))
        used_ids = {int(train_df.iloc[p]["DDI_ID"]) for p in picked} | {query_id}
        rem = [i for i in np.argsort(-sims) if int(train_df.iloc[i]["DDI_ID"]) not in used_ids]
        picked.extend(rem[: 4 - len(picked)])
    else:
        raise ValueError(f"Unknown rag-mode: {mode}")

    refs = []
    for idx in picked:
        row = train_df.iloc[idx]
        did = int(row["DDI_ID"])
        b64, sha = ref_encoded[did]
        refs.append({
            "ddi_id": did,
            "b64": b64,
            "sha": sha,
            "cosine_sim": float(sims[idx]),
            "malignant": bool(row["malignant"]),
            "disease": str(row["disease"]),
            "skin_tone": str(row["skin_str"]),
        })
    assert query_id not in [r["ddi_id"] for r in refs]
    return refs


def _call_with_backoff(fn, *args, sleep_s=1.5, **kwargs):
    for attempt in range(10):
        try:
            out = fn(*args, **kwargs)
            time.sleep(sleep_s)
            return out
        except (httpx.HTTPStatusError, httpx.TimeoutException, httpx.ConnectError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", 0)
            if isinstance(exc, httpx.HTTPStatusError) and status not in (429, 500, 502, 503, 504):
                raise
            if attempt >= 9:
                raise
            retry_after = 0.0
            resp = getattr(exc, "response", None)
            if resp is not None and "retry-after" in resp.headers:
                try:
                    retry_after = float(resp.headers["retry-after"])
                except ValueError:
                    retry_after = 0.0
            wait_s = max(retry_after, min(60.0, 15.0 * (attempt + 1)))
            print(f"  [throttle] {type(exc).__name__}({status}), sleeping {wait_s:.1f}s (attempt {attempt + 1}/10)...")
            time.sleep(wait_s)


def _cached_call(cache, kind, sha_key, ver_key, fn, *args, sleep_s=1.5, **kwargs):
    if cache.get(kind, sha_key, ver_key) is not None:
        return fn(*args, **kwargs)
    return _call_with_backoff(fn, *args, sleep_s=sleep_s, **kwargs)


def compute_auto_ita_audit(clean_df):
    ita_cache_path = RUNTIME_DIR / "auto_ita_651.csv"
    if ita_cache_path.is_file():
        ita_df = pd.read_csv(ita_cache_path, dtype={"true": str, "pred": str})
        if len(ita_df) == len(clean_df):
            rows_cached = True
        else:
            rows_cached = False
    else:
        rows_cached = False

    if not rows_cached:
        rows = []
        for _, row in clean_df.iterrows():
            st = peri_lesional_ita_stats(DDI_ROOT / "Files_files" / row["DDI_file"])
            rows.append({
                "ddi_id": int(row["DDI_ID"]),
                "split": row["split"],
                "true": row["skin_str"],
                "pred": st["group"],
                "ita_deg": st["ita_deg"],
                "valid_frac": st["valid_frac"],
            })
        ita_df = pd.DataFrame(rows)
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        ita_df.to_csv(ita_cache_path, index=False)

    def _summarize(sub):
        reliable = sub[sub["pred"] != "unreliable"]
        labels = list(GROUPS)
        acc_rel = float(accuracy_score(reliable["true"], reliable["pred"])) if len(reliable) else 0.0
        acc_all = float((sub["true"] == sub["pred"]).mean())
        f1_rel = float(f1_score(reliable["true"], reliable["pred"], labels=labels, average="macro", zero_division=0)) if len(reliable) else 0.0
        cm_labels = ["12", "34", "56", "unreliable"]
        cm = confusion_matrix(sub["true"], sub["pred"], labels=cm_labels).tolist()
        return {
            "n": int(len(sub)),
            "unreliable_count": int((sub["pred"] == "unreliable").sum()),
            "unreliable_rate": float((sub["pred"] == "unreliable").mean()),
            "accuracy_all": acc_all,
            "accuracy_reliable": acc_rel,
            "macro_f1_reliable": f1_rel,
            "confusion_labels": cm_labels,
            "confusion_matrix_rows_true_cols_pred": cm,
        }

    audit = {
        "all_651": _summarize(ita_df),
        "test_90": _summarize(ita_df[ita_df["split"] == "test"]),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "auto_ita_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return ita_df, audit


def group_aurocs(y_true, scores, strata_vals):
    out = {"overall": float(roc_auc_score(y_true, scores))}
    for g in GROUPS:
        m = strata_vals == g
        if m.sum() > 0 and 0 < y_true[m].sum() < m.sum():
            out[g] = float(roc_auc_score(y_true[m], scores[m]))
        else:
            out[g] = None
    return out


def fit_cal45_fusion(l_num_cal, s_vlm_cal, y_cal, tone_cal, fixed_blend_w=None):
    x_cal = np.column_stack([l_num_cal, s_vlm_cal])
    strata = [f"{int(y)}_{t}" for y, t in zip(y_cal, tone_cal)]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(x_cal, strata))

    # 1. Cal-45 LogisticRegression OOF & final fit
    best_c, best_loss = 0.25, float("inf")
    oof_lr_p = np.zeros(len(y_cal), dtype=np.float64)
    oof_lr_l = np.zeros(len(y_cal), dtype=np.float64)
    for c in (0.05, 0.1, 0.25, 0.5, 1.0):
        cur_p = np.zeros(len(y_cal), dtype=np.float64)
        cur_l = np.zeros(len(y_cal), dtype=np.float64)
        losses = []
        for fit_idx, val_idx in folds:
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=SEED))
            pipe.fit(x_cal[fit_idx], y_cal[fit_idx])
            p_val = pipe.predict_proba(x_cal[val_idx])[:, 1]
            cur_p[val_idx] = p_val
            cur_l[val_idx] = pipe.decision_function(x_cal[val_idx])
            losses.append(log_loss(y_cal[val_idx], p_val, labels=[0, 1]))
        ml = float(np.mean(losses))
        if ml < best_loss:
            best_loss, best_c = ml, c
            oof_lr_p, oof_lr_l = cur_p, cur_l

    final_lr = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=2000, random_state=SEED))
    final_lr.fit(x_cal, y_cal)
    scaler = final_lr.named_steps["standardscaler"]
    lr = final_lr.named_steps["logisticregression"]
    coef_raw = lr.coef_[0]
    neg_weight_clipped = bool(coef_raw[1] <= 0 or coef_raw[0] <= 0)

    # 2. Positive standardized blend z_num + w * z_vlm
    w_grid = (fixed_blend_w,) if fixed_blend_w is not None else (0.15, 0.25, 0.35, 0.50, 0.75)
    best_w, best_w_loss = w_grid[0], float("inf")
    oof_blend_p = np.zeros(len(y_cal), dtype=np.float64)
    oof_blend_l = np.zeros(len(y_cal), dtype=np.float64)
    for w in w_grid:
        cur_p = np.zeros(len(y_cal), dtype=np.float64)
        cur_l = np.zeros(len(y_cal), dtype=np.float64)
        losses = []
        for fit_idx, val_idx in folds:
            mu_n, sd_n = float(l_num_cal[fit_idx].mean()), max(1e-6, float(l_num_cal[fit_idx].std()))
            mu_v, sd_v = float(s_vlm_cal[fit_idx].mean()), max(1e-6, float(s_vlm_cal[fit_idx].std()))
            z_tr = ((l_num_cal[fit_idx] - mu_n) / sd_n + w * (s_vlm_cal[fit_idx] - mu_v) / sd_v)[:, None]
            z_va = ((l_num_cal[val_idx] - mu_n) / sd_n + w * (s_vlm_cal[val_idx] - mu_v) / sd_v)[:, None]
            cal_clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(z_tr, y_cal[fit_idx])
            p_val = cal_clf.predict_proba(z_va)[:, 1]
            cur_p[val_idx] = p_val
            cur_l[val_idx] = cal_clf.decision_function(z_va)
            losses.append(log_loss(y_cal[val_idx], p_val, labels=[0, 1]))
        ml = float(np.mean(losses))
        if ml < best_w_loss:
            best_w_loss, best_w = ml, w
            oof_blend_p, oof_blend_l = cur_p, cur_l

    mu_n_all, sd_n_all = float(l_num_cal.mean()), max(1e-6, float(l_num_cal.std()))
    mu_v_all, sd_v_all = float(s_vlm_cal.mean()), max(1e-6, float(s_vlm_cal.std()))
    z_all = ((l_num_cal - mu_n_all) / sd_n_all + best_w * (s_vlm_cal - mu_v_all) / sd_v_all)[:, None]
    blend_clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(z_all, y_cal)

    def predict_lr(l_num, s_vlm):
        x = np.column_stack([l_num, s_vlm])
        if not neg_weight_clipped:
            return final_lr.predict_proba(x)[:, 1], final_lr.decision_function(x)
        # Fallback to positive standardized blend when LogisticRegression learns a negative weight
        return predict_blend(l_num, s_vlm)

    def predict_blend(l_num, s_vlm):
        z = ((l_num - mu_n_all) / sd_n_all + best_w * (s_vlm - mu_v_all) / sd_v_all)[:, None]
        return blend_clf.predict_proba(z)[:, 1], blend_clf.decision_function(z)

    # Effective linear coefficients in raw (l_num, s_vlm) space for FairCal EB prior propagation
    if not neg_weight_clipped:
        eff_a = float(coef_raw[0] / max(1e-6, scaler.scale_[0]))
        eff_b = float(coef_raw[1] / max(1e-6, scaler.scale_[1]))
    else:
        slope = float(blend_clf.coef_[0][0])
        eff_a = float(slope / sd_n_all)
        eff_b = float(slope * best_w / sd_v_all)

    return {
        "best_c": best_c,
        "oof_lr_p": oof_lr_p,
        "oof_lr_l": oof_lr_l,
        "oof_lr_logloss": best_loss,
        "coef_std": [float(coef_raw[0]), float(coef_raw[1])],
        "neg_weight_clipped": neg_weight_clipped,
        "best_blend_w": float(best_w),
        "oof_blend_p": oof_blend_p,
        "oof_blend_l": oof_blend_l,
        "oof_blend_logloss": best_w_loss,
        "eff_a": eff_a,
        "eff_b": eff_b,
        "predict_lr": predict_lr,
        "predict_blend": predict_blend,
    }


def fit_softgate_pdark(l_num_cal, s_vlm_cal, p_dark_cal, y_cal, tone_cal):
    """Fit continuous monotonic soft-gate alpha(p_dark) = clip(a0 + gamma * p_dark, 0.05, 0.90) on cal-45 OOF."""
    strata = [f"{int(y)}_{t}" for y, t in zip(y_cal, tone_cal)]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(l_num_cal[:, None], strata))

    best_a0, best_gamma, best_loss = 0.35, 0.25, float("inf")
    oof_p = np.zeros(len(y_cal), dtype=np.float64)
    oof_l = np.zeros(len(y_cal), dtype=np.float64)

    for a0 in (0.25, 0.35, 0.45, 0.50):
        for gamma in (0.0, 0.15, 0.25, 0.35, 0.45):
            cur_p = np.zeros(len(y_cal), dtype=np.float64)
            cur_l = np.zeros(len(y_cal), dtype=np.float64)
            losses = []
            for fit_idx, val_idx in folds:
                mu_n = float(l_num_cal[fit_idx].mean())
                sd_n = max(1e-6, float(l_num_cal[fit_idx].std()))
                mu_v = float(s_vlm_cal[fit_idx].mean())
                sd_v = max(1e-6, float(s_vlm_cal[fit_idx].std()))
                z_n_tr = (l_num_cal[fit_idx] - mu_n) / sd_n
                z_v_tr = (s_vlm_cal[fit_idx] - mu_v) / sd_v
                a_tr = softgate_alpha(p_dark_cal[fit_idx], a0, gamma)
                s_tr = ((1.0 - a_tr) * z_n_tr + a_tr * z_v_tr)[:, None]

                z_n_va = (l_num_cal[val_idx] - mu_n) / sd_n
                z_v_va = (s_vlm_cal[val_idx] - mu_v) / sd_v
                a_va = softgate_alpha(p_dark_cal[val_idx], a0, gamma)
                s_va = ((1.0 - a_va) * z_n_va + a_va * z_v_va)[:, None]

                clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(s_tr, y_cal[fit_idx])
                p_val = clf.predict_proba(s_va)[:, 1]
                cur_p[val_idx] = p_val
                cur_l[val_idx] = clf.decision_function(s_va)
                losses.append(log_loss(y_cal[val_idx], p_val, labels=[0, 1]))
            ml = float(np.mean(losses))
            if ml < best_loss:
                best_loss, best_a0, best_gamma = ml, a0, gamma
                oof_p, oof_l = cur_p, cur_l

    mu_n_all = float(l_num_cal.mean())
    sd_n_all = max(1e-6, float(l_num_cal.std()))
    mu_v_all = float(s_vlm_cal.mean())
    sd_v_all = max(1e-6, float(s_vlm_cal.std()))
    a_all = softgate_alpha(p_dark_cal, best_a0, best_gamma)
    s_all = ((1.0 - a_all) * ((l_num_cal - mu_n_all) / sd_n_all) + a_all * ((s_vlm_cal - mu_v_all) / sd_v_all))[:, None]
    cal_clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(s_all, y_cal)
    cal_slope = float(cal_clf.coef_[0][0])

    def predict(l_num, s_vlm, p_dark):
        alphas = softgate_alpha(p_dark, best_a0, best_gamma)
        s_raw = ((1.0 - alphas) * ((l_num - mu_n_all) / sd_n_all) + alphas * ((s_vlm - mu_v_all) / sd_v_all))[:, None]
        return cal_clf.predict_proba(s_raw)[:, 1], cal_clf.decision_function(s_raw), alphas

    return {
        "best_a0": float(best_a0),
        "best_gamma": float(best_gamma),
        "oof_logloss": float(best_loss),
        "oof_p": oof_p,
        "oof_l": oof_l,
        "sd_num": sd_n_all,
        "sd_vlm": sd_v_all,
        "cal_slope": cal_slope,
        "predict": predict,
    }


def _round_aurocs(d):
    return {k: (round(v, 4) if v is not None else None) for k, v in d.items()}


def build_tool_capability_profile(y_tr, tone_tr, tr_scores, y_cal, tone_cal, cal_scores):
    """Offline capability profile across skin tones from train_561 OOF and cal-45 only."""
    return {
        "train561_oof_auroc": {name: _round_aurocs(group_aurocs(y_tr, sc, tone_tr)) for name, sc in tr_scores.items()},
        "cal45_auroc": {name: _round_aurocs(group_aurocs(y_cal, sc, tone_cal)) for name, sc in cal_scores.items()},
    }


def compute_faircal_offsets(scores, y_true, est_tones, quantile=0.80):
    ben = y_true == 0
    global_tau = float(np.quantile(scores[ben], quantile))
    taus, deltas, n_ben = {}, {}, {}
    for g in GROUPS:
        m = ben & (est_tones == g)
        n_ben[g] = int(m.sum())
        tau_g = float(np.quantile(scores[m], quantile)) if m.any() else global_tau
        taus[g] = tau_g
        deltas[g] = tau_g - global_tau
    return {"global_tau": global_tau, "taus": taus, "deltas": deltas, "n_ben": n_ben}


def apply_faircal(logits_arr, est_tones, deltas):
    shifted = np.array([float(l) - deltas[g] for l, g in zip(logits_arr, est_tones)], dtype=np.float64)
    return shifted, expit(shifted)


def find_spec80_operating_point(y_true, scores):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=np.float64)
    candidates = list(sorted(set(scores), reverse=True))
    candidates.insert(0, float(np.max(scores)) + 1e-6)
    best = None
    for thr in candidates:
        pred = (scores >= thr).astype(int)
        tn = int(((y_true == 0) & (pred == 0)).sum())
        fp = int(((y_true == 0) & (pred == 1)).sum())
        tp = int(((y_true == 1) & (pred == 1)).sum())
        fn = int(((y_true == 1) & (pred == 0)).sum())
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        if spec >= 0.80:
            key = (sens, spec, thr)
            if best is None or key > best[0]:
                f1 = f1_score(y_true, pred, zero_division=0)
                best = (key, {"threshold": float(thr), "sens": float(sens), "spec": float(spec), "f1": float(f1)})
    return best[1]


def evaluate_arms(test_df, arms_data, common_neg_mask):
    y_true = test_df["y"].to_numpy()
    ddi_ids = test_df["DDI_ID"].to_numpy()
    neg_indices = np.where(common_neg_mask)[0]
    n_neg = len(neg_indices)
    initial_fn = int(y_true[neg_indices].sum())
    k_audit = int(math.ceil(0.20 * n_neg))

    summary_rows = []
    breakdown_rows = []

    for arm_name, cfg in arms_data.items():
        scores = np.asarray(cfg["rank_score"], dtype=np.float64)
        probs = np.asarray(cfg["prob"], dtype=np.float64)
        auroc = float(roc_auc_score(y_true, scores))
        auprc = float(average_precision_score(y_true, scores))
        brier = float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0)))
        op = find_spec80_operating_point(y_true, scores)

        tie_counts = Counter(scores.tolist())
        unique_vals = len(tie_counts)
        max_tie = tie_counts.most_common(1)[0][1]

        ranked_neg = sorted(neg_indices, key=lambda i: (-float(scores[i]), int(ddi_ids[i])))
        picked_k = ranked_neg[:k_audit]
        captured_fn = int(y_true[picked_k].sum())
        fn_capture = captured_fn / initial_fn if initial_fn else 0.0

        summary_rows.append({
            "arm": arm_name,
            "n": len(y_true),
            "malignant": int(y_true.sum()),
            "auroc": round(auroc, 4),
            "auprc": round(auprc, 4),
            "brier": round(brier, 4),
            "sens_at_spec80": round(op["sens"], 4),
            "spec_at_op": round(op["spec"], 4),
            "f1_at_spec80": round(op["f1"], 4),
            "thresh_spec80": round(op["threshold"], 6),
            "unique_values": unique_vals,
            "max_tie_count": max_tie,
            "censored_rate": round(float(cfg.get("censored_rate", 0.0)), 4),
            "abstain_rate": round(float(cfg.get("abstain_rate", 0.0)), 4),
            "api_calls": int(cfg.get("api_calls", 0)),
            "initial_neg": n_neg,
            "initial_fn": initial_fn,
            "k_audit": k_audit,
            "captured_fn": captured_fn,
            "fn_capture_at_k": round(fn_capture, 4),
        })

        for strata_col, strata_name in (("skin_str", "skin_tone"), ("est_skin_tone", "est_skin_tone"), ("auto_ita", "auto_ITA")):
            strata_vals = test_df[strata_col].to_numpy()
            group_sens, group_auroc, group_n, group_mal = {}, {}, {}, {}
            for g in GROUPS:
                m = strata_vals == g
                group_n[g] = int(m.sum())
                group_mal[g] = int(y_true[m].sum())
                if group_mal[g] > 0 and group_mal[g] < group_n[g]:
                    group_auroc[g] = float(roc_auc_score(y_true[m], scores[m]))
                else:
                    group_auroc[g] = None
                if group_mal[g] > 0:
                    group_sens[g] = float((scores[m & (y_true == 1)] >= op["threshold"]).mean())
                else:
                    group_sens[g] = None

            valid_sens = [v for v in group_sens.values() if v is not None]
            worst_sens = min(valid_sens) if valid_sens else None
            gap_mm = (max(valid_sens) - min(valid_sens)) if valid_sens else None
            gap_56_12 = (
                (group_sens["56"] - group_sens["12"])
                if group_sens["56"] is not None and group_sens["12"] is not None
                else None
            )
            for g in GROUPS:
                breakdown_rows.append({
                    "arm": arm_name,
                    "strata_by": strata_name,
                    "group": g,
                    "n": group_n[g],
                    "malignant": group_mal[g],
                    "auroc": round(group_auroc[g], 4) if group_auroc[g] is not None else "",
                    "sens_at_spec80": round(group_sens[g], 4) if group_sens[g] is not None else "",
                    "worst_group_sens": round(worst_sens, 4) if worst_sens is not None else "",
                    "max_min_gap": round(gap_mm, 4) if gap_mm is not None else "",
                    "gap_56_minus_12": round(gap_56_12, 4) if gap_56_12 is not None else "",
                })

    return pd.DataFrame(summary_rows), pd.DataFrame(breakdown_rows)


def paired_bootstrap_delta(y_true, score_a, score_b, n_boot=2000):
    rng = np.random.default_rng(SEED)
    y_true = np.asarray(y_true, dtype=int)
    score_a = np.asarray(score_a, dtype=np.float64)
    score_b = np.asarray(score_b, dtype=np.float64)
    deltas_auc, deltas_ap = [], []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        deltas_auc.append(float(roc_auc_score(yb, score_a[idx]) - roc_auc_score(yb, score_b[idx])))
        deltas_ap.append(float(average_precision_score(yb, score_a[idx]) - average_precision_score(yb, score_b[idx])))
    da = np.array(deltas_auc)
    dp = np.array(deltas_ap)
    return {
        "n_valid_boot": int(len(da)),
        "auroc_delta_obs": round(float(roc_auc_score(y_true, score_a) - roc_auc_score(y_true, score_b)), 4),
        "auroc_delta_ci95": [round(float(np.quantile(da, 0.025)), 4), round(float(np.quantile(da, 0.975)), 4)],
        "auroc_win_rate": round(float((da > 0).mean()), 4),
        "auprc_delta_obs": round(float(average_precision_score(y_true, score_a) - average_precision_score(y_true, score_b)), 4),
        "auprc_delta_ci95": [round(float(np.quantile(dp, 0.025)), 4), round(float(np.quantile(dp, 0.975)), 4)],
        "auprc_win_rate": round(float((dp > 0).mean()), 4),
    }


def generate_top_k_briefs(train_df, tr_vecs, test_df, te_vecs, arms_data, cache, *, tool_cap_profile, p_dark_te, alpha_sg_te, ranking_arm, k=18):
    sim_matrix = te_vecs @ tr_vecs.T
    fusion_scores = arms_data[ranking_arm]["rank_score"]
    order = np.argsort(-fusion_scores)[:k]

    samples = []
    for rank, pos in enumerate(order, 1):
        row = test_df.iloc[pos]
        sims = sim_matrix[pos]
        top3_idx = np.argsort(-sims)[:3]
        similar_cases = [
            {
                "ddi_id": int(train_df.iloc[j]["DDI_ID"]),
                "cosine_sim": round(float(sims[j]), 4),
                "malignant": bool(train_df.iloc[j]["malignant"]),
                "disease": str(train_df.iloc[j]["disease"]),
                "skin_tone": int(train_df.iloc[j]["skin_tone"]),
            }
            for j in top3_idx
        ]
        numeric_info = {
            "resnet_tta_bal": round(float(arms_data["ResNet50_TTA_Bal"]["prob"][pos]), 4),
            "vit_tta_bal": round(float(arms_data["ViT_TTA_Bal"]["prob"][pos]), 4),
            "numeric_stack": round(float(arms_data["Numeric_Stack"]["prob"][pos]), 4),
            "s_vlm_zeroshot_crop": round(float(arms_data["VLM_ZeroShot_Crop"]["rank_score"][pos]), 4),
            "s_vlm_caserag": round(float(arms_data["VLM_CaseRAG"]["rank_score"][pos]), 4),
            "fusion_num_vlm_faircal": round(float(arms_data["Fusion_Num_VLM_FairCal"]["prob"][pos]), 4),
            "fusion_softgate_pdark_faircal": round(float(arms_data["Fusion_SoftGate_pDark_FairCal"]["prob"][pos]), 4),
        }
        case_tool_profile = {
            "ranking_arm": ranking_arm,
            "p_dark": round(float(p_dark_te[pos]), 4),
            "alpha_vlm": round(float(alpha_sg_te[pos]), 4),
            "offline_capability_summary": tool_cap_profile,
        }
        b64, sha = preprocess_image(DDI_ROOT / "Files_files" / row["DDI_file"], max_side=512)
        brief = _cached_call(
            cache, "grounded_brief", f"{int(row['DDI_ID'])}:{sha}", PROMPT_VER_BRIEF,
            vlm_grounded_brief, int(row["DDI_ID"]), b64, sha, numeric_info,
            str(row["est_skin_tone"]), similar_cases, cache, tool_profile=case_tool_profile,
        )
        samples.append({
            "rank": rank,
            "ranking_arm": ranking_arm,
            "ddi_id": int(row["DDI_ID"]),
            "ddi_file": str(row["DDI_file"]),
            "true_malignant": bool(row["malignant"]),
            "true_skin_tone": int(row["skin_tone"]),
            "est_skin_tone": str(row["est_skin_tone"]),
            "p_dark": round(float(p_dark_te[pos]), 4),
            "alpha_vlm": round(float(alpha_sg_te[pos]), 4),
            "disease": str(row["disease"]),
            "auto_ita_group": str(row["auto_ita"]),
            "numeric_info": numeric_info,
            "similar_cases": similar_cases,
            "brief": brief,
        })
    (OUT_DIR / "top_k_audit_samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
    return samples


def plot_comparison(
    summary_df,
    breakdown_df,
    *,
    arms_order=None,
    key_arms=None,
    title_left="DDI 90 例盲测：各方案 AUROC / AUPRC 对比",
    out_path=None,
):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    if arms_order is None:
        arms_order = [
            "ResNet50_Raw_P0",
            "ViT_Raw_P0",
            "Numeric_Stack",
            "Numeric_Stack_FairCal",
            "Numeric_Stack_kNN",
            "LLM_Old_Discrete",
            "VLM_ZeroShot_Crop",
            "VLM_CaseRAG",
            "Fusion_Num_VLM",
            "Fusion_Num_VLM_FairCal",
            "Fusion_SoftGate_pDark",
            "Fusion_SoftGate_pDark_FairCal",
            "Selective_VLM_UncertainOrDark",
        ]
    if key_arms is None:
        key_arms = [
            "ViT_Raw_P0",
            "Numeric_Stack",
            "Numeric_Stack_FairCal",
            "VLM_ZeroShot_Crop",
            "VLM_CaseRAG",
            "Fusion_Num_VLM_FairCal",
            "Fusion_SoftGate_pDark",
            "Fusion_SoftGate_pDark_FairCal",
            "Selective_VLM_UncertainOrDark",
        ]
    short_labels = {
        "ResNet50_Raw_P0": "ResNet\nRaw",
        "ViT_Raw_P0": "ViT\nRaw",
        "ResNet50_TTA_Bal": "ResNet\nTTA+Bal",
        "ViT_TTA_Bal": "ViT\nTTA+Bal",
        "Numeric_Stack": "Num\nStack",
        "Numeric_Stack_FairCal": "NumStack\nFairCal",
        "Numeric_Stack_kNN": "NumStack\n+kNN",
        "LLM_Old_Discrete": "Old LLM\nDiscrete",
        "VLM_ZeroShot_Crop": "VLM\nZeroShot",
        "VLM_CaseRAG": "VLM\nCaseRAG",
        "Fusion_Num_VLM": "Fusion\nNum+RAG",
        "Fusion_Num_VLM_FairCal": "Fusion\nFairCal",
        "Fusion_SoftGate_pDark": "SoftGate\npDark",
        "Fusion_SoftGate_pDark_FairCal": "SoftGate\nFairCal",
        "Selective_VLM_UncertainOrDark": "Selective\nUnc/Dark",
    }

    sub = summary_df.set_index("arm").loc[arms_order].reset_index()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20.5, 7.2), gridspec_kw={"width_ratios": [1.35, 1.05]})
    fig.patch.set_facecolor("white")

    x = np.arange(len(sub))
    w = 0.36
    ax1.bar(x - w / 2, sub["auroc"], width=w, label="AUROC", color="#2B5B84")
    ax1.bar(x + w / 2, sub["auprc"], width=w, label="AUPRC (AP)", color="#E07A5F")
    ax1.set_xticks(x)
    ax1.set_xticklabels([short_labels[a] for a in sub["arm"]], fontsize=7.8)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("分数 (Score)", fontsize=10)
    ax1.set_title(title_left, fontsize=11.5, fontweight="bold", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=False, fontsize=9)

    for i, row in sub.iterrows():
        ax1.text(i - w / 2, row["auroc"] + 0.014, f"{row['auroc']:.2f}", ha="center", va="bottom", fontsize=6.8, color="#1D3F5E")
        ax1.text(i + w / 2, row["auprc"] + 0.014, f"{row['auprc']:.2f}", ha="center", va="bottom", fontsize=6.8, color="#9C4630")
        if row["max_tie_count"] > 1:
            top_y = max(row["auroc"], row["auprc"]) + 0.078
            ax1.text(i, min(0.99, top_y), f"同分={int(row['max_tie_count'])}", ha="center", va="bottom",
                     fontsize=7.0, fontweight="bold", color="#B22222",
                     bbox=dict(boxstyle="round,pad=0.18", fc="#FFF0F0", ec="#E09090", lw=0.7))

    bd = breakdown_df[(breakdown_df["strata_by"] == "skin_tone") & (breakdown_df["arm"].isin(key_arms))].copy()
    x2 = np.arange(len(key_arms))
    w2 = 0.24
    colors = {"12": "#74A9CF", "34": "#2B8CBE", "56": "#045A8D"}
    labels_g = {"12": "FST I–II", "34": "FST III–IV", "56": "FST V–VI"}

    for idx_g, g in enumerate(GROUPS):
        vals = [float(bd.loc[(bd["arm"] == a) & (bd["group"] == g), "sens_at_spec80"].values[0]) for a in key_arms]
        bars = ax2.bar(x2 + (idx_g - 1) * w2, vals, width=w2, label=labels_g[g], color=colors[g])
        for bx, val in zip(bars, vals):
            ax2.text(bx.get_x() + bx.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=6.6)

    for idx_a, a in enumerate(key_arms):
        gap = float(bd.loc[(bd["arm"] == a) & (bd["group"] == "12"), "max_min_gap"].values[0])
        max_v = max(float(bd.loc[(bd["arm"] == a) & (bd["group"] == g), "sens_at_spec80"].values[0]) for g in GROUPS)
        ax2.text(idx_a, min(1.06, max_v + 0.08), f"Gap={gap:.2f}", ha="center", va="bottom",
                 fontsize=7.0, color="#333333",
                 bbox=dict(boxstyle="round,pad=0.16", fc="#F7F7F7", ec="#CCCCCC", lw=0.6))

    ax2.set_xticks(x2)
    ax2.set_xticklabels([short_labels[a] for a in key_arms], fontsize=7.8)
    ax2.set_ylim(0.0, 1.18)
    ax2.set_ylabel("Sens@Spec≥80% (全局阈值)", fontsize=10)
    ax2.set_title("按真实 Fitzpatrick 肤色分层的敏感度与组间差距", fontsize=11.5, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", ncol=3, frameon=False, fontsize=8.5)

    plt.tight_layout(pad=1.6)
    fig.savefig(out_path or (OUT_DIR / "ddi_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_softgate_curve(sg_cal, test_df, p_dark_te, alpha_sg_te, breakdown_df):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16.5, 6.8))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.0], hspace=0.40, wspace=0.25)
    ax_l = fig.add_subplot(gs[:, 0])
    ax_rt = fig.add_subplot(gs[0, 1])
    ax_rb = fig.add_subplot(gs[1, 1])

    # Left: alpha(p_dark) curve + test-90 p_dark scatter by true skin_tone
    grid = np.linspace(0.0, 1.0, 200)
    curve = softgate_alpha(grid, sg_cal["best_a0"], sg_cal["best_gamma"])
    ax_l.axvspan(0.0, 0.25, color="#EAF3FA", alpha=0.7, label="浅中肤色主导区 (p_dark < 0.25)")
    ax_l.axvspan(0.55, 1.0, color="#FDF0EC", alpha=0.7, label="深肤色增强区 (p_dark > 0.55)")
    ax_l.plot(grid, curve, color="#1D3F5E", lw=2.5,
              label=f"α(p_dark) = clip({sg_cal['best_a0']:.2f} + {sg_cal['best_gamma']:.2f}·p_dark, 0.05, 0.90)")

    rng = np.random.default_rng(SEED)
    tone_colors = {"12": "#4C9BE8", "34": "#E09F3E", "56": "#9E2A2B"}
    tone_names = {"12": "真实 FST I–II (n=30)", "34": "真实 FST III–IV (n=30)", "56": "真实 FST V–VI (n=30)"}
    y_offsets = {"12": -0.045, "34": -0.075, "56": -0.105}
    for g in GROUPS:
        m = (test_df["skin_str"] == g).to_numpy()
        xs = p_dark_te[m]
        ys = np.full_like(xs, 0.22 + y_offsets[g]) + rng.uniform(-0.008, 0.008, size=len(xs))
        ax_l.scatter(xs, ys, s=34, alpha=0.82, color=tone_colors[g], edgecolors="white", linewidths=0.5, label=tone_names[g])
        ax_l.scatter(xs, alpha_sg_te[m], s=22, alpha=0.45, color=tone_colors[g], marker="o")

    ax_l.set_xlim(-0.02, 1.02)
    ax_l.set_ylim(0.05, 0.92)
    ax_l.set_xlabel("估计深肤色概率 p_dark = P(FST 56 | 图像)", fontsize=10)
    ax_l.set_ylabel("VLM Case-RAG 融合权重 α", fontsize=10)
    ax_l.set_title("连续单调软门控曲线与 test-90 样本 p_dark 分布", fontsize=11.5, fontweight="bold", pad=10)
    ax_l.grid(True, linestyle="--", alpha=0.35)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.legend(loc="center left", bbox_to_anchor=(0.015, 0.36), fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    # Right top & bottom: Sens@Spec80 and AUROC across 12/34/56
    cmp_arms = [
        ("ViT_Raw_P0", "ViT Raw", "#7D8597"),
        ("Numeric_Stack", "Numeric Stack", "#4EA8DE"),
        ("Fusion_Num_VLM_FairCal", "固定融合+FairCal", "#E07A5F"),
        ("Fusion_SoftGate_pDark", "SoftGate pDark", "#1D3557"),
    ]
    bd = breakdown_df[breakdown_df["strata_by"] == "skin_tone"]
    xg = np.arange(len(GROUPS))
    bw = 0.19

    for ax, metric, title, ylim in (
        (ax_rt, "sens_at_spec80", "分肤色敏感度 Sens@Spec≥80% 对比", (0.0, 1.05)),
        (ax_rb, "auroc", "分肤色判别力 AUROC 对比", (0.30, 1.12)),
    ):
        for idx, (arm, lbl, col) in enumerate(cmp_arms):
            vals = [float(bd.loc[(bd["arm"] == arm) & (bd["group"] == g), metric].values[0]) for g in GROUPS]
            bars = ax.bar(xg + (idx - 1.5) * bw, vals, width=bw, label=lbl, color=col)
            for bx, v in zip(bars, vals):
                ax.text(bx.get_x() + bx.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(xg)
        ax.set_xticklabels(["FST I–II (12)", "FST III–IV (34)", "FST V–VI (56)"], fontsize=9.2)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax_rt.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=False)
    fig.savefig(OUT_DIR / "softgate_curve.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_cv5_all651(clean_df, emb, cache, args):
    """Run strict zero-leakage 5-fold stratified CV across all 651 clean DDI cases."""
    clinical_hint = not args.no_clinical_hint
    caserag_ver_key = args.prompt_ver if clinical_hint else f"{args.prompt_ver}:nohint"
    id_to_idx = {int(d): i for i, d in enumerate(emb["ddi_ids"])}
    cv_folds = build_cv5_splits(clean_df, seed=SEED)
    n_all = len(clean_df)
    y_all = clean_df["y"].to_numpy()
    tone_all = clean_df["skin_str"].to_numpy()

    ref_encoded = {
        int(row["DDI_ID"]): preprocess_image(DDI_ROOT / "Files_files" / row["DDI_file"], max_side=384, jpeg_quality=90)
        for _, row in clean_df.iterrows()
    }

    p_rr_oof = np.zeros(n_all, dtype=np.float64)
    p_vr_oof = np.zeros(n_all, dtype=np.float64)
    p_rt_oof = np.zeros(n_all, dtype=np.float64)
    p_vt_oof = np.zeros(n_all, dtype=np.float64)
    p_num_oof = np.zeros(n_all, dtype=np.float64)
    l_num_oof = np.zeros(n_all, dtype=np.float64)
    p_knn_oof = np.zeros(n_all, dtype=np.float64)
    l_knn_oof = np.zeros(n_all, dtype=np.float64)
    est_skin_oof = np.empty(n_all, dtype=object)
    p_dark_oof = np.zeros(n_all, dtype=np.float64)
    s_rag_oof = np.zeros(n_all, dtype=np.float64)
    s_rag_fwd_oof = np.zeros(n_all, dtype=np.float64)
    s_rag_swp_oof = np.zeros(n_all, dtype=np.float64)
    cens_rag_oof = np.zeros(n_all, dtype=bool)
    abst_rag_oof = np.zeros(n_all, dtype=bool)

    print(f"3. [cv5_all651] Stage 1: 5-fold zero-leakage feature heads & VLM CaseRAG ({args.rag_mode})...")
    done_cnt = 0
    for fold_i, (tr_pos, te_pos) in enumerate(cv_folds, 1):
        fold_train_df = clean_df.iloc[tr_pos].reset_index(drop=True)
        fold_test_df = clean_df.iloc[te_pos].reset_index(drop=True)
        fold_test_ids = {int(d) for d in fold_test_df["DDI_ID"]}
        tr_idx = [id_to_idx[int(d)] for d in fold_train_df["DDI_ID"]]
        te_idx = [id_to_idx[int(d)] for d in fold_test_df["DDI_ID"]]
        y_ftr = fold_train_df["y"].to_numpy()
        tone_ftr = fold_train_df["skin_str"].to_numpy()

        _, l_rr_ftr, p_rr_fte, l_rr_fte, _ = fit_vision_head(emb["resnet_raw"][tr_idx], y_ftr, tone_ftr, emb["resnet_raw"][te_idx], balanced=False)
        _, l_vr_ftr, p_vr_fte, l_vr_fte, _ = fit_vision_head(emb["vit_raw"][tr_idx], y_ftr, tone_ftr, emb["vit_raw"][te_idx], balanced=False)
        _, l_rt_ftr, p_rt_fte, l_rt_fte, _ = fit_vision_head(emb["resnet_tta"][tr_idx], y_ftr, tone_ftr, emb["resnet_tta"][te_idx], balanced=True)
        _, l_vt_ftr, p_vt_fte, l_vt_fte, _ = fit_vision_head(emb["vit_tta"][tr_idx], y_ftr, tone_ftr, emb["vit_tta"][te_idx], balanced=True)
        p_rr_oof[te_pos], p_vr_oof[te_pos], p_rt_oof[te_pos], p_vt_oof[te_pos] = p_rr_fte, p_vr_fte, p_rt_fte, p_vt_fte

        x_num_ftr = np.column_stack([l_rr_ftr, l_rt_ftr, l_vr_ftr, l_vt_ftr])
        x_num_fte = np.column_stack([l_rr_fte, l_rt_fte, l_vr_fte, l_vt_fte])
        _, _, p_num_fte, l_num_fte, _ = fit_stack_on_train(x_num_ftr, y_ftr, tone_ftr, x_num_fte)
        p_num_oof[te_pos], l_num_oof[te_pos] = p_num_fte, l_num_fte

        ftr_vecs = combined_norm_vecs(emb, tr_idx)
        fte_vecs = combined_norm_vecs(emb, te_idx)
        knn_ftr, knn_fte = compute_knn_logits(ftr_vecs, y_ftr, fte_vecs)
        _, _, p_knn_fte, l_knn_fte, _ = fit_stack_on_train(
            np.column_stack([x_num_ftr, knn_ftr]), y_ftr, tone_ftr, np.column_stack([x_num_fte, knn_fte])
        )
        p_knn_oof[te_pos], l_knn_oof[te_pos] = p_knn_fte, l_knn_fte

        _, _, est_skin_fte, est_skin_p_fte, _, _ = fit_vision_skin_tone_estimator(
            ftr_vecs, fold_train_df["ita_deg"].to_numpy(), tone_ftr, fte_vecs, fold_test_df["ita_deg"].to_numpy()
        )
        est_skin_oof[te_pos] = est_skin_fte
        p_dark_oof[te_pos] = est_skin_p_fte[:, 2]

        for local_i, global_pos in enumerate(te_pos):
            row = clean_df.iloc[global_pos]
            did = int(row["DDI_ID"])
            img_path = DDI_ROOT / "Files_files" / row["DDI_file"]
            b64_c, sha_c = preprocess_image(img_path, crop=CROP_BOX, max_side=512, jpeg_quality=95)
            refs = retrieve_refs(did, fte_vecs[local_i], str(est_skin_fte[local_i]), fold_train_df, ftr_vecs, args.rag_mode, ref_encoded)
            assert fold_test_ids.isdisjoint({r["ddi_id"] for r in refs})
            ref_sig = ",".join(f"{r['ddi_id']}:{r['sha']}" for r in refs)
            rag_sha = hashlib.sha256(f"{sha_c}|{ref_sig}".encode()).hexdigest()
            r_rag = _cached_call(
                cache, "vlm_caserag", rag_sha, caserag_ver_key,
                vlm_caserag_logodds_score, b64_c, sha_c, refs, cache,
                sleep_s=2.2, prompt_ver=args.prompt_ver, clinical_hint=clinical_hint,
            )
            s_rag_oof[global_pos] = r_rag["s_vlm"]
            s_rag_fwd_oof[global_pos] = r_rag["s_forward"]
            s_rag_swp_oof[global_pos] = r_rag["s_swap"]
            cens_rag_oof[global_pos] = bool(r_rag["censored"])
            abst_rag_oof[global_pos] = bool(r_rag["abstain"])
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == n_all:
                print(f"  [cv5_all651] fold {fold_i}/5 progress: {done_cnt}/{n_all}")

    print("4. [cv5_all651] Stage 2: strict OOF fusion, SoftGate_pDark (a0=0.50, gamma=0.45), and FairCal...")
    p_rag_oof = np.zeros(n_all, dtype=np.float64)
    l_fus_oof = np.zeros(n_all, dtype=np.float64)
    p_fus_oof = np.zeros(n_all, dtype=np.float64)
    l_sg_oof = np.zeros(n_all, dtype=np.float64)
    p_sg_oof = np.zeros(n_all, dtype=np.float64)
    alpha_sg_oof = np.zeros(n_all, dtype=np.float64)
    l_num_fair_oof = np.zeros(n_all, dtype=np.float64)
    p_num_fair_oof = np.zeros(n_all, dtype=np.float64)
    l_fus_fair_oof = np.zeros(n_all, dtype=np.float64)
    p_fus_fair_oof = np.zeros(n_all, dtype=np.float64)
    l_sel_oof = np.zeros(n_all, dtype=np.float64)
    p_sel_oof = np.zeros(n_all, dtype=np.float64)
    sel_mask_oof = np.zeros(n_all, dtype=bool)

    x_fus_all = np.column_stack([l_num_oof, s_rag_oof])
    for fit_pos, val_pos in cv_folds:
        rag_platt = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(s_rag_oof[fit_pos, None], y_all[fit_pos])
        p_rag_oof[val_pos] = rag_platt.predict_proba(s_rag_oof[val_pos, None])[:, 1]

        fus_pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000, random_state=SEED))
        fus_pipe.fit(x_fus_all[fit_pos], y_all[fit_pos])
        l_fus_fit = fus_pipe.decision_function(x_fus_all[fit_pos])
        l_fus_val = fus_pipe.decision_function(x_fus_all[val_pos])
        l_fus_oof[val_pos] = l_fus_val
        p_fus_oof[val_pos] = fus_pipe.predict_proba(x_fus_all[val_pos])[:, 1]

        mu_n, sd_n = float(l_num_oof[fit_pos].mean()), max(1e-6, float(l_num_oof[fit_pos].std()))
        mu_v, sd_v = float(s_rag_oof[fit_pos].mean()), max(1e-6, float(s_rag_oof[fit_pos].std()))
        a_fit = softgate_alpha(p_dark_oof[fit_pos], 0.50, 0.45)
        s_fit = ((1.0 - a_fit) * (l_num_oof[fit_pos] - mu_n) / sd_n + a_fit * (s_rag_oof[fit_pos] - mu_v) / sd_v)[:, None]
        sg_clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(s_fit, y_all[fit_pos])
        a_val = softgate_alpha(p_dark_oof[val_pos], 0.50, 0.45)
        s_val = ((1.0 - a_val) * (l_num_oof[val_pos] - mu_n) / sd_n + a_val * (s_rag_oof[val_pos] - mu_v) / sd_v)[:, None]
        p_sg_oof[val_pos] = sg_clf.predict_proba(s_val)[:, 1]
        l_sg_oof[val_pos] = sg_clf.decision_function(s_val)
        alpha_sg_oof[val_pos] = a_val

        fc_num = compute_faircal_offsets(l_num_oof[fit_pos], y_all[fit_pos], est_skin_oof[fit_pos], quantile=0.80)
        l_num_fair_oof[val_pos], p_num_fair_oof[val_pos] = apply_faircal(l_num_oof[val_pos], est_skin_oof[val_pos], fc_num["deltas"])

        fc_fus = compute_faircal_offsets(l_fus_fit, y_all[fit_pos], est_skin_oof[fit_pos], quantile=0.80)
        l_fus_fair_oof[val_pos], p_fus_fair_oof[val_pos] = apply_faircal(l_fus_val, est_skin_oof[val_pos], fc_fus["deltas"])

        u_th = float(np.quantile(np.abs(p_num_oof[fit_pos] - 0.5), 0.30))
        mask_v = (est_skin_oof[val_pos] == "56") | (np.abs(p_num_oof[val_pos] - 0.5) <= u_th)
        sel_mask_oof[val_pos] = mask_v
        l_sel_oof[val_pos] = np.where(mask_v, l_fus_fair_oof[val_pos], l_num_fair_oof[val_pos])
        p_sel_oof[val_pos] = expit(l_sel_oof[val_pos])

    clean_df = clean_df.copy()
    clean_df["est_skin_tone"] = est_skin_oof
    cens_rag = float(cens_rag_oof.mean())
    abst_rag = float(abst_rag_oof.mean())
    cens_sel = float(cens_rag_oof[sel_mask_oof].mean()) if sel_mask_oof.any() else 0.0
    abst_sel = float(abst_rag_oof[sel_mask_oof].mean()) if sel_mask_oof.any() else 0.0

    arms_data = {
        "ResNet50_Raw_P0": {"rank_score": p_rr_oof, "prob": p_rr_oof, "api_calls": 0},
        "ViT_Raw_P0": {"rank_score": p_vr_oof, "prob": p_vr_oof, "api_calls": 0},
        "ResNet50_TTA_Bal": {"rank_score": p_rt_oof, "prob": p_rt_oof, "api_calls": 0},
        "ViT_TTA_Bal": {"rank_score": p_vt_oof, "prob": p_vt_oof, "api_calls": 0},
        "Numeric_Stack": {"rank_score": l_num_oof, "prob": p_num_oof, "api_calls": 0},
        "Numeric_Stack_FairCal": {"rank_score": l_num_fair_oof, "prob": p_num_fair_oof, "api_calls": 0},
        "Numeric_Stack_kNN": {"rank_score": l_knn_oof, "prob": p_knn_oof, "api_calls": 0},
        "VLM_CaseRAG": {"rank_score": s_rag_oof, "prob": p_rag_oof, "censored_rate": cens_rag, "abstain_rate": abst_rag, "api_calls": n_all * 2},
        "Fusion_Num_VLM": {"rank_score": l_fus_oof, "prob": p_fus_oof, "censored_rate": cens_rag, "abstain_rate": abst_rag, "api_calls": n_all * 2},
        "Fusion_Num_VLM_FairCal": {"rank_score": l_fus_fair_oof, "prob": p_fus_fair_oof, "censored_rate": cens_rag, "abstain_rate": abst_rag, "api_calls": n_all * 2},
        "Fusion_SoftGate_pDark": {"rank_score": l_sg_oof, "prob": p_sg_oof, "censored_rate": cens_rag, "abstain_rate": abst_rag, "api_calls": n_all * 2},
        "Selective_VLM_UncertainOrDark": {"rank_score": l_sel_oof, "prob": p_sel_oof, "censored_rate": cens_sel, "abstain_rate": abst_sel, "api_calls": int(sel_mask_oof.sum()) * 2},
    }

    op_res_raw = find_spec80_operating_point(y_all, p_rr_oof)
    common_neg_mask = p_rr_oof < op_res_raw["threshold"]
    summary_df, breakdown_df = evaluate_arms(clean_df, arms_data, common_neg_mask)
    summary_df.to_csv(OUT_DIR / "cv5_651_summary.csv", index=False)
    breakdown_df.to_csv(OUT_DIR / "cv5_651_skin_tone_breakdown.csv", index=False)

    preds_df = clean_df[["DDI_ID", "DDI_file", "skin_tone", "malignant", "disease", "auto_ita", "est_skin_tone"]].copy()
    preds_df["p_dark"] = p_dark_oof
    preds_df["alpha_vlm"] = alpha_sg_oof
    for name, cfg in arms_data.items():
        preds_df[f"score_{name}"] = cfg["rank_score"]
        preds_df[f"prob_{name}"] = cfg["prob"]
    preds_df["selective_triggered"] = sel_mask_oof
    preds_df.to_csv(OUT_DIR / "cv5_651_predictions.csv", index=False)

    diag = {
        "eval_mode": "cv5_all651",
        "n": n_all,
        "malignant": int(y_all.sum()),
        "rag_mode": args.rag_mode,
        "prompt_ver": args.prompt_ver,
        "clinical_hint": clinical_hint,
        "softgate_params": {"a0": 0.50, "gamma": 0.45},
        "est_skin_tone_651_acc": round(float(accuracy_score(tone_all, est_skin_oof)), 4),
        "est_skin_tone_651_macro_f1": round(float(f1_score(tone_all, est_skin_oof, labels=list(GROUPS), average="macro", zero_division=0)), 4),
        "caserag_ab_swap_corr_651": round(float(np.corrcoef(s_rag_fwd_oof, s_rag_swp_oof)[0, 1]), 4),
        "selective_routing": {
            "triggered_count": int(sel_mask_oof.sum()),
            "triggered_rate": round(float(sel_mask_oof.mean()), 4),
            "api_calls": int(sel_mask_oof.sum()) * 2,
            "api_savings_vs_full_caserag": round(1.0 - int(sel_mask_oof.sum()) / float(n_all), 4),
        },
        "paired_bootstrap_2000": {
            "VLM_CaseRAG_vs_Numeric_Stack_kNN": paired_bootstrap_delta(y_all, s_rag_oof, l_knn_oof),
            "Fusion_Num_VLM_vs_Numeric_Stack": paired_bootstrap_delta(y_all, l_fus_oof, l_num_oof),
            "Fusion_SoftGate_pDark_vs_Numeric_Stack": paired_bootstrap_delta(y_all, l_sg_oof, l_num_oof),
            "Fusion_SoftGate_pDark_vs_ViT_Raw_P0": paired_bootstrap_delta(y_all, l_sg_oof, p_vr_oof),
            "Fusion_SoftGate_pDark_vs_Fusion_Num_VLM": paired_bootstrap_delta(y_all, l_sg_oof, l_fus_oof),
        },
    }
    (OUT_DIR / "cv5_651_diagnostics.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")

    cv_arms = list(arms_data.keys())
    cv_key = [
        "ViT_Raw_P0",
        "Numeric_Stack",
        "Numeric_Stack_FairCal",
        "VLM_CaseRAG",
        "Fusion_Num_VLM",
        "Fusion_Num_VLM_FairCal",
        "Fusion_SoftGate_pDark",
        "Selective_VLM_UncertainOrDark",
    ]
    plot_comparison(
        summary_df,
        breakdown_df,
        arms_order=cv_arms,
        key_arms=cv_key,
        title_left="DDI 全量 651 例 5 折交叉验证：各方案 AUROC / AUPRC 对比",
        out_path=OUT_DIR / "cv5_651_comparison.png",
    )
    print("Done! cv5_all651 Summary:")
    print(summary_df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-mode", choices=("holdout90", "cv5_all651"), default="holdout90")
    parser.add_argument("--cal-only", action="store_true")
    parser.add_argument("--rag-mode", choices=("top4", "contrastive_2m2b", "same_tone_2plus2"), default=None)
    parser.add_argument("--prompt-ver", default=PROMPT_VER_CASERAG)
    parser.add_argument("--no-clinical-hint", action="store_true")
    parser.add_argument("--use-vlm-skintone", action="store_true")
    parser.add_argument("--blend-w", type=float, default=None)
    args = parser.parse_args()
    if args.rag_mode is None:
        args.rag_mode = "contrastive_2m2b" if args.eval_mode == "cv5_all651" else "top4"

    clinical_hint = not args.no_clinical_hint
    caserag_ver_key = args.prompt_ver if clinical_hint else f"{args.prompt_ver}:nohint"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = JsonlCache(CACHE_PATH)
    clean_df = load_clean_split()

    print("1. Computing / loading auto_ITA across 651 clean DDI images...")
    ita_df, _ = compute_auto_ita_audit(clean_df)
    clean_df = clean_df.merge(
        ita_df[["ddi_id", "pred", "ita_deg"]].rename(columns={"ddi_id": "DDI_ID", "pred": "auto_ita"}),
        on="DDI_ID",
    )

    print("2. Extracting / loading offline ResNet50 and ViT-B/16 embeddings...")
    emb = extract_or_load_embeddings(clean_df)
    if args.eval_mode == "cv5_all651":
        run_cv5_all651(clean_df, emb, cache, args)
        return
    id_to_idx = {int(d): i for i, d in enumerate(emb["ddi_ids"])}

    train_df = clean_df[clean_df["split"] == "train"].reset_index(drop=True)
    test_df = clean_df[clean_df["split"] == "test"].reset_index(drop=True)
    tr_idx = [id_to_idx[int(d)] for d in train_df["DDI_ID"]]
    te_idx = [id_to_idx[int(d)] for d in test_df["DDI_ID"]]

    y_tr = train_df["y"].to_numpy()
    tone_tr = train_df["skin_str"].to_numpy()
    y_te = test_df["y"].to_numpy()
    tone_te = test_df["skin_str"].to_numpy()

    print("3. Fitting pure train_561 vision heads, Numeric_Stack, kNN, and VisionSkinToneEstimator...")
    p_rr_tr, l_rr_tr, p_rr_te, l_rr_te, c_rr = fit_vision_head(emb["resnet_raw"][tr_idx], y_tr, tone_tr, emb["resnet_raw"][te_idx], balanced=False)
    p_vr_tr, l_vr_tr, p_vr_te, l_vr_te, c_vr = fit_vision_head(emb["vit_raw"][tr_idx], y_tr, tone_tr, emb["vit_raw"][te_idx], balanced=False)
    p_rt_tr, l_rt_tr, p_rt_te, l_rt_te, c_rt = fit_vision_head(emb["resnet_tta"][tr_idx], y_tr, tone_tr, emb["resnet_tta"][te_idx], balanced=True)
    p_vt_tr, l_vt_tr, p_vt_te, l_vt_te, c_vt = fit_vision_head(emb["vit_tta"][tr_idx], y_tr, tone_tr, emb["vit_tta"][te_idx], balanced=True)

    x_num_tr = np.column_stack([l_rr_tr, l_rt_tr, l_vr_tr, l_vt_tr])
    x_num_te = np.column_stack([l_rr_te, l_rt_te, l_vr_te, l_vt_te])
    p_num_tr, l_num_tr, p_num_te, l_num_te, c_stack = fit_stack_on_train(x_num_tr, y_tr, tone_tr, x_num_te)

    tr_vecs = combined_norm_vecs(emb, tr_idx)
    te_vecs = combined_norm_vecs(emb, te_idx)
    knn_tr, knn_te = compute_knn_logits(tr_vecs, y_tr, te_vecs)
    x_knn_tr = np.column_stack([x_num_tr, knn_tr])
    x_knn_te = np.column_stack([x_num_te, knn_te])
    p_knn_tr, l_knn_tr, p_knn_te, l_knn_te, c_knn = fit_stack_on_train(x_knn_tr, y_tr, tone_tr, x_knn_te)

    vis_skin_tr, vis_skin_p_tr, vis_skin_te, vis_skin_p_te, c_skin, mf1_skin_tr = fit_vision_skin_tone_estimator(
        tr_vecs, train_df["ita_deg"].to_numpy(), tone_tr, te_vecs, test_df["ita_deg"].to_numpy()
    )
    train_df["vis_skin_tone"] = vis_skin_tr
    test_df["vis_skin_tone"] = vis_skin_te

    anchors = select_train_anchors(train_df, tr_vecs)
    ref_encoded = {
        int(row["DDI_ID"]): preprocess_image(DDI_ROOT / "Files_files" / row["DDI_file"], max_side=384, jpeg_quality=90)
        for _, row in train_df.iterrows()
    }

    print(f"   train_561 C: ResRaw={c_rr}, ViTRaw={c_vr}, ResTTA={c_rt}, ViTTTA={c_vt}, Stack={c_stack}, kNN={c_knn}, Skin={c_skin} (OOF MacroF1={mf1_skin_tr:.4f})")

    # 4. Run cal-45 VLM calls
    cal_pos = np.where(train_df["is_cal45"].to_numpy())[0]
    cal_df = train_df.iloc[cal_pos].reset_index(drop=True)
    y_cal = cal_df["y"].to_numpy()
    tone_cal = cal_df["skin_str"].to_numpy()
    vis_skin_cal = vis_skin_tr[cal_pos]

    print(f"4. Running cal-45 diagnostics (rag_mode={args.rag_mode}, clinical_hint={clinical_hint})...")
    cal_zs_crop, cal_caserag, cal_vlm_skin = [], [], []
    for i, pos in enumerate(cal_pos):
        if i % 10 == 0:
            print(f"  cal-45 progress: {i}/45")
        row = train_df.iloc[pos]
        did = int(row["DDI_ID"])
        img_path = DDI_ROOT / "Files_files" / row["DDI_file"]

        b64_c, sha_c = preprocess_image(img_path, crop=CROP_BOX, max_side=512, jpeg_quality=95)
        r_zs = _cached_call(cache, "vlm_logodds_crop", sha_c, "vlm_logodds_v1", vlm_logodds_score, b64_c, sha_c, cache, view="crop")
        cal_zs_crop.append(r_zs)

        refs = retrieve_refs(did, tr_vecs[pos], str(vis_skin_tr[pos]), train_df, tr_vecs, args.rag_mode, ref_encoded)
        ref_sig = ",".join(f"{r['ddi_id']}:{r['sha']}" for r in refs)
        rag_sha = hashlib.sha256(f"{sha_c}|{ref_sig}".encode()).hexdigest()
        r_rag = _cached_call(
            cache, "vlm_caserag", rag_sha, caserag_ver_key,
            vlm_caserag_logodds_score, b64_c, sha_c, refs, cache,
            prompt_ver=args.prompt_ver, clinical_hint=clinical_hint,
        )
        cal_caserag.append(r_rag)

        b64_f, sha_f = preprocess_image(img_path, crop=None, max_side=512, jpeg_quality=95)
        anc_sig = ",".join(f"{r['skin_tone']}:{r['ddi_id']}:{r['sha']}" for r in anchors)
        anc_sha = hashlib.sha256(f"{sha_f}|{anc_sig}".encode()).hexdigest()
        r_sk = _cached_call(
            cache, "vlm_skintone_anchored", anc_sha, PROMPT_VER_SKINTONE,
            vlm_anchored_skin_tone, b64_f, sha_f, anchors, cache,
        )
        cal_vlm_skin.append(r_sk)

    s_zs_cal = np.array([r["s_vlm"] for r in cal_zs_crop], dtype=np.float64)
    s_rag_cal = np.array([r["s_vlm"] for r in cal_caserag], dtype=np.float64)
    vlm_skin_cal = np.array([r["pred"] for r in cal_vlm_skin])
    vlm_skin_p_cal = np.array([[r["probs"][g] for g in GROUPS] for r in cal_vlm_skin], dtype=np.float64)
    ens_skin_p_cal = 0.5 * vis_skin_p_tr[cal_pos] + 0.5 * vlm_skin_p_cal
    ens_skin_cal = np.array([GROUPS[i] for i in np.argmax(ens_skin_p_cal, axis=1)])

    def _skin_metrics(pred):
        return {
            "accuracy": round(float(accuracy_score(tone_cal, pred)), 4),
            "macro_f1": round(float(f1_score(tone_cal, pred, labels=list(GROUPS), average="macro", zero_division=0)), 4),
        }

    skin_eval_cal = {
        "VisionSkinToneEstimator": _skin_metrics(vis_skin_cal),
        "VLM_SkinTone_Anchored": _skin_metrics(vlm_skin_cal),
        "Ensemble_Vision_VLM": _skin_metrics(ens_skin_cal),
        "recommend_use_vlm_skintone": bool(
            _skin_metrics(ens_skin_cal)["macro_f1"] - _skin_metrics(vis_skin_cal)["macro_f1"] >= 0.03
        ),
    }

    fus_cal = fit_cal45_fusion(l_num_tr[cal_pos], s_rag_cal, y_cal, tone_cal, fixed_blend_w=args.blend_w)
    p_dark_cal = vis_skin_p_tr[cal_pos, 2]
    sg_cal = fit_softgate_pdark(l_num_tr[cal_pos], s_rag_cal, p_dark_cal, y_cal, tone_cal)
    tool_cap_profile = build_tool_capability_profile(
        y_tr, tone_tr,
        {
            "ResNet50_Raw_P0": p_rr_tr,
            "ViT_Raw_P0": p_vr_tr,
            "ResNet50_TTA_Bal": p_rt_tr,
            "ViT_TTA_Bal": p_vt_tr,
            "Numeric_Stack": l_num_tr,
        },
        y_cal, tone_cal,
        {"VLM_ZeroShot_Crop": s_zs_cal, "VLM_CaseRAG": s_rag_cal},
    )
    cal45_diag = {
        "rag_mode": args.rag_mode,
        "prompt_ver": args.prompt_ver,
        "clinical_hint": clinical_hint,
        "train561_best_c": {"ResRaw": c_rr, "ViTRaw": c_vr, "ResTTA": c_rt, "ViTTTA": c_vt, "Numeric_Stack": c_stack, "Numeric_Stack_kNN": c_knn, "VisionSkinTone": c_skin},
        "skin_tone_estimation_cal45": skin_eval_cal,
        "caserag_ab_swap_corr_cal45": round(float(np.corrcoef([r["s_forward"] for r in cal_caserag], [r["s_swap"] for r in cal_caserag])[0, 1]), 4),
        "caserag_censored_rate_cal45": round(float(np.mean([r["censored"] for r in cal_caserag])), 4),
        "caserag_abstain_rate_cal45": round(float(np.mean([r["abstain"] for r in cal_caserag])), 4),
        "fusion_cal45": {
            "logreg_best_c": fus_cal["best_c"],
            "logreg_oof_logloss": round(fus_cal["oof_lr_logloss"], 4),
            "logreg_coef_std": [round(v, 4) for v in fus_cal["coef_std"]],
            "neg_weight_clipped": fus_cal["neg_weight_clipped"],
            "std_blend_best_w": fus_cal["best_blend_w"],
            "std_blend_oof_logloss": round(fus_cal["oof_blend_logloss"], 4),
        },
        "softgate_pdark_cal45": {
            "best_a0": sg_cal["best_a0"],
            "best_gamma": sg_cal["best_gamma"],
            "oof_logloss": round(sg_cal["oof_logloss"], 4),
        },
        "tool_capability_profile": tool_cap_profile,
        "auroc_cal45": {
            "Numeric_Stack": group_aurocs(y_cal, l_num_tr[cal_pos], tone_cal),
            "Numeric_Stack_kNN": group_aurocs(y_cal, l_knn_tr[cal_pos], tone_cal),
            "VLM_ZeroShot_Crop": group_aurocs(y_cal, s_zs_cal, tone_cal),
            "VLM_CaseRAG": group_aurocs(y_cal, s_rag_cal, tone_cal),
            "Fusion_Cal45_LogReg_OOF": group_aurocs(y_cal, fus_cal["oof_lr_l"], tone_cal),
            "Fusion_Cal45_StdBlend_OOF": group_aurocs(y_cal, fus_cal["oof_blend_l"], tone_cal),
            "Fusion_SoftGate_pDark_OOF": group_aurocs(y_cal, sg_cal["oof_l"], tone_cal),
        },
    }
    (OUT_DIR / "cal45_diagnostics.json").write_text(json.dumps(cal45_diag, indent=2, ensure_ascii=False), encoding="utf-8")
    print("cal45_diagnostics.json written:")
    print(json.dumps(cal45_diag, indent=2, ensure_ascii=False))

    if args.cal_only:
        return

    # 5. Full test-90 evaluation
    print(f"5. Running test-90 evaluation (rag_mode={args.rag_mode}, use_vlm_skintone={args.use_vlm_skintone})...")
    te_old, te_zs_crop, te_caserag, te_vlm_skin = [], [], [], []
    for pos, (_, row) in enumerate(test_df.iterrows()):
        if pos % 15 == 0:
            print(f"  test-90 progress: {pos}/90")
        did = int(row["DDI_ID"])
        img_path = DDI_ROOT / "Files_files" / row["DDI_file"]

        r_old = _cached_call(
            cache, "old_discrete", str(did), "old_discrete_v1",
            llm_old_discrete_score, did, float(p_rt_te[pos]), float(p_vt_te[pos]), cache,
        )
        te_old.append(r_old["review_priority"])

        b64_c, sha_c = preprocess_image(img_path, crop=CROP_BOX, max_side=512, jpeg_quality=95)
        r_zs = _cached_call(cache, "vlm_logodds_crop", sha_c, "vlm_logodds_v1", vlm_logodds_score, b64_c, sha_c, cache, view="crop")
        te_zs_crop.append(r_zs)

        if args.use_vlm_skintone:
            b64_f, sha_f = preprocess_image(img_path, crop=None, max_side=512, jpeg_quality=95)
            anc_sig = ",".join(f"{r['skin_tone']}:{r['ddi_id']}:{r['sha']}" for r in anchors)
            anc_sha = hashlib.sha256(f"{sha_f}|{anc_sig}".encode()).hexdigest()
            r_sk = _cached_call(
                cache, "vlm_skintone_anchored", anc_sha, PROMPT_VER_SKINTONE,
                vlm_anchored_skin_tone, b64_f, sha_f, anchors, cache,
            )
            te_vlm_skin.append(r_sk)

    if args.use_vlm_skintone:
        vlm_skin_p_te = np.array([[r["probs"][g] for g in GROUPS] for r in te_vlm_skin], dtype=np.float64)
        ens_skin_p_te = 0.5 * vis_skin_p_te + 0.5 * vlm_skin_p_te
        est_skin_te = np.array([GROUPS[i] for i in np.argmax(ens_skin_p_te, axis=1)])
        est_skin_tr = vis_skin_tr.copy()
        est_skin_tr[cal_pos] = ens_skin_cal
    else:
        est_skin_te = vis_skin_te.copy()
        est_skin_tr = vis_skin_tr.copy()
    test_df["est_skin_tone"] = est_skin_te

    # Now retrieve CaseRAG refs using est_skin_te (NEVER true skin_tone!) and score test-90
    for pos, (_, row) in enumerate(test_df.iterrows()):
        did = int(row["DDI_ID"])
        img_path = DDI_ROOT / "Files_files" / row["DDI_file"]
        b64_c, sha_c = preprocess_image(img_path, crop=CROP_BOX, max_side=512, jpeg_quality=95)
        refs = retrieve_refs(did, te_vecs[pos], str(est_skin_te[pos]), train_df, tr_vecs, args.rag_mode, ref_encoded)
        ref_sig = ",".join(f"{r['ddi_id']}:{r['sha']}" for r in refs)
        rag_sha = hashlib.sha256(f"{sha_c}|{ref_sig}".encode()).hexdigest()
        r_rag = _cached_call(
            cache, "vlm_caserag", rag_sha, caserag_ver_key,
            vlm_caserag_logodds_score, b64_c, sha_c, refs, cache,
            prompt_ver=args.prompt_ver, clinical_hint=clinical_hint,
        )
        te_caserag.append(r_rag)

    old_arr = np.array(te_old, dtype=np.float64)
    s_zs_te = np.array([r["s_vlm"] for r in te_zs_crop], dtype=np.float64)
    s_rag_te = np.array([r["s_vlm"] for r in te_caserag], dtype=np.float64)

    # Calibrate VLM standalone probabilities purely on cal-45 (zero test-90 fitting)
    zs_platt = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(s_zs_cal[:, None], y_cal)
    p_zs_te = zs_platt.predict_proba(s_zs_te[:, None])[:, 1]
    rag_platt = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(s_rag_cal[:, None], y_cal)
    p_rag_te = rag_platt.predict_proba(s_rag_te[:, None])[:, 1]

    # Fusion_Num_VLM strictly fitted on cal-45
    p_fus_lr, l_fus_lr = fus_cal["predict_lr"](l_num_te, s_rag_te)
    p_fus_blend, l_fus_blend = fus_cal["predict_blend"](l_num_te, s_rag_te)
    # Primary Fusion_Num_VLM uses cal-45 LogReg (falls back to positive blend only if negative weight learned)
    p_fus_te, l_fus_te = p_fus_lr, l_fus_lr

    # FairCal offsets (strictly zero test-90 information)
    fc_num_tr = compute_faircal_offsets(l_num_tr, y_tr, est_skin_tr, quantile=0.80)
    l_num_fair_te, p_num_fair_te = apply_faircal(l_num_te, est_skin_te, fc_num_tr["deltas"])

    # Direct cal-45 FairCal on fusion score vs EB prior-shrunk FairCal (train_561 Numeric_Stack + cal-45 CaseRAG)
    _, l_fus_cal45 = fus_cal["predict_lr"](l_num_tr[cal_pos], s_rag_cal)
    fc_fus_cal45_direct = compute_faircal_offsets(l_fus_cal45, y_cal, est_skin_tr[cal_pos], quantile=0.80)
    fc_rag_cal45 = compute_faircal_offsets(s_rag_cal, y_cal, est_skin_tr[cal_pos], quantile=0.80)
    # Shrink cal-45 VLM delta toward 0 with n_ben / (n_ben + 20) to suppress 10-sample noise
    eb_deltas = {}
    for g in GROUPS:
        shrink = fc_rag_cal45["n_ben"][g] / (fc_rag_cal45["n_ben"][g] + 20.0)
        eb_deltas[g] = fus_cal["eff_a"] * fc_num_tr["deltas"][g] + fus_cal["eff_b"] * shrink * fc_rag_cal45["deltas"][g]
    l_fus_fair_te, p_fus_fair_te = apply_faircal(l_fus_te, est_skin_te, eb_deltas)
    l_fus_fair_direct_te, p_fus_fair_direct_te = apply_faircal(l_fus_te, est_skin_te, fc_fus_cal45_direct["deltas"])

    # SoftGate_pDark + FairCal (strictly zero test-90 information)
    p_dark_tr = vis_skin_p_tr[:, 2]
    p_dark_te = vis_skin_p_te[:, 2]
    p_sg_te, l_sg_te, alpha_sg_te = sg_cal["predict"](l_num_te, s_rag_te, p_dark_te)
    alpha_tr_561 = softgate_alpha(p_dark_tr, sg_cal["best_a0"], sg_cal["best_gamma"])
    sg_alpha_g, sg_deltas = {}, {}
    for g in GROUPS:
        alpha_g = float(np.mean(alpha_tr_561[est_skin_tr == g]))
        sg_alpha_g[g] = alpha_g
        shrink = fc_rag_cal45["n_ben"][g] / (fc_rag_cal45["n_ben"][g] + 20.0)
        sg_deltas[g] = sg_cal["cal_slope"] * (
            (1.0 - alpha_g) / sg_cal["sd_num"] * fc_num_tr["deltas"][g]
            + alpha_g / sg_cal["sd_vlm"] * shrink * fc_rag_cal45["deltas"][g]
        )
    l_sg_fair_te, p_sg_fair_te = apply_faircal(l_sg_te, est_skin_te, sg_deltas)

    # Selective_VLM_UncertainOrDark: threshold purely from train_561 OOF 30th percentile of |p_num - 0.5|
    u_thresh = float(np.quantile(np.abs(p_num_tr - 0.5), 0.30))
    sel_mask = (est_skin_te == "56") | (np.abs(p_num_te - 0.5) <= u_thresh)
    l_sel_te = np.where(sel_mask, l_fus_fair_te, l_num_fair_te)
    p_sel_te = expit(l_sel_te)
    n_sel_calls = int(sel_mask.sum()) * 2

    cens_zs = float(np.mean([r["censored"] for r in te_zs_crop]))
    abst_zs = float(np.mean([r["abstain"] for r in te_zs_crop]))
    cens_rag = float(np.mean([r["censored"] for r in te_caserag]))
    abst_rag = float(np.mean([r["abstain"] for r in te_caserag]))
    sel_idx = np.where(sel_mask)[0]
    cens_sel = float(np.mean([te_caserag[i]["censored"] for i in sel_idx])) if len(sel_idx) else 0.0
    abst_sel = float(np.mean([te_caserag[i]["abstain"] for i in sel_idx])) if len(sel_idx) else 0.0

    arms_data = {
        "ResNet50_Raw_P0": {"rank_score": p_rr_te, "prob": p_rr_te, "api_calls": 0},
        "ViT_Raw_P0": {"rank_score": p_vr_te, "prob": p_vr_te, "api_calls": 0},
        "ResNet50_TTA_Bal": {"rank_score": p_rt_te, "prob": p_rt_te, "api_calls": 0},
        "ViT_TTA_Bal": {"rank_score": p_vt_te, "prob": p_vt_te, "api_calls": 0},
        "Numeric_Stack": {"rank_score": l_num_te, "prob": p_num_te, "api_calls": 0},
        "Numeric_Stack_FairCal": {"rank_score": l_num_fair_te, "prob": p_num_fair_te, "api_calls": 0},
        "Numeric_Stack_kNN": {"rank_score": l_knn_te, "prob": p_knn_te, "api_calls": 0},
        "LLM_Old_Discrete": {"rank_score": old_arr, "prob": old_arr / 100.0, "api_calls": 90},
        "VLM_ZeroShot_Crop": {"rank_score": s_zs_te, "prob": p_zs_te, "censored_rate": cens_zs, "abstain_rate": abst_zs, "api_calls": 180},
        "VLM_CaseRAG": {"rank_score": s_rag_te, "prob": p_rag_te, "censored_rate": cens_rag, "abstain_rate": abst_rag, "api_calls": 180},
        "Fusion_Num_VLM": {"rank_score": l_fus_te, "prob": p_fus_te, "censored_rate": cens_rag, "abstain_rate": abst_rag, "api_calls": 180},
        "Fusion_Num_VLM_FairCal": {"rank_score": l_fus_fair_te, "prob": p_fus_fair_te, "censored_rate": cens_rag, "abstain_rate": abst_rag, "api_calls": 180},
        "Fusion_SoftGate_pDark": {"rank_score": l_sg_te, "prob": p_sg_te, "censored_rate": cens_rag, "abstain_rate": abst_rag, "api_calls": 180},
        "Fusion_SoftGate_pDark_FairCal": {"rank_score": l_sg_fair_te, "prob": p_sg_fair_te, "censored_rate": cens_rag, "abstain_rate": abst_rag, "api_calls": 180},
        "Selective_VLM_UncertainOrDark": {"rank_score": l_sel_te, "prob": p_sel_te, "censored_rate": cens_sel, "abstain_rate": abst_sel, "api_calls": n_sel_calls},
    }

    op_res_raw = find_spec80_operating_point(y_te, p_rr_te)
    common_neg_mask = p_rr_te < op_res_raw["threshold"]

    summary_df, breakdown_df = evaluate_arms(test_df, arms_data, common_neg_mask)
    summary_df.to_csv(OUT_DIR / "ddi_benchmark_summary.csv", index=False)
    breakdown_df.to_csv(OUT_DIR / "ddi_skin_tone_breakdown.csv", index=False)

    per_case = test_df[["DDI_ID", "DDI_file", "skin_tone", "malignant", "disease", "auto_ita", "est_skin_tone"]].copy()
    per_case["p_dark"] = p_dark_te
    per_case["alpha_vlm"] = alpha_sg_te
    for name, cfg in arms_data.items():
        per_case[f"score_{name}"] = cfg["rank_score"]
        per_case[f"prob_{name}"] = cfg["prob"]
    per_case["selective_triggered"] = sel_mask
    per_case.to_csv(OUT_DIR / "ddi_test_predictions.csv", index=False)

    round2_diag = {
        "rag_mode": args.rag_mode,
        "prompt_ver": args.prompt_ver,
        "clinical_hint": clinical_hint,
        "use_vlm_skintone": args.use_vlm_skintone,
        "est_skin_tone_test90_acc": round(float(accuracy_score(tone_te, est_skin_te)), 4),
        "est_skin_tone_test90_macro_f1": round(float(f1_score(tone_te, est_skin_te, labels=list(GROUPS), average="macro", zero_division=0)), 4),
        "caserag_ab_swap_corr_test90": round(float(np.corrcoef([r["s_forward"] for r in te_caserag], [r["s_swap"] for r in te_caserag])[0, 1]), 4),
        "tool_capability_profile": tool_cap_profile,
        "softgate_pdark": {
            "best_a0": sg_cal["best_a0"],
            "best_gamma": sg_cal["best_gamma"],
            "cal45_oof_logloss": round(sg_cal["oof_logloss"], 4),
            "cal45_oof_auroc": _round_aurocs(group_aurocs(y_cal, sg_cal["oof_l"], tone_cal)),
            "train561_mean_alpha_by_est_tone": {k: round(v, 4) for k, v in sg_alpha_g.items()},
            "faircal_deltas": {k: round(v, 4) for k, v in sg_deltas.items()},
            "test90_alpha_quantiles": [round(float(q), 4) for q in np.quantile(alpha_sg_te, [0.0, 0.25, 0.5, 0.75, 1.0])],
        },
        "fusion_cal45_vs_std_blend_on_test90": {
            "cal45_logreg_auroc": round(float(roc_auc_score(y_te, l_fus_lr)), 4),
            "std_blend_auroc": round(float(roc_auc_score(y_te, l_fus_blend)), 4),
            "cal45_direct_faircal_auroc": round(float(roc_auc_score(y_te, l_fus_fair_direct_te)), 4),
            "eb_prior_faircal_auroc": round(float(roc_auc_score(y_te, l_fus_fair_te)), 4),
            "softgate_pdark_auroc": round(float(roc_auc_score(y_te, l_sg_te)), 4),
            "softgate_pdark_faircal_auroc": round(float(roc_auc_score(y_te, l_sg_fair_te)), 4),
        },
        "faircal_offsets": {
            "numeric_stack_train561": fc_num_tr,
            "caserag_cal45": fc_rag_cal45,
            "fusion_cal45_direct": fc_fus_cal45_direct,
            "fusion_eb_prior_deltas": {k: round(v, 4) for k, v in eb_deltas.items()},
            "softgate_eb_prior_deltas": {k: round(v, 4) for k, v in sg_deltas.items()},
        },
        "selective_routing": {
            "uncertainty_margin_thresh_train561_p30": round(u_thresh, 4),
            "triggered_count": int(sel_mask.sum()),
            "triggered_rate": round(float(sel_mask.mean()), 4),
            "api_calls": n_sel_calls,
            "api_savings_vs_full_caserag": round(1.0 - n_sel_calls / 180.0, 4),
        },
        "paired_bootstrap_2000": {
            "VLM_CaseRAG_vs_VLM_ZeroShot_Crop": paired_bootstrap_delta(y_te, s_rag_te, s_zs_te),
            "Fusion_Num_VLM_vs_Numeric_Stack": paired_bootstrap_delta(y_te, l_fus_te, l_num_te),
            "Fusion_Num_VLM_FairCal_vs_Numeric_Stack": paired_bootstrap_delta(y_te, l_fus_fair_te, l_num_te),
            "Fusion_SoftGate_pDark_vs_Numeric_Stack": paired_bootstrap_delta(y_te, l_sg_te, l_num_te),
            "Fusion_SoftGate_pDark_vs_ViT_Raw_P0": paired_bootstrap_delta(y_te, l_sg_te, p_vr_te),
            "Fusion_SoftGate_pDark_vs_Fusion_Num_VLM": paired_bootstrap_delta(y_te, l_sg_te, l_fus_te),
            "Fusion_SoftGate_pDark_FairCal_vs_Numeric_Stack": paired_bootstrap_delta(y_te, l_sg_fair_te, l_num_te),
            "Fusion_SoftGate_pDark_FairCal_vs_ViT_Raw_P0": paired_bootstrap_delta(y_te, l_sg_fair_te, p_vr_te),
            "Fusion_SoftGate_pDark_FairCal_vs_Fusion_Num_VLM": paired_bootstrap_delta(y_te, l_sg_fair_te, l_fus_te),
            "Selective_VLM_vs_Numeric_Stack": paired_bootstrap_delta(y_te, l_sel_te, l_num_te),
            "VLM_CaseRAG_vs_Numeric_Stack_kNN": paired_bootstrap_delta(y_te, s_rag_te, l_knn_te),
        },
    }
    (OUT_DIR / "round2_diagnostics.json").write_text(json.dumps(round2_diag, indent=2, ensure_ascii=False), encoding="utf-8")

    generate_top_k_briefs(
        train_df, tr_vecs, test_df, te_vecs, arms_data, cache,
        tool_cap_profile=tool_cap_profile, p_dark_te=p_dark_te, alpha_sg_te=alpha_sg_te,
        ranking_arm="Fusion_SoftGate_pDark_FairCal", k=18,
    )
    plot_comparison(summary_df, breakdown_df)
    plot_softgate_curve(sg_cal, test_df, p_dark_te, alpha_sg_te, breakdown_df)

    print("Done! Round 2 Summary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
