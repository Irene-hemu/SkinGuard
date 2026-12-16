"""Rebuild original DMY predictions without reaching the network."""
import os
import json
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .base import HUB, ROOT, RAW, NUM, dataset, dmy, require, sha, top

HEADS = ("resnet_raw", "resnet_tta", "vit_raw", "vit_tta")


def rebuild():
    df, hist, splits, _, pool = dataset()
    cohort = sha(ROOT / "cohort.json")
    torch.backends.cudnn.allow_tf32 = os.environ.get("REPLAY_TF32", "1") == "1"
    print("cuDNN", torch.backends.cudnn.version(), "TF32", torch.backends.cudnn.allow_tf32, flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.hub.set_dir(str(HUB.resolve()))
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        require(free > 5 * 1024**3, "Insufficient GPU headroom")
        torch.cuda.set_per_process_memory_fraction(1.5 * 1024**3 / total)
    print("Device", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU", flush=True)
    emb = dmy.extract_or_load_embeddings(df)
    require(np.array_equal(emb["ddi_ids"], df.DDI_ID), "cache order")
    y, tone, ids = df.y.to_numpy(), df.skin_str.to_numpy(), df.DDI_ID.to_numpy()
    probs = np.zeros((len(y), 5))
    for i, (tr, te) in enumerate(splits):
        heads = [dmy.fit_vision_head(emb[k][tr], y[tr], tone[tr], emb[k][te],
                                     balanced=k.endswith("tta")) for k in HEADS]
        xtr, xte = [np.column_stack([h[j] for h in heads]) for j in (1, 3)]
        stack = dmy.fit_stack_on_train(xtr, y[tr], tone[tr], xte)
        probs[te] = np.column_stack([h[2] for h in heads + [stack]])
        np.savez(ROOT / f"fold{i}.npz", train=tr, test=te, xtr=xtr, xte=xte,
                 numeric=stack[3], cs=[h[4] for h in heads + [stack]], cohort=cohort)
        print("fold", i+1, flush=True)
    report = {}
    for arm, p in zip([RAW, "ResNet50_TTA_Bal", "ViT_Raw_P0", "ViT_TTA_Bal", NUM], probs.T):
        delta = np.abs(hist["prob_" + arm].to_numpy() - p)
        report[arm] = dict(auc=float(roc_auc_score(y, p)), hits=int(y[top(ids, p, pool)].sum()),
                           mean_error=float(delta.mean()), max_error=float(delta.max()))
    threshold = dmy.find_spec80_operating_point(y, probs[:,0])["threshold"]
    report["threshold"] = threshold
    report["pool_changes"] = int(np.sum(pool != (probs[:,0] < threshold)))
    print(report)
    np.save(ROOT / "probabilities.npy", probs)
    (ROOT / "baseline.json").write_text(json.dumps(report, indent=2))
    require(not report["pool_changes"], "pool drift")
    for arm, auc, hits in [(RAW,.7376,25), (NUM,.7558,28)]:
        print(arm, "AUROC delta from rounded archive", report[arm]["auc"]-auc)
        require(report[arm]["hits"] == hits, arm)


if __name__ == "__main__":
    rebuild()
