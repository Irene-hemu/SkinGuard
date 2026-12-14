"""Generate MICCAI / IEEE TMI style publication evidence figures for SkinGuard Phase 10."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

PROJECT = Path(__file__).resolve().parents[1]
PHASE10 = PROJECT / "phase10"

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "ViT_Raw_P0": "#7F7F7F",
    "ViT_TTA_Bal": "#CC79A7",
    "Numeric_Stack": "#56B4E9",
    "VLM_CaseRAG": "#E69F00",
    "Selective_VLM_UncertainOrDark": "#009E73",
    "Fusion_Num_VLM_FairCal": "#0072B2",
    "Fusion_SoftGate_pDark": "#D55E00",
}

LABELS = {
    "ViT_Raw_P0": "ViT_Raw_P0",
    "ViT_TTA_Bal": "ViT_TTA_Bal",
    "Numeric_Stack": "Numeric_Stack",
    "VLM_CaseRAG": "VLM_CaseRAG",
    "Selective_VLM_UncertainOrDark": "Selective_VLM",
    "Fusion_Num_VLM_FairCal": "Fusion_Num_VLM_FairCal",
    "Fusion_SoftGate_pDark": "Fusion_SoftGate_pDark",
}


def setup_rcparams():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Microsoft YaHei", "Arial"],
        "axes.unicode_minus": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#222222",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "grid.linestyle": "--",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.2,
        "legend.fontsize": 8.3,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    })


def _load_inputs():
    pred_df = pd.read_csv(PHASE10 / "cv5_651_predictions.csv")
    sum_df = pd.read_csv(PHASE10 / "cv5_651_summary.csv").set_index("arm")
    bd_df = pd.read_csv(PHASE10 / "cv5_651_skin_tone_breakdown.csv")
    cv_diag = json.loads((PHASE10 / "cv5_651_diagnostics.json").read_text(encoding="utf-8"))
    cal_diag = json.loads((PHASE10 / "cal45_diagnostics.json").read_text(encoding="utf-8"))
    return pred_df, sum_df, bd_df, cv_diag, cal_diag


def plot_fig1_roc_pr_bootstrap(pred_df, sum_df, cv_diag):
    fig, axes = plt.subplots(
        1, 3, figsize=(17.2, 5.2),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.42], "wspace": 0.30},
    )
    y = pred_df["malignant"].astype(int).to_numpy()
    arms = [
        "ViT_Raw_P0",
        "Numeric_Stack",
        "VLM_CaseRAG",
        "Fusion_Num_VLM_FairCal",
        "Fusion_SoftGate_pDark",
    ]
    styles = {
        "ViT_Raw_P0": {"ls": "--", "lw": 1.6},
        "Numeric_Stack": {"ls": "-.", "lw": 1.8},
        "VLM_CaseRAG": {"ls": ":", "lw": 1.9},
        "Fusion_Num_VLM_FairCal": {"ls": "-", "lw": 2.3},
        "Fusion_SoftGate_pDark": {"ls": "-", "lw": 2.3},
    }

    # (a) ROC
    ax = axes[0]
    for arm in arms:
        scores = pred_df[f"prob_{arm}"].to_numpy()
        fpr, tpr, _ = roc_curve(y, scores)
        auc_val = float(sum_df.loc[arm, "auroc"])
        ax.plot(
            fpr, tpr,
            color=PALETTE[arm], linestyle=styles[arm]["ls"], linewidth=styles[arm]["lw"],
            label=f"{LABELS[arm]} ({auc_val:.3f})",
        )
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.9, ls="--")
    ax.axvline(0.20, color="#444444", lw=1.0, ls=":")
    ax.text(0.218, 0.87, "Spec = 80%\n(FPR = 0.20)", fontsize=8.3, color="#333333")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("(a) ROC Curves (DDI N=651, 5-fold OOF)", fontweight="bold", pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")

    # (b) PR Curve
    ax = axes[1]
    prev = float(y.mean())
    for arm in arms:
        scores = pred_df[f"prob_{arm}"].to_numpy()
        prec, rec, _ = precision_recall_curve(y, scores)
        ap_val = float(sum_df.loc[arm, "auprc"])
        ax.plot(
            rec, prec,
            color=PALETTE[arm], linestyle=styles[arm]["ls"], linewidth=styles[arm]["lw"],
            label=f"{LABELS[arm]} ({ap_val:.3f})",
        )
    ax.axhline(prev, color="#666666", lw=0.9, ls="--")
    ax.text(0.03, prev + 0.022, f"Prevalence = {prev:.3f}", fontsize=8.3, color="#555555")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.15, 1.03)
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title("(b) Precision-Recall Curves (N=651)", fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")

    # (c) Paired Bootstrap Forest Plot
    ax = axes[2]
    boot = cv_diag["paired_bootstrap_2000"]
    pairs = [
        ("VLM_CaseRAG_vs_Numeric_Stack_kNN", "VLM_CaseRAG vs\nNumeric_Stack_kNN"),
        ("Fusion_SoftGate_pDark_vs_Numeric_Stack", "SoftGate_pDark vs\nNumeric_Stack"),
        ("Fusion_SoftGate_pDark_vs_ViT_Raw_P0", "SoftGate_pDark vs\nViT_Raw_P0"),
        ("Fusion_Num_VLM_vs_Numeric_Stack", "Fusion_Num_VLM vs\nNumeric_Stack"),
    ]
    ys = np.arange(len(pairs))
    ax.axvline(0.0, color="#333333", lw=1.0, ls="--")

    for i, (key, _) in enumerate(pairs):
        rec = boot[key]
        d_auc = rec["auroc_delta_obs"]
        ci_auc = rec["auroc_delta_ci95"]
        w_auc = rec["auroc_win_rate"] * 100.0
        d_ap = rec["auprc_delta_obs"]
        ci_ap = rec["auprc_delta_ci95"]
        w_ap = rec["auprc_win_rate"] * 100.0

        y_auc = ys[i] + 0.16
        y_ap = ys[i] - 0.16
        ax.errorbar(
            d_auc, y_auc,
            xerr=[[d_auc - ci_auc[0]], [ci_auc[1] - d_auc]],
            fmt="o", color="#0072B2", markersize=6.0, elinewidth=1.8, capsize=3.5,
            label="ΔAUROC (95% CI)" if i == 0 else None,
        )
        ax.errorbar(
            d_ap, y_ap,
            xerr=[[d_ap - ci_ap[0]], [ci_ap[1] - d_ap]],
            fmt="s", color="#D55E00", markersize=5.8, elinewidth=1.8, capsize=3.5,
            label="ΔAUPRC (95% CI)" if i == 0 else None,
        )
        ax.text(
            max(ci_auc[1], 0.0) + 0.007, y_auc,
            f"{d_auc:+.4f} ({w_auc:.1f}%)", va="center", fontsize=8.1, color="#005588",
        )
        ax.text(
            max(ci_ap[1], 0.0) + 0.007, y_ap,
            f"{d_ap:+.4f} ({w_ap:.1f}%)", va="center", fontsize=8.1, color="#A84300",
        )

    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for _, lbl in pairs], fontsize=8.8)
    ax.set_xlim(-0.095, 0.255)
    ax.set_ylim(-0.55, len(pairs) - 0.35)
    ax.set_xlabel("Paired Difference (ΔMetric, 2,000 Bootstraps)")
    ax.set_title("(c) Paired Bootstrap 95% CI & Win Rate", fontweight="bold", pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")

    fig.subplots_adjust(left=0.05, right=0.985, top=0.89, bottom=0.14)
    out = PHASE10 / "fig1_roc_pr_bootstrap.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _find_spec80_threshold(y_true, scores):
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
                best = (key, float(thr))
    return best[1]


def plot_fig2_fairness_dumbbell_calibration(pred_df, sum_df, bd_df):
    fig, axes = plt.subplots(
        1, 3, figsize=(17.8, 5.5),
        gridspec_kw={"width_ratios": [1.18, 1.15, 1.0], "wspace": 0.30},
    )

    # (a) Fitzpatrick Sensitivity Dumbbell
    ax = axes[0]
    sub = bd_df[bd_df["strata_by"] == "skin_tone"]
    db_arms = [
        "ViT_Raw_P0",
        "Numeric_Stack",
        "Selective_VLM_UncertainOrDark",
        "Fusion_Num_VLM_FairCal",
    ]
    db_ylabels = [
        "ViT_Raw_P0",
        "Numeric_Stack",
        "Selective_VLM",
        "Fusion_Num_VLM\n_FairCal",
    ]
    tone_colors = {"12": "#56B4E9", "34": "#E69F00", "56": "#0072B2"}
    tone_markers = {"12": "o", "34": "s", "56": "D"}
    tone_names = {"12": "FST I-II", "34": "FST III-IV", "56": "FST V-VI"}
    ys = np.arange(len(db_arms))

    for idx, arm in enumerate(db_arms):
        rows = sub[sub["arm"] == arm].set_index(sub[sub["arm"] == arm]["group"].astype(str))
        vals = [float(rows.loc[g, "sens_at_spec80"]) for g in ("12", "34", "56")]
        gap = float(rows.loc["12", "max_min_gap"]) * 100.0
        ax.plot([min(vals), max(vals)], [ys[idx], ys[idx]], color="#9aa0a6", lw=2.4, zorder=1)
        for g, v in zip(("12", "34", "56"), vals):
            ax.scatter(
                v, ys[idx],
                color=tone_colors[g], marker=tone_markers[g], s=68,
                edgecolor="#222222", linewidth=0.7, zorder=3,
                label=tone_names[g] if idx == 0 else None,
            )
        ax.text(
            0.708, ys[idx], f"Gap: {gap:.2f}%",
            va="center", fontsize=8.8, fontweight="bold" if idx == 3 else "normal",
            color="#0072B2" if idx == 3 else "#333333",
        )

    ax.set_yticks(ys)
    ax.set_yticklabels(db_ylabels, fontsize=9.0)
    ax.set_xlim(0.47, 0.815)
    ax.set_ylim(-0.55, len(db_arms) - 0.15)
    ax.set_xlabel("Sensitivity at Spec≥80%")
    ax.set_title("(a) Per-Tone Sensitivity Span (N=651)", fontweight="bold", pad=8)
    ax.legend(
        loc="upper center", ncol=3, columnspacing=0.9, handletextpad=0.3,
        frameon=True, facecolor="white", framealpha=0.94, edgecolor="#dddddd",
    )

    # (b) Per-Tone Acc@Spec80 and Sens@Spec80 Grouped Bars
    ax = axes[1]
    bar_arms = ["ViT_Raw_P0", "Numeric_Stack", "Fusion_Num_VLM_FairCal"]
    tones = [("12", "FST I-II\n(n=204)"), ("34", "FST III-IV\n(n=240)"), ("56", "FST V-VI\n(n=207)")]
    x = np.arange(len(tones))
    width = 0.25

    for m_idx, arm in enumerate(bar_arms):
        y_true = pred_df["malignant"].astype(int).to_numpy()
        scores = pred_df[f"score_{arm}"].to_numpy()
        thresh = _find_spec80_threshold(y_true, scores)
        preds = (scores >= thresh).astype(int)
        skin_vals = pred_df["skin_tone"].astype(str).to_numpy()

        accs, senss = [], []
        for g, _ in tones:
            mask = skin_vals == g
            yt = y_true[mask]
            yp = preds[mask]
            accs.append(float((yt == yp).mean()) * 100.0)
            senss.append(float(yp[yt == 1].mean()) * 100.0)

        xpos = x + (m_idx - 1) * width
        color = PALETTE[arm]
        ax.bar(
            xpos, accs, width=width * 0.88,
            color=color, alpha=0.24, edgecolor=color, linewidth=1.1,
        )
        ax.bar(
            xpos, senss, width=width * 0.56,
            color=color, alpha=0.95, edgecolor="#222222", linewidth=0.6,
            label=LABELS[arm],
        )
        for bx, a_val, s_val in zip(xpos, accs, senss):
            ax.text(bx, a_val + 1.0, f"{a_val:.1f}", ha="center", va="bottom", fontsize=7.4, color="#333333")
            ax.text(bx, s_val - 4.0, f"{s_val:.1f}", ha="center", va="top", fontsize=7.2, color="#ffffff", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([t[1] for t in tones], fontsize=9.0)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) Acc (outline) & Sens (solid) @Spec80", fontweight="bold", pad=8)
    ax.legend(
        loc="upper center", ncol=2, columnspacing=1.0,
        frameon=True, facecolor="white", framealpha=0.94, edgecolor="#dddddd",
    )

    # (c) Calibration Reliability Diagram (8 quantile bins)
    ax = axes[2]
    cal_arms = ["ViT_Raw_P0", "ViT_TTA_Bal", "Numeric_Stack", "Fusion_Num_VLM_FairCal"]
    y_true = pred_df["malignant"].astype(int).to_numpy()
    ax.plot([0, 0.85], [0, 0.85], color="#888888", lw=1.0, ls="--", label="Perfect calibration")

    for arm in cal_arms:
        probs = pred_df[f"prob_{arm}"].to_numpy()
        edges = np.quantile(probs, np.linspace(0.0, 1.0, 9))
        edges[0] -= 1e-6
        edges[-1] += 1e-6
        bin_idx = np.digitize(probs, edges[1:-1])
        mean_p, frac_y = [], []
        for b in range(8):
            m = bin_idx == b
            if np.any(m):
                mean_p.append(float(probs[m].mean()))
                frac_y.append(float(y_true[m].mean()))
        brier = float(sum_df.loc[arm, "brier"])
        ax.plot(
            mean_p, frac_y,
            marker="o", markersize=4.8, linewidth=1.8,
            color=PALETTE[arm],
            label=f"{LABELS[arm]} (Brier={brier:.3f})",
        )

    ax.set_xlim(0.0, 0.85)
    ax.set_ylim(0.0, 0.85)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Malignancy Fraction")
    ax.set_title("(c) Reliability Diagram (8 Quantile Bins)", fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")

    fig.subplots_adjust(left=0.105, right=0.985, top=0.89, bottom=0.14)
    out = PHASE10 / "fig2_fairness_dumbbell_calibration.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_fig3_mechanism_ablation(sum_df, cal_diag):
    fig, axes = plt.subplots(
        1, 2, figsize=(15.0, 5.2),
        gridspec_kw={"width_ratios": [1.30, 1.0], "wspace": 0.28},
    )

    # (a) Case-RAG Retrieval Strategy (cal-45) + Preprocessing Crop Ablation (n=30)
    ax = axes[0]
    cal_auroc = cal_diag["auroc_cal45"]
    left_labels = [
        "ZeroShot\nCrop",
        "CaseRAG\ntop4",
        "CaseRAG\nsame_tone",
        "CaseRAG\n2m2b",
        "Fusion\n(2m2b)",
    ]
    left_vals = [
        float(cal_auroc["VLM_ZeroShot_Crop"]["overall"]),
        0.7156,  # recorded cal-45 ablation for top4
        0.7456,  # recorded cal-45 ablation for same_tone_2plus2
        float(cal_auroc["VLM_CaseRAG"]["overall"]),
        float(cal_auroc["Fusion_Cal45_LogReg_OOF"]["overall"]),
    ]
    left_colors = ["#9aa0a6", "#56B4E9", "#E69F00", "#009E73", "#0072B2"]

    right_labels = ["Fixed\n[0.08..0.92]", "LooseBBox\n(+25%)"]
    right_vals = [0.8571, 0.7196]  # recorded 30-case cal-45 bbox ablation
    right_colors = ["#0072B2", "#D55E00"]

    x_left = np.arange(len(left_labels))
    x_right = np.array([5.6, 6.7])

    b1 = ax.bar(x_left, left_vals, width=0.62, color=left_colors, edgecolor="#222222", linewidth=0.7)
    b2 = ax.bar(x_right, right_vals, width=0.62, color=right_colors, edgecolor="#222222", linewidth=0.7)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")

    ax.axvline(4.8, color="#555555", lw=1.1, ls="--")
    ax.text(2.0, 0.935, "Retrieval Strategy (cal-45)", ha="center", fontsize=9.3, fontweight="bold", color="#222222")
    ax.text(6.15, 0.935, "Crop Ablation (n=30)", ha="center", fontsize=9.3, fontweight="bold", color="#222222")

    ax.set_xticks(np.concatenate([x_left, x_right]))
    ax.set_xticklabels(left_labels + right_labels, fontsize=8.5)
    ax.set_ylim(0.50, 0.98)
    ax.set_ylabel("AUROC")
    ax.set_title("(a) Case-RAG Retrieval & Crop Ablation", fontweight="bold", pad=8)

    # (b) API Cost-Performance Pareto Frontier (N=651)
    ax = axes[1]
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.spines["right"].set_linewidth(0.8)
    ax_r.spines["right"].set_color("#D55E00")
    ax_r.grid(False)

    pareto_arms = [
        "Numeric_Stack",
        "Selective_VLM_UncertainOrDark",
        "Fusion_Num_VLM_FairCal",
        "Fusion_SoftGate_pDark",
    ]
    calls = [int(sum_df.loc[a, "api_calls"]) for a in pareto_arms]
    aurocs = [float(sum_df.loc[a, "auroc"]) for a in pareto_arms]
    auprcs = [float(sum_df.loc[a, "auprc"]) for a in pareto_arms]

    # Frontier lines connecting cost tiers (0 -> 650 -> 1302 max)
    tier_calls = [0, 650, 1302]
    tier_auc = [aurocs[0], aurocs[1], max(aurocs[2], aurocs[3])]
    tier_ap = [auprcs[0], auprcs[1], max(auprcs[2], auprcs[3])]
    ax.plot(tier_calls, tier_auc, color="#0072B2", lw=1.9, ls="-", label="AUROC Frontier")
    ax_r.plot(tier_calls, tier_ap, color="#D55E00", lw=1.9, ls="--", label="AUPRC Frontier")

    # Individual points with small x jitter at 1302 so markers stay distinct
    x_auc = [0, 650, 1275, 1329]
    x_ap = [0, 650, 1275, 1329]
    for xi, yi in zip(x_auc, aurocs):
        ax.scatter(xi, yi, color="#0072B2", marker="o", s=64, edgecolor="#222222", linewidth=0.7, zorder=4)
    for xi, yi in zip(x_ap, auprcs):
        ax_r.scatter(xi, yi, color="#D55E00", marker="s", s=58, edgecolor="#222222", linewidth=0.7, zorder=4)

    ax.annotate("Numeric_Stack\n(0 calls, 0.756)", xy=(0, aurocs[0]), xytext=(75, 0.738),
                fontsize=8.1, color="#005588", arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#0072B2"})
    ax.annotate("Selective_VLM\n(650 calls, -50.1% cost,\nAUROC 0.765)", xy=(650, aurocs[1]), xytext=(340, 0.782),
                fontsize=8.1, color="#005588", arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#0072B2"})
    ax.annotate("Fusion_Num_VLM_FairCal\n(1302 calls, AUROC 0.782,\nSens 64.5%)", xy=(1275, aurocs[2]), xytext=(790, 0.741),
                fontsize=8.1, color="#005588", arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#0072B2"})
    ax_r.annotate("Fusion_SoftGate_pDark\n(1302 calls, AP 0.607)", xy=(1329, auprcs[3]), xytext=(790, 0.615),
                  fontsize=8.1, color="#A84300", arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#D55E00"})

    ax.set_xlim(-120, 1460)
    ax.set_xticks([0, 650, 1302])
    ax.set_xticklabels(["0\n(Vision Only)", "650\n(Selective -50.1%)", "1302\n(Full CaseRAG)"], fontsize=8.5)
    ax.set_ylim(0.72, 0.81)
    ax_r.set_ylim(0.50, 0.63)
    ax.set_xlabel("Total VLM API Calls (DDI N=651, 5-fold)")
    ax.set_ylabel("AUROC", color="#0072B2")
    ax_r.set_ylabel("AUPRC (AP)", color="#D55E00")
    ax.tick_params(axis="y", colors="#0072B2")
    ax_r.tick_params(axis="y", colors="#D55E00")
    ax.set_title("(b) API Cost-Performance Pareto Frontier", fontweight="bold", pad=8)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")

    fig.subplots_adjust(left=0.055, right=0.935, top=0.88, bottom=0.15)
    out = PHASE10 / "fig3_mechanism_ablation.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main():
    setup_rcparams()
    pred_df, sum_df, bd_df, cv_diag, cal_diag = _load_inputs()
    f1 = plot_fig1_roc_pr_bootstrap(pred_df, sum_df, cv_diag)
    f2 = plot_fig2_fairness_dumbbell_calibration(pred_df, sum_df, bd_df)
    f3 = plot_fig3_mechanism_ablation(sum_df, cal_diag)
    for f in (f1, f2, f3):
        print(f"Generated: {f}")


if __name__ == "__main__":
    main()
