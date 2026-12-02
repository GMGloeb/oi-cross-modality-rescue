"""Generate publication-quality figures for Study 1 (Cross-Modality OI Phenocopy & Rescue).

Produces 4 multi-panel figures in manuscript/figures/ (PNG 300 DPI and PDF):
  Fig 1: Empirical Multi-Cohort OI Baseline & CellGemma Stage A Cross-Modality Validation
  Fig 2: 47-Compound Cross-Field OI Rescue Landscape (Waterfall, Class Breakdown & Empirical Inversion)
  Fig 3: Cross-Modality Cosine Matrix (Top Drugs x 22 CRISPR/Cytokine Anchors) & Hallmark Module Heatmap
  Fig 4: Stage C Robustness (T=0.7 Replicates), WT vs OI Contrast, Dose-Response & Combination Synergy
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
GEO_DIR = BASE / "data" / "geo_oi"
RES_DIR = BASE / "results"
FIG_DIR = BASE / "manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})


CLASS_PALETTE = {
    "ER_Chaperone_UPR": "#1b9e77",
    "Autophagy_Proteostasis": "#7570b3",
    "TGFb_Fibrosis_RAAS": "#d95f02",
    "Epigenetic_Chromatin": "#e7298a",
    "Wnt_Bone_Anabolic": "#66a61e",
    "Osteoimmunology_Senolytic": "#e6ab02",
    "Metabolism_Redox_Ferroptosis": "#386cb0",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"Saved {name}.png / .pdf")


def fig1_empirical_and_stage_a(df_metrics: pd.DataFrame) -> None:
    de = pd.read_csv(GEO_DIR / "GSE163812_de_summary.csv").set_index("gene")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: GSE163812 OI_vs_WT vs XBP1s_rescue empirical inversion
    ax = axes[0]
    x = de["log2fc_oi_vs_wt"].values
    y = de["log2fc_xbp1_rescue_in_oi"].values
    ax.scatter(x, y, s=6, alpha=0.22, color="#4a6fa5", rasterized=True)
    ax.axhline(0, color="gray", lw=0.7, ls="--")
    ax.axvline(0, color="gray", lw=0.7, ls="--")
    hl = {
        "TGFBR1": (0.2, 0.2), "SMAD3": (0.2, 0.2), "SERPINE1": (0.2, -0.35),
        "SFRP1": (-1.3, 0.25), "IL33": (-0.9, 0.25), "RUNX2": (-1.5, -0.45),
        "P4HB": (-1.3, 0.18), "P3H1": (-1.2, -0.35), "HSPA5": (0.25, 0.15),
        "DNAJB9": (0.2, -0.1), "ALPL": (0.2, 0.15), "IL6": (0.2, 0.15),
    }
    for g, (dx, dy) in hl.items():
        if g in de.index:
            gx, gy = de.loc[g, "log2fc_oi_vs_wt"], de.loc[g, "log2fc_xbp1_rescue_in_oi"]
            ax.scatter([gx], [gy], s=28, color="#c0392b", zorder=5)
            ax.text(gx + dx, gy + dy, g, fontsize=7.5, fontweight="bold", color="#2c3e50")
    ax.set_xlabel("Empirical OI Disease Shift: log2FC (425S vs. WT)")
    ax.set_ylabel("Empirical XBP1s Rescue: log2FC (425S+XBP1 vs. GFP)")
    ax.set_title("A. GSE163812 Empirical OI vs. XBP1s Rescue\n(Spearman r = -0.191, p = 1.4e-97)")

    # Panel B: Stage A uncentered vs centered XBP1s phenocopy (showing HSPA5 KD activation vs collagen KD)
    ax = axes[1]
    sa = df_metrics[df_metrics["stage"] == "A"].sort_values("cent_spearman_xbp1", ascending=True)
    colors = ["#c0392b" if m == "cytokine" else ("#1b9e77" if v > 0 else "#386cb0") for m, v in zip(sa["modality"], sa["cent_spearman_xbp1"])]
    ax.barh(sa["label"], sa["cent_spearman_xbp1"], color=colors, alpha=0.88)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Perturbation-Specific Correlation w/ XBP1s Rescue")
    ax.set_title("B. Stage A Centered Alignment to XBP1s Rescue\n(CRISPR rpe1 & Cytokine parse)")
    ax.tick_params(axis="y", labelsize=8)

    # Panel C: Stage A predicted SMAD3 and COL1A2 residual shifts
    ax = axes[2]
    sa_s = df_metrics[df_metrics["stage"] == "A"].copy()
    sa_s = sa_s.sort_values("res_SMAD3", ascending=True)
    y_pos = np.arange(len(sa_s))
    ax.barh(y_pos - 0.18, sa_s["res_SMAD3"], height=0.35, label="SMAD3 residual", color="#d95f02")
    ax.barh(y_pos + 0.18, sa_s["res_COL1A2"], height=0.35, label="COL1A2 residual", color="#386cb0")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sa_s["label"], fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Predicted CellGemma Residual Delta")
    ax.set_title("C. Key OI Axis Shifts Across Stage A Anchors")
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    fig.tight_layout()
    save_fig(fig, "fig1_empirical_and_stage_a")


def fig2_drug_rescue_landscape(df_metrics: pd.DataFrame) -> None:
    sb = df_metrics[df_metrics["stage"] == "B"].sort_values("composite_rescue_z", ascending=False).copy()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Ranked Waterfall of all 47 drugs
    ax = axes[0]
    sb_plot = sb.iloc[::-1]
    colors = [CLASS_PALETTE.get(c, "#7f8c8d") for c in sb_plot["group"]]
    ax.barh(sb_plot["label"], sb_plot["composite_rescue_z"], color=colors, edgecolor="none", alpha=0.9)
    ax.axvline(0, color="black", lw=0.8)
    # Mark positive/negative controls
    for idx_y, (_, row) in enumerate(sb_plot.iterrows()):
        status = str(row.get("oi_prior_status", ""))
        if "Positive_Control" in status:
            ax.text(row["composite_rescue_z"] + (0.04 if row["composite_rescue_z"] >= 0 else -0.04), idx_y, "★ Known OI", va="center", ha="left" if row["composite_rescue_z"] >= 0 else "right", fontsize=7, fontweight="bold", color="#2c3e50")
        elif "Negative_Catabolic" in status:
            ax.text(row["composite_rescue_z"] - 0.04, idx_y, "▼ Catabolic Ctrl", va="center", ha="right", fontsize=7, fontweight="bold", color="#c0392b")
    ax.set_xlabel("Composite Cross-Modal OI Rescue Z-Score")
    ax.set_title("A. 47-Compound Cross-Field Screen on Human OI (COL1A1 G425S) Fibroblast")
    ax.tick_params(axis="y", labelsize=7.5)

    # Legend for classes
    handles = [plt.Rectangle((0, 0), 1, 1, color=col, label=cls.replace("_", " ")) for cls, col in CLASS_PALETTE.items()]
    ax.legend(handles=handles, fontsize=7.5, frameon=True, loc="lower right")

    # Panel B: Empirical OI Inversion vs XBP1s Phenocopy scatter
    ax = axes[1]
    for cls, grp in sb.groupby("group"):
        ax.scatter(
            grp["cmap_oi_fib_inv"],
            grp["cmap_xbp1_pheno"],
            s=55,
            color=CLASS_PALETTE.get(cls, "#7f8c8d"),
            label=cls.replace("_", " "),
            alpha=0.88,
            edgecolors="white",
            linewidths=0.6,
        )
    ax.axhline(0, color="gray", lw=0.7, ls="--")
    ax.axvline(0, color="gray", lw=0.7, ls="--")
    ax.set_xlim(-0.0063, 0.0062)
    ax.set_ylim(-0.0048, 0.0112)
    # Non-overlapping curated annotations with point offsets
    ann_offsets = {
        "Panobinostat": (-55, -14),
        "Bortezomib": (-45, 8),
        "Salubrinal": (6, 5),
        "Alendronic acid": (-58, 8),
        "Nintedanib": (-48, 8),
        "ISRIB": (-28, 7),
        "Vorinostat": (-46, -12),
        "Bardoxolone methyl": (-55, 8),
        "Losartan": (-35, 7),
        "4-Phenylbutyrate": (6, 6),
        "Zoledronic acid": (-52, -12),
        "Ceapin-A7": (7, 4),
    }
    sb_idx = sb.set_index("label")
    for lbl, (dx, dy) in ann_offsets.items():
        if lbl in sb_idx.index:
            row = sb_idx.loc[lbl]
            ax.annotate(
                lbl,
                xy=(row["cmap_oi_fib_inv"], row["cmap_xbp1_pheno"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": "#7f8c8d", "lw": 0.6, "alpha": 0.7},
            )
    ax.set_xlabel("Empirical OI Signature Inversion (-CMap GSE163812)")
    ax.set_ylabel("Empirical XBP1s Rescue Phenocopy (+CMap GSE163812)")
    ax.set_title("B. Empirical OI Disease Inversion vs. XBP1s Rescue Alignment")

    fig.tight_layout()
    save_fig(fig, "fig2_drug_rescue_landscape")


def fig3_cross_modality_and_hallmarks(df_metrics: pd.DataFrame) -> None:
    cos_mat = pd.read_csv(RES_DIR / "study1_cross_modality_cosine_matrix.csv", index_col=0)
    sb = df_metrics[df_metrics["stage"] == "B"].sort_values("composite_rescue_z", ascending=False)
    top20 = sb["label"].head(18).tolist() + sb["label"].tail(4).tolist()
    top20 = [x for x in top20 if x in cos_mat.index]

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 7.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel A: Cross-modality cosine similarity heatmap
    sub_cos = cos_mat.loc[top20]
    sns.heatmap(
        sub_cos,
        cmap="RdBu_r",
        center=0.0,
        ax=axes[0],
        cbar_kws={"label": "Centered Residual Cosine Similarity"},
        xticklabels=True,
        yticklabels=True,
    )
    axes[0].set_title("A. Cross-Modality Cosine Matrix (Top/Bottom Drugs vs. 22 CRISPR/Cytokine Anchors)")
    axes[0].tick_params(axis="x", rotation=55, labelsize=7.5)
    axes[0].tick_params(axis="y", labelsize=8)

    # Panel B: Hallmark Module Shifts
    mod_cols = [
        "mod_ER_Folding_Chaperones",
        "mod_Osteo_Wnt_ECM",
        "mod_TGFb_Fibrosis",
        "mod_UPR_Apoptosis_ISR",
        "mod_Osteoimmune_Inflamm",
    ]
    sub_mod = sb.set_index("label").loc[top20, mod_cols]
    sub_mod.columns = ["ER Chaperones", "Osteo/Wnt/ECM", "TGFb/Fibrosis", "UPR Apoptosis", "Osteoimmune"]
    sns.heatmap(
        sub_mod,
        cmap="PiYG",
        center=0.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        ax=axes[1],
        cbar_kws={"label": "Mean Raw Residual Delta"},
    )
    axes[1].set_title("B. Predicted OI Hallmark Pathway Module Shifts")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=30, labelsize=8.5)
    axes[1].tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    save_fig(fig, "fig3_cross_modality_and_hallmarks")


def fig4_stage_c_robustness_synergy(df_metrics: pd.DataFrame) -> None:
    sc = df_metrics[df_metrics["stage"] == "C"].copy()
    sb = df_metrics[df_metrics["stage"] == "B"].copy()
    if len(sc) == 0:
        print("No Stage C rows yet; skipping Fig 4.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Replicate stability (T=0.0 vs T=0.7 seeds 101, 202)
    ax = axes[0]
    reps = sc[sc["modality"] == "drug_replicate"]
    focus = reps["label"].unique().tolist()
    vals_t0, means_t7, stds_t7 = [], [], []
    for lbl in focus:
        v0 = sb.loc[sb["label"] == lbl, "composite_rescue_z"].values
        v7 = reps.loc[reps["label"] == lbl, "composite_rescue_z"].values
        vals_t0.append(v0[0] if len(v0) else 0.0)
        means_t7.append(np.mean(v7))
        stds_t7.append(np.std(v7))
    x = np.arange(len(focus))
    ax.bar(x - 0.18, vals_t0, width=0.35, label="Deterministic (T=0.0)", color="#386cb0")
    ax.bar(x + 0.18, means_t7, yerr=stds_t7, width=0.35, capsize=3, label="Sampled (T=0.7, n=2)", color="#1b9e77")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(focus, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Composite Rescue Z-Score")
    ax.set_title("A. Replicate Stability (T=0.0 vs. T=0.7)")
    ax.legend(frameon=False, fontsize=8)

    # Panel B: OI 425S vs Healthy WT baseline contrast
    ax = axes[1]
    wt_rows = sc[sc["modality"] == "drug_wt_contrast"]
    labels_wt = wt_rows["label"].tolist()
    oi_vals = [sb.loc[sb["label"] == l, "composite_rescue_z"].values[0] for l in labels_wt]
    wt_vals = wt_rows["composite_rescue_z"].tolist()
    x2 = np.arange(len(labels_wt))
    ax.bar(x2 - 0.18, oi_vals, width=0.35, label="OI 425S Fibroblast", color="#d95f02")
    ax.bar(x2 + 0.18, wt_vals, width=0.35, label="Healthy WT Fibroblast", color="#7f8c8d")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x2)
    ax.set_xticklabels(labels_wt, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Composite Rescue Z-Score")
    ax.set_title("B. Disease-State Conditioning (OI vs. WT)")
    ax.legend(frameon=False, fontsize=8)

    # Panel C: Dose titration & Combination Synergy
    ax = axes[2]
    dc = sc[sc["modality"].isin(["drug_dose", "drug_combo"])].copy()
    dc["clean_label"] = dc["label"].str.replace("_", " (").str.replace("uM", " uM)")
    ax.barh(dc["clean_label"], dc["composite_rescue_z"], color=["#7570b3" if m == "drug_dose" else "#e7298a" for m in dc["modality"]])
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlabel("Composite Rescue Z-Score")
    ax.set_title("C. Dose Titration & Dual-Drug Combinations")
    ax.tick_params(axis="y", labelsize=8)
    leg_c = [
        plt.Rectangle((0, 0), 1, 1, color="#7570b3", label="Dose Titration"),
        plt.Rectangle((0, 0), 1, 1, color="#e7298a", label="Dual-Drug Combo"),
    ]
    ax.legend(handles=leg_c, frameon=False, fontsize=8, loc="lower right")

    fig.tight_layout()
    save_fig(fig, "fig4_stage_c_robustness_synergy")


def main() -> None:
    df = pd.read_csv(RES_DIR / "study1_rigorous_metrics.csv")
    fig1_empirical_and_stage_a(df)
    fig2_drug_rescue_landscape(df)
    fig3_cross_modality_and_hallmarks(df)
    fig4_stage_c_robustness_synergy(df)


if __name__ == "__main__":
    main()
