"""Rigorous post-inference statistical analysis for Study 1 (Cross-Modality OI Phenocopy & Rescue).

Separates shared baseline-fibroblast perturbation shifts from perturbation-specific
(mean-centered) transcriptional signatures, computes empirical CMap connectivity scores
with 1,000-permutation p-values and BH-FDR across three human OI GEO cohorts
(GSE163812, GSE160207, GSE157587), builds the 47x22 cross-modality phenocopy/rescue
matrix, and checks Stage C replicate/dose/combination synergy metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cache_utils import load_cache_npz

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
GEO_DIR = BASE / "data" / "geo_oi"
RES_DIR = BASE / "results"
CACHE_DIR = RES_DIR / "study1_lfc_cache"


OI_HALLMARK_MODULES = {
    "TGFb_Fibrosis": ["TGFBR1", "TGFBR2", "SMAD3", "SMAD2", "SERPINE1", "CCN2", "POSTN", "LTBP1", "MMP2", "ACTA2"],
    "ER_Folding_Chaperones": ["HSPA5", "HSP90B1", "CALR", "CANX", "P4HB", "PDIA4", "DNAJB9", "P3H1", "CRTAP", "SERPINH1", "FKBP10"],
    "UPR_Apoptosis_ISR": ["DDIT3", "ATF4", "PPP1R15A", "TRIB3", "ERN1", "EIF2AK3"],
    "Osteo_Wnt_ECM": ["COL1A1", "COL1A2", "RUNX2", "SP7", "ALPL", "BGLAP", "SPP1", "CTNNB1", "LRP5", "PLOD2"],
    "Osteoimmune_Inflamm": ["IL6", "CCL2", "IL33", "TNF", "IL1B", "CXCL8", "NFKBIA", "TNFSF11", "SFRP1"],
}


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    fdr = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        fdr[i] = val
        prev = val
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(fdr, 0.0, 1.0)
    return out


def cmap_connectivity(
    vec: np.ndarray,
    g2i: dict[str, int],
    up_set: list[str],
    dn_set: list[str],
    n_perm: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Signed connectivity score: mean(vec[up]) - mean(vec[dn]) with fast vectorized permutation p-value."""
    up_idx = [g2i[g] for g in up_set if g in g2i]
    dn_idx = [g2i[g] for g in dn_set if g in g2i]
    if not up_idx or not dn_idx:
        return 0.0, 1.0
    obs = float(vec[up_idx].mean() - vec[dn_idx].mean())
    rng = np.random.default_rng(seed)
    n_u, n_d = len(up_idx), len(dn_idx)
    idx_mat = rng.integers(0, len(vec), size=(n_perm, n_u + n_d))
    null_vals = vec[idx_mat[:, :n_u]].mean(axis=1) - vec[idx_mat[:, n_u:]].mean(axis=1)
    p = float((np.sum(np.abs(null_vals) >= abs(obs)) + 1) / (n_perm + 1))
    return obs, p


def load_stage_records() -> list[dict]:
    records = []
    seen = set()
    with open(RES_DIR / "study1_predictions.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec["run_id"] not in seen and (CACHE_DIR / f"{rec['run_id']}.npz").exists():
                    seen.add(rec["run_id"])
                    records.append(rec)
    return records


def main() -> None:
    records = load_stage_records()
    de_fib = pd.read_csv(GEO_DIR / "GSE163812_de_summary.csv").set_index("gene")
    de_bld = pd.read_csv(GEO_DIR / "GSE160207_de_summary.csv").set_index("gene")
    de_msc = pd.read_csv(GEO_DIR / "GSE157587_de_summary.csv").set_index("gene")
    drugs_meta = pd.read_csv(BASE / "data" / "oi_drug_library.csv").set_index("drug_name")

    # Top 150 UP and DOWN empirical DEGs (p < 0.05) for CMap connectivity
    sig_fib = de_fib[de_fib["pval_oi_vs_wt"] < 0.05]
    oi_up_150 = sig_fib.sort_values("log2fc_oi_vs_wt", ascending=False).head(150).index.tolist()
    oi_dn_150 = sig_fib.sort_values("log2fc_oi_vs_wt", ascending=True).head(150).index.tolist()

    sig_xbp = de_fib[de_fib["pval_xbp1_rescue_in_oi"] < 0.05]
    xbp_up_150 = sig_xbp.sort_values("log2fc_xbp1_rescue_in_oi", ascending=False).head(150).index.tolist()
    xbp_dn_150 = sig_xbp.sort_values("log2fc_xbp1_rescue_in_oi", ascending=True).head(150).index.tolist()

    sig_bld = de_bld[de_bld["pval_oi_blood"] < 0.05]
    bld_up_150 = sig_bld.sort_values("log2fc_oi_blood_vs_ctrl", ascending=False).head(150).index.tolist()
    bld_dn_150 = sig_bld.sort_values("log2fc_oi_blood_vs_ctrl", ascending=True).head(150).index.tolist()

    sig_msc = de_msc[de_msc["pval_terceloi_paired"] < 0.05]
    msc_up_150 = sig_msc.sort_values("delta_terceloi_v2_vs_basal", ascending=False).head(150).index.tolist()
    msc_dn_150 = sig_msc.sort_values("delta_terceloi_v2_vs_basal", ascending=True).head(150).index.tolist()

    # Load all residual vectors and compute decoder-specific group means (for Stage A rpe1, Stage A parse, Stage B tahoe)
    raw_vecs: dict[str, np.ndarray] = {}
    genes_by_ds: dict[str, list[str]] = {}
    for rec in records:
        rid = rec["run_id"]
        arr = load_cache_npz(CACHE_DIR / f"{rid}.npz")
        raw_vecs[rid] = arr["residual_vec"].astype(np.float64)
        genes_by_ds[rec["dataset"]] = arr["genes"].tolist()

    # Group means for centering perturbation-specific signal
    stage_a_rpe1 = [raw_vecs[r["run_id"]] for r in records if r["stage"] == "A" and r["dataset"] == "rpe1"]
    stage_a_parse = [raw_vecs[r["run_id"]] for r in records if r["stage"] == "A" and r["dataset"] == "parse"]
    stage_b_tahoe = [raw_vecs[r["run_id"]] for r in records if r["stage"] == "B" and r["dataset"] == "tahoe"]

    mean_a_rpe1 = np.mean(stage_a_rpe1, axis=0) if stage_a_rpe1 else None
    mean_a_parse = np.mean(stage_a_parse, axis=0) if stage_a_parse else None
    mean_b_tahoe = np.mean(stage_b_tahoe, axis=0) if stage_b_tahoe else None

    centered_vecs: dict[str, np.ndarray] = {}
    for rec in records:
        rid = rec["run_id"]
        v = raw_vecs[rid]
        if rec["stage"] == "A" and rec["dataset"] == "rpe1" and mean_a_rpe1 is not None:
            centered_vecs[rid] = v - mean_a_rpe1
        elif rec["stage"] == "A" and rec["dataset"] == "parse" and mean_a_parse is not None:
            centered_vecs[rid] = v - mean_a_parse
        elif rec["dataset"] == "tahoe" and mean_b_tahoe is not None:
            centered_vecs[rid] = v - mean_b_tahoe
        else:
            centered_vecs[rid] = v.copy()

    # Build Stage A centered anchor series for cross-modal matching
    a_anchors: dict[str, pd.Series] = {}
    for rec in records:
        if rec["stage"] == "A":
            rid = rec["run_id"]
            gl = genes_by_ds[rec["dataset"]]
            s = pd.Series(centered_vecs[rid], index=gl)
            a_anchors[f"{rec['modality']}:{rec['label']}"] = s[~s.index.duplicated(keep="first")]

    # Score every run
    rows = []
    for rec in records:
        rid = rec["run_id"]
        ds = rec["dataset"]
        gl = genes_by_ds[ds]
        g2i = {g: i for i, g in enumerate(gl)}
        v_raw = raw_vecs[rid]
        v_cent = centered_vecs[rid]

        # Empirical CMap connectivity on centered perturbation-specific vector
        # Note: negative score vs OI_vs_WT = RESCUE (inverts OI signature)
        cmap_oi_fib, p_oi_fib = cmap_connectivity(v_cent, g2i, oi_up_150, oi_dn_150, n_perm=1000, seed=42)
        cmap_xbp, p_xbp = cmap_connectivity(v_cent, g2i, xbp_up_150, xbp_dn_150, n_perm=1000, seed=43)
        cmap_bld, p_bld = cmap_connectivity(v_cent, g2i, bld_up_150, bld_dn_150, n_perm=1000, seed=44)
        cmap_msc, p_msc = cmap_connectivity(v_cent, g2i, msc_up_150, msc_dn_150, n_perm=1000, seed=45)

        # Also Spearman over union of top DEGs against GSE163812
        shared_fib = [g for g in de_fib.index if g in g2i]
        s_idx = np.array([g2i[g] for g in shared_fib])
        r_raw_oi, _ = stats.spearmanr(v_raw[s_idx][np.abs(v_raw[s_idx]) > 1e-6], de_fib.loc[shared_fib, "log2fc_oi_vs_wt"].values[np.abs(v_raw[s_idx]) > 1e-6]) if (np.abs(v_raw[s_idx]) > 1e-6).sum() >= 15 else (0.0, 1.0)
        r_cent_oi, p_cent_oi = stats.spearmanr(v_cent[s_idx], de_fib.loc[shared_fib, "log2fc_oi_vs_wt"].values)
        r_cent_xbp, p_cent_xbp = stats.spearmanr(v_cent[s_idx], de_fib.loc[shared_fib, "log2fc_xbp1_rescue_in_oi"].values)

        # Hallmark module means (raw residuals, direct biological shift)
        mod_means = {}
        for mname, mgenes in OI_HALLMARK_MODULES.items():
            idxs = [g2i[g] for g in mgenes if g in g2i]
            mod_means[f"mod_{mname}"] = float(v_raw[idxs].mean()) if idxs else 0.0

        # Cross-modality similarity against key Stage A centered anchors
        def anchor_cos(akey: str) -> float:
            if akey not in a_anchors:
                return 0.0
            a_s = a_anchors[akey]
            common = [g for g in a_s.index if g in g2i]
            x = np.array([v_cent[g2i[g]] for g in common], dtype=np.float64)
            y = a_s.loc[common].values.astype(np.float64)
            return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

        cos_col1a1 = anchor_cos("crispr:COL1A1")
        cos_col1a2 = anchor_cos("crispr:COL1A2")
        cos_serpinh1 = anchor_cos("crispr:SERPINH1")
        cos_tgfb1 = anchor_cos("cytokine:TGFB1")
        cos_il6 = anchor_cos("cytokine:IL6")
        cos_tnf = anchor_cos("cytokine:TNF")
        cos_tgfbr1_kd = anchor_cos("crispr:TGFBR1")
        cos_smad3_kd = anchor_cos("crispr:SMAD3")
        cos_ddit3_kd = anchor_cos("crispr:DDIT3")
        cos_hspa5_kd = anchor_cos("crispr:HSPA5")

        # Specific key gene raw residuals
        def _rg(g: str) -> float:
            return float(v_raw[g2i[g]]) if g in g2i else 0.0

        # Z-score friendly composite cross-modal OI rescue index (computed robustly later too)
        row_dict = {
            "run_id": rid,
            "stage": rec["stage"],
            "modality": rec["modality"],
            "group": rec["group"],
            "label": rec["label"],
            "dataset": ds,
            "baseline_name": rec["baseline_name"],
            "temperature": rec["temperature"],
            "seed": rec["seed"],
            "n_up": rec["n_up"],
            "n_down": rec["n_down"],
            "cmap_oi_fib_inv": round(-cmap_oi_fib, 5),
            "p_oi_fib": p_oi_fib,
            "cmap_xbp1_pheno": round(cmap_xbp, 5),
            "p_xbp1": p_xbp,
            "cmap_oi_blood_inv": round(-cmap_bld, 5),
            "p_oi_blood": p_bld,
            "cmap_terceloi_pheno": round(cmap_msc, 5),
            "p_terceloi": p_msc,
            "cent_spearman_oi": round(float(r_cent_oi), 5),
            "p_cent_spearman_oi": float(p_cent_oi),
            "cent_spearman_xbp1": round(float(r_cent_xbp), 5),
            "p_cent_spearman_xbp1": float(p_cent_xbp),
            "raw_spearman_oi": round(float(r_raw_oi), 4),
            "cos_inv_COL1A1_KD": round(-cos_col1a1, 4),
            "cos_inv_COL1A2_KD": round(-cos_col1a2, 4),
            "cos_inv_SERPINH1_KD": round(-cos_serpinh1, 4),
            "cos_inv_TGFB1": round(-cos_tgfb1, 4),
            "cos_inv_IL6": round(-cos_il6, 4),
            "cos_inv_TNF": round(-cos_tnf, 4),
            "cos_pheno_TGFBR1_KD": round(cos_tgfbr1_kd, 4),
            "cos_pheno_SMAD3_KD": round(cos_smad3_kd, 4),
            "cos_pheno_DDIT3_KD": round(cos_ddit3_kd, 4),
            "cos_pheno_HSPA5_KD": round(cos_hspa5_kd, 4),
            "res_SMAD3": round(_rg("SMAD3"), 4),
            "res_SERPINE1": round(_rg("SERPINE1"), 4),
            "res_TGFBR1": round(_rg("TGFBR1"), 4),
            "res_HSPA5": round(_rg("HSPA5"), 4),
            "res_HSP90B1": round(_rg("HSP90B1"), 4),
            "res_CALR": round(_rg("CALR"), 4),
            "res_DDIT3": round(_rg("DDIT3"), 4),
            "res_COL1A1": round(_rg("COL1A1"), 4),
            "res_COL1A2": round(_rg("COL1A2"), 4),
            "res_IL6": round(_rg("IL6"), 4),
            **{k: round(val, 5) for k, val in mod_means.items()},
        }
        if rec["label"] in drugs_meta.index:
            dm = drugs_meta.loc[rec["label"]]
            row_dict["pubchem_cid"] = int(dm["pubchem_cid"])
            row_dict["mw"] = float(dm["mw"])
            row_dict["clogp"] = float(dm["clogp"])
            row_dict["oi_prior_status"] = str(dm["oi_prior_status"])
            row_dict["field_origin"] = str(dm["field_origin"])
        else:
            row_dict["pubchem_cid"] = None
            row_dict["mw"] = None
            row_dict["clogp"] = None
            row_dict["oi_prior_status"] = rec.get("oi_prior_status", "")
            row_dict["field_origin"] = rec.get("field_origin", "")
        rows.append(row_dict)

    df = pd.DataFrame(rows)

    # Compute BH-FDR within Stage B drugs and standardized z-score composite Rescue Index
    sb_mask = df["stage"] == "B"
    if sb_mask.sum() > 0:
        for pcol, fcol in [
            ("p_oi_fib", "fdr_oi_fib"),
            ("p_xbp1", "fdr_xbp1"),
            ("p_oi_blood", "fdr_oi_blood"),
            ("p_terceloi", "fdr_terceloi"),
        ]:
            df.loc[sb_mask, fcol] = bh_fdr(df.loc[sb_mask, pcol].values)

        # Standardize components relative to Stage B distribution (z-scores)
        z_cols = [
            "cmap_oi_fib_inv",
            "cmap_xbp1_pheno",
            "cmap_oi_blood_inv",
            "cmap_terceloi_pheno",
            "cos_inv_COL1A1_KD",
            "cos_inv_TGFB1",
            "cos_pheno_TGFBR1_KD",
            "cos_pheno_SMAD3_KD",
        ]
        # Hallmark steering bonus: folding/osteo UP minus TGFb/fibrosis/inflammation DOWN
        hallmark_bal = (
            df["mod_ER_Folding_Chaperones"]
            + df["mod_Osteo_Wnt_ECM"]
            - df["mod_TGFb_Fibrosis"]
            - df["mod_Osteoimmune_Inflamm"]
        )
        df["hallmark_balance"] = hallmark_bal.round(5)

        means = df.loc[sb_mask, z_cols + ["hallmark_balance"]].mean()
        stds = df.loc[sb_mask, z_cols + ["hallmark_balance"]].std().replace(0, 1.0)
        z_mat = (df[z_cols + ["hallmark_balance"]] - means) / stds
        weights = pd.Series({
            "cmap_oi_fib_inv": 1.25,
            "cmap_xbp1_pheno": 1.0,
            "cmap_oi_blood_inv": 0.5,
            "cmap_terceloi_pheno": 0.5,
            "cos_inv_COL1A1_KD": 0.75,
            "cos_inv_TGFB1": 0.75,
            "cos_pheno_TGFBR1_KD": 0.5,
            "cos_pheno_SMAD3_KD": 0.5,
            "hallmark_balance": 1.0,
        })
        df["composite_rescue_z"] = (z_mat.mul(weights).sum(axis=1) / weights.sum()).round(4)

    df.to_csv(RES_DIR / "study1_rigorous_metrics.csv", index=False)

    # Also build Stage B (47 drugs) x Stage A (22 anchors) centered cosine similarity matrix
    sb_rows = df[sb_mask].sort_values("composite_rescue_z", ascending=False)
    sa_rows = df[df["stage"] == "A"]
    if len(sb_rows) > 0 and len(sa_rows) > 0:
        cross_mat = pd.DataFrame(index=sb_rows["label"].tolist(), columns=[f"{r['modality']}:{r['label']}" for _, r in sa_rows.iterrows()], dtype=float)
        for _, rb in sb_rows.iterrows():
            vb = centered_vecs[rb["run_id"]]
            gb = {g: i for i, g in enumerate(genes_by_ds[rb["dataset"]])}
            for _, ra in sa_rows.iterrows():
                col_key = f"{ra['modality']}:{ra['label']}"
                a_s = a_anchors[col_key]
                common = [g for g in a_s.index if g in gb]
                x = np.array([vb[gb[g]] for g in common], dtype=np.float64)
                y = a_s.loc[common].values.astype(np.float64)
                cross_mat.loc[rb["label"], col_key] = round(float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)), 4)
        cross_mat.to_csv(RES_DIR / "study1_cross_modality_cosine_matrix.csv")

    print("=== Rigorous Stage B Drug Rankings (Top 20) ===")
    if sb_mask.sum() > 0:
        cols = [
            "label", "group", "composite_rescue_z", "cmap_oi_fib_inv", "fdr_oi_fib",
            "cmap_xbp1_pheno", "fdr_xbp1", "cos_inv_TGFB1", "mod_TGFb_Fibrosis",
            "mod_ER_Folding_Chaperones", "oi_prior_status",
        ]
        print(sb_rows[cols].head(20).to_string(index=False))
        print("\n=== Bottom 5 ===")
        print(sb_rows[cols].tail(5).to_string(index=False))

    sc_rows = df[df["stage"] == "C"]
    if len(sc_rows) > 0:
        print("\n=== Stage C Robustness / Dose / Combination Summary ===")
        print(sc_rows[["run_id", "modality", "label", "temperature", "seed", "composite_rescue_z", "cmap_oi_fib_inv", "cmap_xbp1_pheno", "mod_TGFb_Fibrosis", "mod_ER_Folding_Chaperones"]].to_string(index=False))


if __name__ == "__main__":
    main()
