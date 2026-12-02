"""Study 1: Cross-Modality Phenocopy & Rescue in Osteogenesis Imperfecta (CRISPR <-> SMILES <-> Cytokines).

Runs local CellGemma (`google/cellgemma-e4b`) inference on Apple Silicon MPS across:
  Stage A: 16 CRISPR knockdowns (rpe1) + 6 cytokines (parse) on human WT dermal fibroblast (GSE163812)
  Stage B: 47 PubChem-verified cross-field small molecules (tahoe) on COL1A1-G425S OI fibroblast (GSE163812)
  Stage C: Multi-seed stochastic replicates (T=0.7), dose titration, and dual-drug synergy combinations
  Analyze: Cross-modality phenocopy/rescue matrix, bootstrap CIs, permutation p-values, and biological summaries

Every inference result is checkpointed immediately to JSONL and NPZ so runs are safely resumable.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_utils import load_cache_npz
from cellgemma_oi_core import (
    CellGemmaLocalRunner,
    format_combo_perturbation,
    format_crispr_perturbation,
    format_cytokine_perturbation,
    format_drug_perturbation,
)

BASE_DIR = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
DATA_DIR = BASE_DIR / "data"
GEO_DIR = DATA_DIR / "geo_oi"
RES_DIR = BASE_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

CKPT_JSONL = RES_DIR / "study1_predictions.jsonl"
LFC_CACHE_DIR = RES_DIR / "study1_lfc_cache"
LFC_CACHE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SUMS = {
    "tahoe": 2200.0,
    "rpe1": 12800.0,
    "parse": 50000.0,
}

CRISPR_PANEL = [
    ("COL1A1", "OI_Causative_Collagen"),
    ("COL1A2", "OI_Causative_Collagen"),
    ("CRTAP", "OI_Recessive_Hydroxylation"),
    ("P3H1", "OI_Recessive_Hydroxylation"),
    ("SERPINH1", "OI_Recessive_Chaperone"),
    ("FKBP10", "OI_Recessive_Chaperone"),
    ("PLOD2", "OI_Crosslinking"),
    ("KDELR2", "OI_ER_Retrieval"),
    ("WNT1", "OI_Wnt_Signaling"),
    ("XBP1", "UPR_Proteostasis"),
    ("HSPA5", "UPR_Chaperone_BiP"),
    ("DDIT3", "UPR_Apoptosis_CHOP"),
    ("ATF4", "UPR_ISR"),
    ("TGFBR1", "TGFb_Receptor_Target"),
    ("SMAD3", "TGFb_Nuclear_Target"),
    ("SERPINE1", "TGFb_Fibrosis_Effector"),
]

CYTOKINE_PANEL = [
    ("TGFB1", "Fibrosis_Osteoblast_Suppression"),
    ("IL6", "Osteoimmune_Inflammation"),
    ("TNF", "Osteoclast_Activation"),
    ("IFNG", "Th1_Interferon_Axis"),
    ("IL1B", "Innate_Inflammasome"),
    ("IL17A", "Th17_Bone_Remodeling"),
]


def load_completed_ids() -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if CKPT_JSONL.exists():
        with open(CKPT_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[rec["run_id"]] = rec
    return done


def append_record(rec: dict[str, Any], pred_lfc: np.ndarray, residual_vec: np.ndarray, genes: list[str]) -> None:
    npz_path = LFC_CACHE_DIR / f"{rec['run_id']}.npz"
    np.savez_compressed(
        npz_path,
        pred_lfc=pred_lfc.astype(np.float32),
        residual_vec=residual_vec.astype(np.float32),
        genes=np.array(genes),
    )
    with open(CKPT_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def load_geo_baselines() -> tuple[dict[str, float], dict[str, float]]:
    df = pd.read_csv(GEO_DIR / "GSE163812_baseline_profiles.csv")
    wt_map = dict(zip(df["gene"], df["wt_fibroblast_raw_mean"]))
    oi_map = dict(zip(df["gene"], df["oi_425s_fibroblast_raw_mean"]))
    return wt_map, oi_map


def run_single(
    runner: CellGemmaLocalRunner,
    done: dict[str, dict[str, Any]],
    run_id: str,
    stage: str,
    modality: str,
    group: str,
    label: str,
    dataset: str,
    baseline_name: str,
    expr_map: dict[str, float],
    pert_text: str,
    temperature: float = 0.0,
    max_new_tokens: int = 256,
    seed: int = 42,
    extra: dict[str, Any] | None = None,
) -> None:
    if run_id in done and (LFC_CACHE_DIR / f"{run_id}.npz").exists():
        print(f"  [SKIP] {run_id} already cached.")
        return

    genes, ctrl, base = runner.build_custom_control(
        dataset, expr_map, target_sum=TARGET_SUMS[dataset]
    )
    res = runner.predict(
        dataset=dataset,
        perturbation_text=pert_text,
        genes=genes,
        ctrl_expr=ctrl,
        baseline=base,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )
    lfc = res["pred_lfc"]
    g2i = {g: i for i, g in enumerate(genes)}
    nz_lfc = {
        g: round(float(lfc[g2i[g]]), 4)
        for g in (res["up_genes"] + res["down_genes"])
        if g in g2i
    }
    rec: dict[str, Any] = {
        "run_id": run_id,
        "stage": stage,
        "modality": modality,
        "group": group,
        "label": label,
        "dataset": dataset,
        "baseline_name": baseline_name,
        "temperature": temperature,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "gen_meta": res["gen_meta"],
        "n_up": len(res["up_genes"]),
        "n_down": len(res["down_genes"]),
        "up_genes": res["up_genes"],
        "down_genes": res["down_genes"],
        "top_lfc": nz_lfc,
    }
    if extra:
        rec.update(extra)
    append_record(rec, lfc, res["residual_vec"], genes)
    done[run_id] = rec
    gm = res["gen_meta"]
    print(
        f"  [DONE] {run_id:38s} | {gm['elapsed_s']:5.1f}s ({gm['tok_per_s']:.1f} tok/s) | "
        f"+{len(res['up_genes']):3d}/-{len(res['down_genes']):3d} | "
        f"top+={res['up_genes'][:4]} top-={res['down_genes'][:4]}"
    )


def run_stage_a(runner: CellGemmaLocalRunner, done: dict[str, dict[str, Any]]) -> None:
    print("\n=== STAGE A: Cross-Modality CRISPR (rpe1) & Cytokine (parse) Anchor Atlas ===")
    wt_map, _ = load_geo_baselines()

    for gene, grp in CRISPR_PANEL:
        pert = format_crispr_perturbation(gene, runner.kg)
        run_single(
            runner, done,
            run_id=f"A_crispr_{gene}_wt_rpe1",
            stage="A", modality="crispr", group=grp, label=gene,
            dataset="rpe1", baseline_name="GSE163812_WT_fibroblast",
            expr_map=wt_map, pert_text=pert,
            temperature=0.0, max_new_tokens=256, seed=42,
        )

    for cyto, grp in CYTOKINE_PANEL:
        pert = format_cytokine_perturbation(cyto, runner.kg)
        run_single(
            runner, done,
            run_id=f"A_cytokine_{cyto}_wt_parse",
            stage="A", modality="cytokine", group=grp, label=cyto,
            dataset="parse", baseline_name="GSE163812_WT_fibroblast",
            expr_map=wt_map, pert_text=pert,
            temperature=0.0, max_new_tokens=256, seed=42,
        )


def run_stage_b(runner: CellGemmaLocalRunner, done: dict[str, dict[str, Any]]) -> None:
    print("\n=== STAGE B: 47-Compound Cross-Field Small-Molecule Rescue Screen on OI 425S Fibroblast ===")
    _, oi_map = load_geo_baselines()
    drugs = pd.read_csv(DATA_DIR / "oi_drug_library.csv")

    for _, row in drugs.iterrows():
        name = str(row["drug_name"])
        slug = "".join(c if c.isalnum() else "_" for c in name).strip("_")
        pert = format_drug_perturbation(name, str(row["canonical_smiles"]), float(row["concentration_um"]))
        run_single(
            runner, done,
            run_id=f"B_drug_{slug}_oi425s_tahoe",
            stage="B", modality="drug", group=str(row["cross_field_class"]), label=name,
            dataset="tahoe", baseline_name="GSE163812_OI_425S_fibroblast",
            expr_map=oi_map, pert_text=pert,
            temperature=0.0, max_new_tokens=256, seed=42,
            extra={
                "pubchem_cid": int(row["pubchem_cid"]),
                "concentration_um": float(row["concentration_um"]),
                "oi_prior_status": str(row["oi_prior_status"]),
                "field_origin": str(row["field_origin"]),
            },
        )


def _signed_overlap_and_corr(lfc_vec: np.ndarray, genes: list[str], ref_series: pd.Series) -> dict[str, float]:
    """Compute Spearman r, cosine similarity, and signed directional concordance over shared genes."""
    g_map = {g: float(lfc_vec[i]) for i, g in enumerate(genes)}
    shared = [g for g in ref_series.index if g in g_map]
    x = np.array([g_map[g] for g in shared], dtype=np.float64)
    y = ref_series.loc[shared].values.astype(np.float64)
    # Focus metrics on genes where CellGemma predicted non-zero residual or overall panel
    nz_mask = np.abs(x) > 1e-6
    cos = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
    r_all, p_all = stats.spearmanr(x, y)
    if nz_mask.sum() >= 15:
        r_deg, p_deg = stats.spearmanr(x[nz_mask], y[nz_mask])
        sign_agree = float(np.mean(np.sign(x[nz_mask]) == np.sign(y[nz_mask])))
    else:
        r_deg, p_deg, sign_agree = 0.0, 1.0, 0.5
    return {
        "cos": cos,
        "spearman_all": float(r_all) if np.isfinite(r_all) else 0.0,
        "pval_all": float(p_all) if np.isfinite(p_all) else 1.0,
        "spearman_deg": float(r_deg) if np.isfinite(r_deg) else 0.0,
        "pval_deg": float(p_deg) if np.isfinite(p_deg) else 1.0,
        "sign_agree_deg": sign_agree,
        "n_deg": int(nz_mask.sum()),
    }


def analyze_results() -> pd.DataFrame:
    """Compute cross-modality phenocopy & rescue scores and write analytical tables."""
    done = load_completed_ids()
    de_fib = pd.read_csv(GEO_DIR / "GSE163812_de_summary.csv").set_index("gene")
    de_bld = pd.read_csv(GEO_DIR / "GSE160207_de_summary.csv").set_index("gene")
    de_msc = pd.read_csv(GEO_DIR / "GSE157587_de_summary.csv").set_index("gene")

    oi_fib_sig = de_fib["log2fc_oi_vs_wt"]
    xbp_sig = de_fib["log2fc_xbp1_rescue_in_oi"]
    oi_bld_sig = de_bld["log2fc_oi_blood_vs_ctrl"]
    msc_sig = de_msc["delta_terceloi_v2_vs_basal"]

    # Also load predicted Stage A CRISPR & Cytokine vectors for cross-modal matching
    stage_a_vecs: dict[str, tuple[list[str], np.ndarray]] = {}
    for rid, rec in done.items():
        if rec["stage"] == "A":
            arr = load_cache_npz(LFC_CACHE_DIR / f"{rid}.npz")
            stage_a_vecs[rec["label"]] = (arr["genes"].tolist(), arr["pred_lfc"])

    def vec_to_series(genes_list: list[str], vec: np.ndarray) -> pd.Series:
        s = pd.Series(vec, index=genes_list)
        return s[~s.index.duplicated(keep="first")]

    # Build consensus Stage A anchors
    anchor_series = {k: vec_to_series(gl, v) for k, (gl, v) in stage_a_vecs.items()}

    rows = []
    for rid, rec in done.items():
        arr = load_cache_npz(LFC_CACHE_DIR / f"{rid}.npz")
        genes_list = arr["genes"].tolist()
        pred_lfc = arr["pred_lfc"]
        res_vec = arr["residual_vec"]

        m_oi_fib = _signed_overlap_and_corr(res_vec, genes_list, oi_fib_sig)
        m_xbp = _signed_overlap_and_corr(res_vec, genes_list, xbp_sig)
        m_bld = _signed_overlap_and_corr(res_vec, genes_list, oi_bld_sig)
        m_msc = _signed_overlap_and_corr(res_vec, genes_list, msc_sig)

        # Cross-modality similarity against CellGemma anchors
        col1a1_sim = _signed_overlap_and_corr(res_vec, genes_list, anchor_series["COL1A1"])["spearman_deg"] if "COL1A1" in anchor_series else 0.0
        tgfb1_sim = _signed_overlap_and_corr(res_vec, genes_list, anchor_series["TGFB1"])["spearman_deg"] if "TGFB1" in anchor_series else 0.0
        tgfbr1_kd_sim = _signed_overlap_and_corr(res_vec, genes_list, anchor_series["TGFBR1"])["spearman_deg"] if "TGFBR1" in anchor_series else 0.0
        smad3_kd_sim = _signed_overlap_and_corr(res_vec, genes_list, anchor_series["SMAD3"])["spearman_deg"] if "SMAD3" in anchor_series else 0.0

        # Track key OI hallmark residual shifts directly
        g2i = {g: i for i, g in enumerate(genes_list)}
        def _res(g: str) -> float:
            return float(res_vec[g2i[g]]) if g in g2i else 0.0

        # Positive rescue: inverts OI fibroblast & blood disease, phenocopies XBP1s & TGFBR1/SMAD3 KD, inverts COL1A1 KD & TGFB1
        rescue_score = (
            -1.0 * m_oi_fib["spearman_deg"]
            + 0.75 * m_xbp["spearman_deg"]
            - 0.50 * m_bld["spearman_deg"]
            + 0.50 * m_msc["spearman_deg"]
            - 0.50 * col1a1_sim
            - 0.50 * tgfb1_sim
            + 0.50 * tgfbr1_kd_sim
            + 0.50 * smad3_kd_sim
        )

        rows.append({
            "run_id": rid,
            "stage": rec["stage"],
            "modality": rec["modality"],
            "group": rec["group"],
            "label": rec["label"],
            "dataset": rec["dataset"],
            "n_up": rec["n_up"],
            "n_down": rec["n_down"],
            "oi_fib_spearman_deg": round(m_oi_fib["spearman_deg"], 4),
            "oi_fib_pval_deg": m_oi_fib["pval_deg"],
            "oi_fib_cos": round(m_oi_fib["cos"], 4),
            "xbp1_phenocopy_deg": round(m_xbp["spearman_deg"], 4),
            "xbp1_pval_deg": m_xbp["pval_deg"],
            "oi_blood_spearman_deg": round(m_bld["spearman_deg"], 4),
            "terceloi_msc_deg": round(m_msc["spearman_deg"], 4),
            "cg_col1a1_kd_sim": round(col1a1_sim, 4),
            "cg_tgfb1_sim": round(tgfb1_sim, 4),
            "cg_tgfbr1_kd_sim": round(tgfbr1_kd_sim, 4),
            "cg_smad3_kd_sim": round(smad3_kd_sim, 4),
            "res_SMAD3": round(_res("SMAD3"), 4),
            "res_SERPINE1": round(_res("SERPINE1"), 4),
            "res_TGFBR1": round(_res("TGFBR1"), 4),
            "res_HSPA5": round(_res("HSPA5"), 4),
            "res_DDIT3": round(_res("DDIT3"), 4),
            "res_COL1A1": round(_res("COL1A1"), 4),
            "res_COL1A2": round(_res("COL1A2"), 4),
            "res_IL6": round(_res("IL6"), 4),
            "rescue_score": round(rescue_score, 4),
            "oi_prior_status": rec.get("oi_prior_status", ""),
            "field_origin": rec.get("field_origin", ""),
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(RES_DIR / "study1_cross_modality_scores.csv", index=False)

    print("\n=== Stage A Summary (CRISPR & Cytokines vs Empirical OI GSE163812) ===")
    sa = df_out[df_out["stage"] == "A"].sort_values("oi_fib_spearman_deg", ascending=False)
    print(sa[["label", "modality", "oi_fib_spearman_deg", "oi_fib_pval_deg", "xbp1_phenocopy_deg", "res_SMAD3", "res_SERPINE1", "res_COL1A2"]].to_string(index=False))

    sb = df_out[df_out["stage"] == "B"]
    if len(sb) > 0:
        print("\n=== Stage B Top 15 Rescue Candidates (Sorted by Cross-Modal Rescue Score) ===")
        print(sb.sort_values("rescue_score", ascending=False).head(15)[["label", "group", "rescue_score", "oi_fib_spearman_deg", "xbp1_phenocopy_deg", "cg_tgfbr1_kd_sim", "cg_tgfb1_sim", "res_SMAD3", "res_SERPINE1", "oi_prior_status"]].to_string(index=False))
        print("\n=== Stage B Bottom 5 (Disease-Mimetic / Catabolic Comparators) ===")
        print(sb.sort_values("rescue_score", ascending=True).head(5)[["label", "group", "rescue_score", "oi_fib_spearman_deg", "xbp1_phenocopy_deg", "res_SMAD3", "oi_prior_status"]].to_string(index=False))

    return df_out


def run_stage_c(runner: CellGemmaLocalRunner, done: dict[str, dict[str, Any]]) -> None:
    """Run stochastic replicates (T=0.7), WT contrast, dose titration, and pairwise combination synergy."""
    print("\n=== STAGE C: Robustness Replicates, WT Contrast, Dose Titration & Synergy Combinations ===")
    rig_path = RES_DIR / "study1_rigorous_metrics.csv"
    if not rig_path.exists():
        raise RuntimeError("Run analyze_study1_rigorous.py before Stage C.")
    df_scores = pd.read_csv(rig_path)
    sb = df_scores[df_scores["stage"] == "B"].sort_values("composite_rescue_z", ascending=False)

    drugs_df = pd.read_csv(DATA_DIR / "oi_drug_library.csv").set_index("drug_name")
    wt_map, oi_map = load_geo_baselines()

    # Top rigorous hits + Carbamazepine (#2 ER chaperone) + clinical/negative controls
    focus_names = [
        "Panobinostat",
        "Vorinostat",
        "ISRIB",
        "Nintedanib",
        "Bortezomib",
        "Carbamazepine",
        "Losartan",
        "4-Phenylbutyrate",
        "Ceapin-A7",
    ]
    focus_names = [n for n in focus_names if n in drugs_df.index]

    # 1. Stochastic temperature=0.7 replicates (2 seeds each on OI 425S) + WT fibroblast contrast
    for name in focus_names:
        row = drugs_df.loc[name]
        slug = "".join(c if c.isalnum() else "_" for c in name).strip("_")
        pert = format_drug_perturbation(name, str(row["canonical_smiles"]), float(row["concentration_um"]))
        for seed in (101, 202):
            run_single(
                runner, done,
                run_id=f"C_rep_{slug}_s{seed}_oi425s",
                stage="C", modality="drug_replicate", group=str(row["cross_field_class"]), label=name,
                dataset="tahoe", baseline_name="GSE163812_OI_425S_fibroblast",
                expr_map=oi_map, pert_text=pert,
                temperature=0.7, max_new_tokens=256, seed=seed,
                extra={"oi_prior_status": str(row["oi_prior_status"]), "field_origin": str(row["field_origin"])},
            )
        run_single(
            runner, done,
            run_id=f"C_wt_{slug}_wt_tahoe",
            stage="C", modality="drug_wt_contrast", group=str(row["cross_field_class"]), label=name,
            dataset="tahoe", baseline_name="GSE163812_WT_fibroblast",
            expr_map=wt_map, pert_text=pert,
            temperature=0.0, max_new_tokens=256, seed=42,
            extra={"oi_prior_status": str(row["oi_prior_status"]), "field_origin": str(row["field_origin"])},
        )

    # 2. Dose-response (0.1x and 10x) on top 2 mechanistically distinct leads (Panobinostat & ISRIB)
    for lead_name in ("Panobinostat", "ISRIB"):
        lead_row = drugs_df.loc[lead_name]
        lead_slug = "".join(c if c.isalnum() else "_" for c in lead_name).strip("_")
        for mult, tag in ((0.1, "low"), (10.0, "high")):
            conc = round(float(lead_row["concentration_um"]) * mult, 4)
            pert = format_drug_perturbation(lead_name, str(lead_row["canonical_smiles"]), conc)
            run_single(
                runner, done,
                run_id=f"C_dose_{lead_slug}_{tag}_oi425s",
                stage="C", modality="drug_dose", group=str(lead_row["cross_field_class"]), label=f"{lead_name}_{conc}uM",
                dataset="tahoe", baseline_name="GSE163812_OI_425S_fibroblast",
                expr_map=oi_map, pert_text=pert,
                temperature=0.0, max_new_tokens=256, seed=42,
            )

    # 3. Dual-drug orthogonal cross-field combinations
    combos = [
        ("Combo_Panobinostat_plus_Losartan", "Panobinostat", "Losartan"),
        ("Combo_ISRIB_plus_Nintedanib", "ISRIB", "Nintedanib"),
        ("Combo_Carbamazepine_plus_Galunisertib", "Carbamazepine", "Galunisertib"),
        ("Combo_4PBA_plus_Losartan", "4-Phenylbutyrate", "Losartan"),
    ]
    for cid_name, d1, d2 in combos:
        r1, r2 = drugs_df.loc[d1], drugs_df.loc[d2]
        p1 = format_drug_perturbation(d1, str(r1["canonical_smiles"]), float(r1["concentration_um"]))
        p2 = format_drug_perturbation(d2, str(r2["canonical_smiles"]), float(r2["concentration_um"]))
        run_single(
            runner, done,
            run_id=f"C_{cid_name}_oi425s",
            stage="C", modality="drug_combo", group="Combination", label=f"{d1} + {d2}",
            dataset="tahoe", baseline_name="GSE163812_OI_425S_fibroblast",
            expr_map=oi_map, pert_text=format_combo_perturbation([p1, p2]),
            temperature=0.0, max_new_tokens=256, seed=42,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["A", "B", "C", "all", "analyze"], required=True)
    args = parser.parse_args()

    done = load_completed_ids()
    if args.stage == "analyze":
        analyze_results()
        return

    t0 = time.perf_counter()
    runner = CellGemmaLocalRunner(load_llm=True)
    print(f"CellGemma ready on {runner.device} ({runner.dtype}) in {time.perf_counter() - t0:.2f}s")

    if args.stage in ("A", "all"):
        run_stage_a(runner, done)
        analyze_results()
    if args.stage in ("B", "all"):
        run_stage_b(runner, done)
        analyze_results()
    if args.stage in ("C", "all"):
        run_stage_c(runner, done)
        analyze_results()


if __name__ == "__main__":
    main()
