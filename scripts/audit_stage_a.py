"""Audit Stage A predictions: separate shared fibroblast stress shift from perturbation-specific signal."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cache_utils import load_cache_npz

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")


def main() -> None:
    de = pd.read_csv(BASE / "data/geo_oi/GSE163812_de_summary.csv").set_index("gene")
    oi_sig = de["log2fc_oi_vs_wt"]
    xbp_sig = de["log2fc_xbp1_rescue_in_oi"]

    done = [json.loads(line) for line in open(BASE / "results/study1_predictions.jsonl") if line.strip()]
    for ds in ("rpe1", "parse"):
        sub = [r for r in done if r["stage"] == "A" and r["dataset"] == ds]
        vecs, lfc_vecs = [], []
        genes = None
        for r in sub:
            rid = r["run_id"]
            arr = load_cache_npz(BASE / "results/study1_lfc_cache" / f"{rid}.npz")
            genes = arr["genes"].tolist()
            vecs.append(arr["residual_vec"])
            lfc_vecs.append(arr["pred_lfc"])
        mat = np.vstack(vecs)
        lfc_mat = np.vstack(lfc_vecs)
        mean_vec = mat.mean(axis=0)
        mean_lfc = lfc_mat.mean(axis=0)
        g2i = {g: i for i, g in enumerate(genes)}
        shared_g = [g for g in oi_sig.index if g in g2i]
        shared_idx = np.array([g2i[g] for g in shared_g])
        y_oi = oi_sig.loc[shared_g].values
        y_xbp = xbp_sig.loc[shared_g].values

        print(f"\n=== Decoder {ds} (n={len(sub)}) ===")
        mean_shared = mean_vec[shared_idx]
        nz_m = np.abs(mean_shared) > 1e-6
        rm, pm = stats.spearmanr(mean_shared[nz_m], y_oi[nz_m])
        print(f"  Shared residual mean vs OI_vs_WT: r={rm:+.4f}, p={pm:.2e} (n_nz={nz_m.sum()})")
        rlm, plm = stats.spearmanr(mean_lfc[shared_idx], y_oi)
        print(f"  Shared pred_lfc mean vs OI_vs_WT (all {len(shared_g)} genes): r={rlm:+.4f}, p={plm:.2e}")

        for i, r in enumerate(sub):
            lbl = r["label"]
            cent = (mat[i] - mean_vec)[shared_idx]
            mask = np.abs(mat[i][shared_idx]) > 1e-6
            # Also evaluate over the union of nonzero genes in this decoder
            union_mask = np.abs(mat).max(axis=0)[shared_idx] > 1e-6
            rc_oi, pc_oi = stats.spearmanr(cent[union_mask], y_oi[union_mask])
            rc_xbp, pc_xbp = stats.spearmanr(cent[union_mask], y_xbp[union_mask])
            rl_oi, pl_oi = stats.spearmanr((lfc_mat[i] - mean_lfc)[shared_idx], y_oi)
            print(
                f"  {lbl:10s} | union_cent_OI={rc_oi:+.4f} (p={pc_oi:.2e}) | "
                f"union_cent_XBP1={rc_xbp:+.4f} (p={pc_xbp:.2e}) | full_cent_lfc_OI={rl_oi:+.4f} (p={pl_oi:.2e})"
            )


if __name__ == "__main__":
    main()
