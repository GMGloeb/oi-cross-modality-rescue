# Protocol 1: Cross-Modality Phenocopy & Rescue in Osteogenesis Imperfecta (`CRISPR` $\leftrightarrow$ `SMILES` $\leftrightarrow$ `Cytokines`)

**Project Root:** `/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies`  
**Author / Investigator:** Garrett M. Gloeb, University of Nebraska Medical Center  
**Foundation Model:** `google/cellgemma-e4b` (Apache 2.0, Gemma 4 E4B backbone)  
**Target Hardware:** Local Apple Silicon (`arm64`, 48 GB Unified Memory, PyTorch MPS) or CUDA GPU

---

## 1. Scientific Rationale & Cross-Field Hypothesis

Osteogenesis Imperfecta (OI; "brittle bone disease") is caused primarily by dominant mutations in `COL1A1`/`COL1A2` and recessive defects in collagen prolyl 3-hydroxylation, ER folding, and osteoblast signaling (`CRTAP`, `P3H1`, `PPIB`, `SERPINH1`, `FKBP10`, `KDELR2`, `WNT1`). Rather than acting solely as a passive structural matrix defect, mutant procollagen triggers **chronic ER proteotoxic stress / Unfolded Protein Response (UPR)**, **hyperactive TGF-$\beta$/SMAD3 fibrosis**, **osteoimmune cytokine amplification (`IL6`, `CCL2`, `IL33`)**, and **suppressed osteogenic/Wnt maturation (`RUNX2`, `SFRP1` elevation)**.

Because **CellGemma** encodes **small molecules** (SMILES + dose), **CRISPR knockdowns** (`kg_sentences.json`), and **cytokines** (`GENE` + `kg_sentences.json`) into a **single shared Gemma 4 E4B model** and **ranked residual gene-expression space** (`+GENE` / `-GENE` + Stage 2 `ExpressionDecoder` LFCs), we can perform **cross-modality phenocopy and rescue matching** across normally siloed biomedical fields:
- **Proteostasis / Neurodegeneration $\leftrightarrow$ OI** (chemical chaperones, ISR/GADD34 inhibitors, ER-phagy & proteasome modulators)
- **Cardiorenal / Pulmonary Fibrosis $\leftrightarrow$ OI** (AT1R/TGF-$\beta$ blockers, ALK5 inhibitors, antifibrotics)
- **Oncology Epigenetics / Ferroptosis $\leftrightarrow$ OI** (HDAC/BET inhibitors, NRF2/ferroptosis protectors)
- **Osteoimmunology / Rheumatology $\leftrightarrow$ OI** (JAK inhibitors, senolytics, cytokine neutralization)

---

## 2. Environment & Verification Prerequisites

1. **Python Environment (`.venv`):**
   - Python $\ge$ 3.11 (verified on Python 3.14.0), `torch` (MPS verified), `transformers`, `accelerate`, `safetensors`, `huggingface_hub`, `rdkit`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`.
   - When downloading `google/cellgemma-e4b`, set `HF_HUB_DISABLE_XET=1` if `hf_xet` stalls.
2. **Apple Silicon MPS Settings (Verified):**
   - Load with `AutoModelForCausalLM.from_pretrained("google/cellgemma-e4b", dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="eager").to("mps")` (fallback `torch.float16`).
   - Exact prompt format: `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` with `add_special_tokens=False`, `eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<turn|>")]`.
   - Keep `PREAMBLE` word-for-word per `google/cellgemma-e4b` `README.md`.
3. **Science Skill Compliance (`uv`):**
   - Install `uv` (`~/.local/bin/uv`) and create `.licenses/` notices before querying `PubChem` (SMILES verification), `Open Targets` (`MONDO_0019019`), `Reactome`, `STRING` (`species 9606`), and `PubMed`.
   - **Never** trust unverified SMILES from memory or web summaries; verify every compound via `pubchem_api.py resolve` and canonicalize with RDKit.

---

## 3. Empirical Human OI Grounding Data (NCBI GEO)

Download and preprocess three independent human OI transcriptomic cohorts (`scripts/prepare_geo_oi.py`):
1. **`GSE163812`** (16 samples): Human primary dermal fibroblasts (`WT+GFP`, `WT+XBP1`, `425S+GFP`, `425S+XBP1`; `COL1A1` G425S OI patient vs. healthy donor + empirical `XBP1s` proteostasis rescue).
   - Provides: (i) real human WT and OI G425S baseline profiles for CellGemma conditioning (library-size normalized to `target_sum=1543.0` for single-cell decoders + `log1p`), (ii) empirical $\text{DE}_{\text{OI}}$, and (iii) empirical $\text{DE}_{\text{XBP1s\_rescue}}$.
2. **`GSE160207`** (12 samples): Human OI types I/III/IV (`COL1A1`) vs. healthy whole-blood RNA-seq (systemic immune/blood signature).
3. **`GSE157587`** (20 paired samples): TERCELOI pediatric OI clinical trial (`OI-MSCs` at Basal vs. post-infusion 2nd Visit).

---

## 4. Step-by-Step Execution Pipeline

### Step 4.1 — Build Verified Cross-Field Drug Library (`scripts/build_oi_drug_library.py`)
- Curate ~48 compounds across 7 cross-field therapeutic classes including known OI benchmarks (`4-Phenylbutyrate`, `Losartan`, `Zoledronic acid`, `Alendronic acid`, `Rapamycin`, `Bortezomib`, `TUDCA`), a negative bone-catabolic comparator (`Dexamethasone`), and novel cross-field hypotheses (`ISRIB`, `Sephin1`, `Guanabenz`, `Azoramide`, `Galunisertib`, `Pirfenidone`, `Halofuginone`, `Entinostat`, `JQ1`, `Tideglusib`, `Tofacitinib`, `Bardoxolone methyl`, `Ferrostatin-1`, `Fisetin`, etc.).
- Resolve every compound via `pubchem_api.py` and compute RDKit descriptors (`MW`, `cLogP`, `TPSA`, `HBD`, `HBA`, `RotBonds`).

### Step 4.2 — Stage A: Cross-Modality Genetic & Cytokine Anchor Atlas
Run CellGemma (`google/cellgemma-e4b`) on human `WT` fibroblast (`GSE163812`) and reference `controls_sample.json` anchors:
- **16 CRISPR Knockdowns (`rpe1` decoder, normalized to `target_sum` matched to single-cell scale; plus `k562` anchor check):**
  - Causative OI / ECM-folding genes: `COL1A1`, `COL1A2`, `CRTAP`, `P3H1`, `SERPINH1`, `FKBP10`, `PLOD2`, `KDELR2`, `WNT1`
  - UPR / Proteostasis & Therapeutic Targets: `XBP1`, `HSPA5`, `DDIT3`, `ATF4`, `TGFBR1`, `SMAD3`, `SERPINE1`
- **6 Osteoimmune / Fibrotic Cytokines (`parse` decoder):**
  - `TGFB1`, `IL6`, `TNF`, `IFNG`, `IL1B`, `IL17A`
- **Empirical Validation Gate (Double-Check):**
  - Quantify directional concordance (Spearman $r$, signed gene-set enrichment, and rank-order check on `COL1A2`, `SMAD3`, `TGFBR1`, `SERPINE1`, `HSPA5`) between CellGemma's predicted `COL1A1`/`CRTAP` KD + `TGFB1` cytokine signatures and real human `GSE163812` OI vs. WT differential expression.

### Step 4.3 — Stage B: 48-Compound Cross-Field Small-Molecule Rescue Screen
Run all 48 verified compounds (`Drug name` + `Drug SMILES` + `Concentration`) on the **`425S` OI patient fibroblast baseline** (`GSE163812`) using the `tahoe` single-cell small-molecule decoder (`target_sum=1543.0`, deterministic `temperature=0.0` for primary ranking + `temperature=0.7` multi-seed replicates for top candidates & anchors).
- For every compound $d$, obtain full reconstructed residual and LFC vectors $\Delta_d \in \mathbb{R}^{19,720}$.

### Step 4.4 — Cross-Modality Rescue & Phenocopy Scoring (with Shared-Shift Mean-Centering)
**Critical Calibration Audit:** Because single-cell perturbation decoders emit a shared baseline-fibroblast stress/translation response (`+VEGFA`, `-RPL*`/`-RPS*`, `-FTL`) across perturbations, uncentered residual vectors can correlate spuriously with general disease stress. Always compute **both**:
- **Raw predicted module shifts** ($\overline{\Delta}$ across OI hallmark modules: ER chaperones, TGF-$\beta$/fibrosis, osteogenic/Wnt, osteoimmune), and
- **Mean-centered perturbation-specific residual vectors** ($\tilde{r}_i = r_i - \bar{r}_{\text{decoder}}$) for cross-modality cosine/Spearman similarity and permutation-calibrated CMap connectivity scores ($1,000$ permutations, Benjamini–Hochberg FDR):
1. **Empirical OI Disease Inversion ($R_{\text{emp}}$):** Negative signed connectivity against `GSE163812` ($\text{DE}_{\text{OI}}$) and `GSE160207` ($\text{DE}_{\text{blood}}$).
2. **Empirical XBP1s Rescue Phenocopy ($P_{\text{XBP1s}}$):** Positive signed connectivity with `GSE163812` `425S+XBP1` vs. `425S+GFP` rescue signature and `GSE157587` TERCELOI clinical paracrine response.
3. **Cross-Modality Genetic Rescue & Phenocopy ($P_{\text{CRISPR}}$):** Cosine inversion of centered `COL1A1`/`CRTAP`/`SERPINH1` KD and `TGFB1`/`IL6` cytokine axes, combined with positive alignment to protective `TGFBR1`/`SMAD3`/`DDIT3` knockdowns.
4. **Composite Cross-Modal OI Rescue Z-Score ($Z_{\text{rescue}}$):** Weighted $Z$-score combining all orthogonal empirical, cross-modal, and hallmark module axes.

### Step 4.5 — Multi-Replicate Robustness, Dose-Response & Combination Synergy
For the top 6–8 cross-field drug hits + positive/negative controls (`4-Phenylbutyrate`, `Losartan`, `Dexamethasone`):
- Run **3 stochastic replicates** (`temperature=0.7`, seeds 101/202/303) to quantify generation stability.
- Run **concentration titration** (0.1$\times$, 1$\times$, 10$\times$) and **dual-perturbation combinations** (e.g., top ER-proteostasis modulator + top TGF-$\beta$/fibrosis inhibitor) to test non-additive transcriptional synergy.

### Step 4.6 — External Database Triangulation & Manuscript Assembly
- Submit top consensus rescued/repressed gene sets to **Reactome** (FDR < 0.05) and **STRING** (`species 9606`), cross-reference targets with **Open Targets** (`MONDO_0019019`), and check **PubMed** novelty for top unexpected repurposing candidates.
- Generate publication-grade figures (`.pdf`/`.png`), reproducible CSV/JSON tables, a complete **LaTeX manuscript** (`manuscript/study1_oi_cross_modality_rescue.tex`, Author: Garrett M. Gloeb, University of Nebraska Medical Center), and package everything into `study1_oi_cross_modality_rescue_github.zip`.
