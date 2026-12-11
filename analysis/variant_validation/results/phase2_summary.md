# Variant Effect Validation Summary (Phase 2)

Zero-leakage held-out chromosome fold regressors (`fold_heldout`, primary) and all-genome distilled student (`student`, secondary).

## Benchmark 4: DeepSTARR Motif Mutagenesis (de Almeida et al., 2022)

- **`all_instances` (n=4,745)**
  - Held-out Dev Spearman $\rho$ (pan-context `Δlog1p_ATAC_center`): **0.1355** (95% CI [0.1076, 0.1642])
  - Held-out Hk Spearman $\rho$: **0.3414**
  - Held-out `Δp_cal` Dev / Hk Spearman $\rho$: **0.1383** / **0.3306**
  - Real motif vs `ctrl_*` ablation median `|Δlog1p_ATAC|`: **0.0540** vs **0.0278** (fold=1.94×, MWU p=5.62e-08)
  - Deleterious (`Δlog2FC <= -1.0`) vs neutral (`|Δlog2FC| <= 0.25`) AUROC: **0.5719**
  - Student Dev / Hk Spearman $\rho$: **0.1093** / **0.3169**
- **`individual_instances` (n=4,142)**
  - Held-out Dev / Hk Spearman $\rho$: **0.0388** / **0.1449**

## Benchmark 3: Huynh et al. (2023) `supp2` Multi-Tissue SNPs (n=414 causal vs 828 matched controls)

- Held-out `max|Δlog1p_ATAC|` (Huynh-4 tissues `ab, o, wid, ead`) AUROC: **0.5698** (95% CI [0.5358, 0.6061]), MWU p=5.97e-05, median enrichment **1.33×**
- Held-out non-Huynh-4 tissues AUROC: **0.5775**
- Held-out `max|Δp_cal|` (Huynh-4) AUROC: **0.5445**
- Student `max|Δlog1p_ATAC|` (Huynh-4) AUROC: **0.5559**
- `Interaction` (n=244) vs `Genotype` (n=170) cross-tissue SD median: **0.01377** vs **0.00504** (MWU p=1.954e-13)
