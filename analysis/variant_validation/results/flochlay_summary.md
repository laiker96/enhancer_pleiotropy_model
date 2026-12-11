# Benchmark 1 Summary: Floc'hlay et al. (2021) Embryonic Allelic Imbalance

Zero-leakage held-out chromosome fold regressors (`fold_heldout`, primary) and all-genome distilled student (`student`, secondary).

## ATAC-seq (`flochlay_atac`)
- All significant (`padj <= 0.05`, n=2,738): stage-matched Spearman $\rho$ = **0.2389** (95% CI [0.2066, 0.2755]), Pearson $r$ = **0.2945**; sign accuracy (`|log2FC| >= 0.5`) = **66.3%** (n=2,727, p=5.16e-66)
- Distal vs Proximal $\rho$: **0.2256** vs **0.2654**
- SNV-only vs Indel-containing $\rho$: **0.2331** vs **0.2470**
- Imbalanced vs Balanced AUROC (`abs_stage_matched`): **0.5519** (fold=1.16×, MWU p=2.51e-08)
- Student $\rho$: **0.2710**

## H3K27ac iChIP (`flochlay_h3k27ac`)
- All significant (`padj <= 0.05`, n=1,431): stage-matched Spearman $\rho$ = **-0.0054** (95% CI [-0.0575, 0.0463]), Pearson $r$ = **-0.0020**; sign accuracy (`|log2FC| >= 0.5`) = **50.6%** (n=1,430, p=3.46e-01)
- Distal vs Proximal $\rho$: **-0.0036** vs **-0.0162**
- SNV-only vs Indel-containing $\rho$: **0.0238** vs **-0.0075**
- Imbalanced vs Balanced AUROC (`abs_stage_matched`): **0.4458** (fold=0.80×, MWU p=2.18e-07)
- Student $\rho$: **0.0095**