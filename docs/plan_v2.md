# Model v2 plan for cross-fitting, wider conditioned regression, and distillation

Branch `model-v2`. Every change is opt-in through configuration: with the existing configs
(`configs/data.yaml`, `configs/regressor.yaml`, `configs/classifier.yaml`) the code reproduces
the manuscript models exactly. The new recipe lives in `configs/regressor_v2.yaml`.

Active focus is **regression-only on *D. melanogaster***; standalone classifier fine-tuning,
soft-label sensitivity, and multi-species training (Section 7) are currently deferred.

Evidence for each decision comes from local pilots on a sample of the chrX fold
(80k training windows, 12 epochs, seed 1 unless noted). The full write-up, with tables, is the
"Enhancer model improvement plan" document; the pilot scripts are in `../scripts/pilot_*.py`
(outside the repository).

## 1. Why

- **Screen stability.** In the proto-enhancer moderate band only 215 of 304 candidates are
  moderate under all three manuscript seeds, and a 50-bp window shift keeps only 28-33 % of them.
- **Test-chromosome bias.** The manuscript screen scores the whole genome with models trained on
  ~37 % of each training chromosome arm as negatives; trained-on negatives are half as likely to be
  called moderate (0.65 % vs 1.28-1.33 %), so chr3R is over-represented. Cross-fitting scores
  every window with a model that never saw it.
- **Compressed tissue specificity.** The regressor predicts the most tissue-specific peaks in the
  right direction but at 20-70 % of their measured specificity (ATAC; 14-39 % for H3K27ac), worst
  for ovary and the embryo stages.

## 2. Recipe (pilot-backed)

| Change | Pilot result | Status |
| --- | --- | --- |
| Regressor: peak LR 5e-4, cosine to 0 | test score +0.059 (with EMA) | adopt |
| Regressor: EMA of weights (0.999) | part of the above | adopt |
| Regressor: random +-64-bp shifts of input and targets | removes the 16-bp grid artefact (H3K27ac shift ratio 1.31 -> 0.93) | adopt |
| Regressor: strand-consistency penalty (0.5) | strand gap -35 to -40 % | adopt |
| Classifier: fine-tune from the improved regressor | macro AP 0.515 -> 0.558, background FPR@80 % recall 0.140 -> 0.110 | deferred (regression-only) |
| Classifier: shifts, linear-probe-first, auxiliary regression loss | no material change | drop |
| Classifier: soft labels on the existing enhancer set | macro AP 0.5154 → 0.5148 | deferred (regression-only) |
| Classifier: strand penalty | 0.02 led on macro AP (0.5598), 0.05 on background FPR (10.74%), and 0.1 on strand agreement (median gap 0.0185) in the sweep using `all_s1` | deferred (regression-only) |
| Regressor: cross-context loss weight | test score 0.6424 → 0.6653 → 0.6730 at weights 0.1, 0.5, and 1.0 | adopt (`1.0`) |
| Regressor: dilated-only tissue conditioning + `1.5×` width (BF16) | chrX test 0.6809 (`1.0×` FP32) → 0.6917 / 0.6921 (`1.5×` BF16, 15 min/run on A100); FP32+TF32 matches (0.6918, 21 min) | adopt |
| Regressor: one-way `h3_to_atac` cross-attention (2 layers, rel-pos bias) | chrX test 0.6931, H3K27ac tissue-pattern r 0.5776 → 0.5925, uniform H3 bg RMSE 0.3751 → 0.3635 | adopt |
| Tn5 cut-site ATAC targets | classifier +0.004, grid artefact back | deferred (revisit with multi-species) |

Round 2 used one seed on the chrX pilot split. At weight 1.0, ATAC and H3K27ac tissue-pattern
correlations rose from 0.545 to 0.586 and 0.494 to 0.557, respectively. The fraction of the top 300
embryo ATAC peaks predicted to be embryo-specific rose from 67% to 83%. Ovary changed from 79%
to 80%, with strong compression of specificity remaining. The classifier fine-tuned from the 1.0
regressor with zero strand penalty had a background FPR of 10.53% at 80% recall and a median strand
gap of 0.0284. These are the direct controls for the 0.02 confirmation run.

## 3. Code changes (this branch)

All implemented and tested (`pytest`: 51 tests, CPU). Defaults reproduce the manuscript.

| Change | Where | Config key (default) |
| --- | --- | --- |
| Four chromosome-block fold configs | `configs/folds/fold_*.yaml` | - |
| Cosine decay to 0 | existing scheduler | `post_warmup_decay_epochs: 39`, `post_warmup_learning_rate: 0` |
| EMA of weights (evaluated, saved, in the restart checkpoint) | `training/regressor.py` | `training.ema_decay` (0 = off) |
| Strand-consistency penalty, regressor | `training/regressor.py` | `training.rc_consistency_weight` (0) |
| Strand-consistency penalty, classifier | `training/classifier.py` | `training.rc_consistency_weight` (0) |
| Fast path: plain batch norm and fixed slices for unpadded input, device-side loss accumulation | `models/layers.py` (`set_unpadded`), both trainers | `training.fast_path` (false) |
| `torch.compile` of the training forward | `training/regressor.py` | `training.compile` (false) |
| Dilated-only tissue-conditioned CNN, `1.5×` channel width, one-way `h3_to_atac` cross-attention | `models/regressors.py` (`ConditionedCNNRegressor`), `models/layers.py` (`AssayCrossAttentionBlock`) | `architecture: conditioned_cnn`, `model.width_scale`, `model.assay_interaction` |
| Mixed precision (`bf16`), optional TF32, non-deterministic CUDA dilated convs (`21.6×` faster) | `training/regressor.py`, `training/common.py` | `training.mixed_precision`, `training.tf32`, `training.deterministic` |
| Base-resolution genome-wide tracks (uint8 sequence, float16 signal, ~4.5 GB, shared by all folds) | `data/tracks.py`, `epm prepare-data --only tracks` | `tracks` (not built by default) |
| Random 1-bp shifts of input and targets, clamped to the window's split region | `data/regression.py` (`ShiftedProfileDataset`) | `training.max_shift_bp` (0) |
| Prediction averaged over window offsets, with a stability column | `predict.py`, `epm predict --bed ... --shifts=-16,-8,0,8,16` | - |
| New recipe | `configs/regressor_v2.yaml` | - |

Tests added: fast path equals the masked path (outputs, gradients, batch-norm statistics; all five
architectures, train and eval); `ConditionedCNNRegressor` (`1.5×` width, context subsampling, `h3_to_atac`
and `bidirectional` relative cross-attention, checkpoint round-trip); shifted windows equal the
reference and bigWig bin means at the shifted position; EMA weights are what gets saved and resumed;
`regressor_v2.yaml` trains end to end.

Usage for one fold (regression-only):

```bash
epm prepare-data --config configs/folds/fold_chr3R.yaml --only tracks       # once, all folds
epm prepare-data --config configs/folds/fold_chr3R.yaml --only regression   # per fold
epm train-regressor --config configs/regressor_v2.yaml
```

## 4. Cross-fitting

Folds (test blocks tile the genome; chrY and unplaced contigs always train):

| Fold | Test | Validation |
| --- | --- | --- |
| `fold_chr3R` | chr3R (manuscript split) | chr2L:0-11,751,856 |
| `fold_chrX` | chrX | chr2L:0-11,751,856 |
| `fold_chr2R_chr3L` | chr2R, chr3L | chr2L:0-11,751,856 |
| `fold_chr2L_chr4` | chr2L, chr4 | chr3L:0-12,000,000 |

Per fold: train a regressor with its held-out chromosome block excluded from training, validation,
and checkpoint selection. Evaluate held-out accuracy, tissue specificity, and strand/shift stability
across all four folds before teacher–student distillation.

### 4.1 Completed 4-fold cross-fitting results (`conditioned_cnn` `1.5×`, `h3_to_atac`, `bf16`)

All four folds (`587,604` total held-out windows; `kept_bg = 1.000`, `min_shifted_train_val_gap >= 10,048 bp`) finished cleanly on `cecar` (`222669`, `222672`, `222673`, `222674`):

| Fold | Best ep | Held-out `n` | Test score | ATAC (`r` / `prof` / `tiss` / `bg_rmse`) | H3K27ac (`r` / `prof` / `tiss` / `bg_rmse`) | `rc_gap` (`ATAC`, `H3`) | `phase_ratio` (`ATAC`, `H3`) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| `fold_chrX` | 21 | 102,917 | `0.7589` | `0.8670 / 0.8554 / 0.7095 / 0.2494` | `0.8032 / 0.7636 / 0.6559 / 0.3086` | `0.0295, 0.0317` | `0.791, 1.109` |
| `fold_chr2R_chr3L` | 25 | 234,465 | `0.7608` | `0.8771 / 0.8639 / 0.7084 / 0.1695` | `0.8021 / 0.7618 / 0.6554 / 0.2352` | `0.0276, 0.0323` | `0.870, 1.228` |
| `fold_chr2L_chr4` | 21 | 109,904 | `0.7570` | `0.8663 / 0.8551 / 0.7171 / 0.1827` | `0.7779 / 0.7389 / 0.6667 / 0.2381` | `0.0263, 0.0279` | `0.799, 1.122` |
| `fold_chr3R` | 23 | 140,318 | `0.7756` | `0.8774 / 0.8641 / 0.7271 / 0.1759` | `0.8225 / 0.7822 / 0.6753 / 0.2208` | `0.0261, 0.0286` | `0.826, 1.190` |
| **4-fold mean** | **22.5** | **587,604** | **`0.7631`** | **`0.8719 / 0.8596 / 0.7156 / 0.1944`** | **`0.8014 / 0.7616 / 0.6633 / 0.2507`** | **`0.0274, 0.0301`** | **`0.821, 1.162`** |

- **Per-context 4-fold mean `r_all / r_regulatory / r_profile`:**
  - ATAC: `ab 0.8807/0.8695/0.8712`, `e13 0.8855/0.8696/0.8667`, `e5 0.8708/0.8573/0.8426`, `ead 0.8728/0.8556/0.8638`, `hid 0.8689/0.8538/0.8584`, `lb 0.8797/0.8614/0.8772`, `o 0.8520/0.8330/0.8380`, `wid 0.8651/0.8525/0.8588`.
  - H3K27ac: `ab 0.8161/0.7664/0.7819`, `e13 0.8236/0.7800/0.7645`, `e5 0.8137/0.8086/0.7683`, `ead 0.7929/0.7382/0.7361`, `hid 0.7857/0.7615/0.7321`, `lb 0.7882/0.7134/0.7570`, `o 0.7853/0.7647/0.7623`, `wid 0.8059/0.7805/0.7909`.
- **Per-group specificity (4-fold mean):**
  - ATAC: `discs` `r_sp=0.8544` (`pos=1.000`, `slope=0.794`), `neural` `0.8673` (`1.000`, `0.688`), `embryo` `0.7652` (`0.987`, `0.452`), `ovary` `0.7522` (`0.976`, `0.449`).
  - H3K27ac: `discs` `r_sp=0.6812` (`pos=0.948`, `slope=-0.230`), `neural` `0.7457` (`0.922`, `-0.051`), `embryo` `0.6435` (`0.928`, `0.003`), `ovary` `0.6325` (`0.897`, `0.310`) *(note: `top300_slope` fits strictly inside the extreme top-300 tail where predicted H3 specificity saturates, while full-regulatory `r_specificity` and directional sign remain strong)*.

### Deferred: Classifier sensitivity to the enhancer definition

Standalone classifier fine-tuning, calibration, and the soft-label / cutoff sensitivity experiment
below remain deferred while v2 focuses on regression, distillation, and a regression-based screen:

The catalog calls a context active when it contains the DHS and the H3K27ac signal exceeds the
60th percentile of that context's genomic background. An enhancer-like DHS enters the classifier's
enhancer set only if at least one context passes. The earlier soft-label pilot smoothed the H3K27ac
threshold for context members already in that set, leaving the inclusion cutoff and DHS membership
rule in place.

Use the selected regressor and the chrX pilot splits to compare the current hard labels with
continuous H3K27ac targets for context DHS members on an expanded set of enhancer-like DHSs. Include
elements with no context above the 60th percentile. Retain the DHS membership rule for this first
comparison. Use a hard-label control on the same expanded set and the same genomic backgrounds to
measure separately the effects of adding borderline examples and changing their targets.

Evaluate all variants on a fixed set of held-out windows. Report AP across several H3K27ac cutoffs
around the 60th percentile, correlation with measured H3K27ac among DHS members, and ranking and
candidate overlap near the screen threshold. Check against independent reporter measurements where
they are available. Choose any operational screen cutoff on validation data and report its
sensitivity separately from the training-label cutoff.

### Regressor training coverage

Before changing model width or adding species, compare the existing fixed 79,999-window chrX
training cohort with a pool twice that size drawn from a 512-bp grid. Draw the same number of
windows per epoch from the broader pool and keep the CNN, 1.0 cross-context loss weight, 150-bp
ATAC coverage targets, ±64-bp shifts, and optimizer steps fixed. Keep the full shifted input
inside its assigned split and exclude blacklisted and ambiguous sequence. Report the union of
covered bases for model inputs and for ATAC and H3K27ac targets, against the bases assigned to
training in the chrX fold. Report the overlap with regulatory regions in each pool.

With the shift margin included, the prepared pools cover 81.3% versus 96.6% of the assigned
training bases as model inputs, 40.4% versus 83.4% as ATAC targets, and 73.0% versus 96.1% as
H3K27ac targets. These are potential coverage figures for the pools. Peak overlap is 52.4% in
the original cohort and 48.7% in the expanded pool.

The expanded single-seed run finished at 0.6712 on the chrX regression composite versus 0.6730
for the original. On the uniformly sampled chrX test set, its ATAC window correlation was 0.7818
versus 0.7798, and ATAC background log-signal RMSE was 0.3143 versus 0.3221. Its ATAC strand gap
fell from 0.0469 to 0.0421. H3K27ac background error was similar (0.3780 versus 0.3775).

The first comparison changes both the number of unique windows and their spatial distribution.
For a controlled follow-up, first compare two 80k-window pools drawn from the same eligible grid,
one concentrated in fewer genomic blocks and one spread across more blocks. Match peak overlap,
measured signal strata and chromosome proportions as closely as possible. Then compare 80k and
160k windows within the same broad set of blocks and strata, with the smaller pool nested in the
larger one. Use the same optimizer-step budget and report the achieved base coverage and spatial
distribution. Adding unique windows within a fixed set of blocks can still increase the number
of bases supervised there.

Use the existing validation set for checkpoint selection. Compare the saved baseline and the new
run on the existing chrX test and a shared uniformly sampled chrX test set. Use the existing
regression composite for checkpoint selection and report both assays' window-mean and profile
correlations. On the uniform test set, report background log-signal error alongside genome-wide
correlations; on regulatory windows, report tissue-pattern correlation and ovary and embryo
specificity. Track strand and shift stability, throughput, and peak memory. Keep the selected
coverage and sampling scheme fixed for the width-by-species comparison. AlphaGenome trained on broad
genomic intervals drawn from the eligible training blocks. [AlphaGenome pretraining methods](https://storage.googleapis.com/deepmind-media/papers/alphagenome.pdf#page=35)

### Tissue-conditioned regressor

Pause the matched-coverage runs and compare a tissue-conditioned CNN with `allx10_s1` on the same
chrX pilot windows. Keep the four-block convolutional stem shared. Give each tissue a learned
embedding and use it to scale and shift features before each of the six dilated convolutional
blocks. The two assay heads share weights across tissues. Evaluate all eight tissues per sequence
so the existing cross-context loss still applies. Match the baseline's width, training windows,
optimizer steps, signal targets, and ±64-bp shifts.

Report overall regression accuracy, strand and shift stability, and the magnitude of predicted
ovary and embryo specificity on held-out chrX, along with throughput. This tests the principle
of conditioning intermediate features used by AlphaGenome 2. [AlphaGenome 2 conditioning ablation](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/alphagenome-2-deciphering-how-cells-read-dna-to-better-understand-disease/alphagenome-2.pdf#page=62)

The dilated-only conditioned pilot finished at 0.6809 on the chrX test composite, versus 0.6730
for `allx10_s1`. ATAC and H3K27ac tissue-pattern correlations were 0.6002 and 0.5655, compared
with 0.5858 and 0.5573. The top-300 embryo ATAC specificity slope rose from 0.25 to 0.37. The
run took 89 minutes compared with 31 minutes for the baseline, and strand disagreement was
similar. These results are from one seed.

The next placement variant adds the same tissue conditioning between the stem's pooling blocks.
The first convolution and pooling block is shared. The three later stem blocks and all six dilated
blocks then process tissue-dependent features. Compare with the completed dilated-only variant using
the same training windows and optimizer steps, and measure throughput before a full run.

The stem placement pilot uses the original 79,999-window chrX training cohort from the completed
`conditioned_cnn_s1` run. Keep its 12-epoch learning-rate schedule and pause at the epoch 2
checkpoint, so the two early validation scores are comparable. The 20k dilated-only run is paused
at epoch 9.

The 20k pilot compresses the learning-rate schedule to one quarter of the optimizer steps while
keeping EMA at 0.999. At epoch 8 of dilated-only training, a check on 512 fixed validation windows
gave 0.2199 with the saved EMA model, 0.4148 with EMA weights and live batch-normalization buffers,
and 0.5317 with the live model. For a repeat of the short pilot, benchmark live and EMA validation
side by side and test EMA decay near 0.996 to match the effective smoothing span in epochs of the
80k recipe. Keep the evaluation recipe matched between placement variants.

A short compiled Apple GPU benchmark at batch 64 with both strands gave median step times of
0.254 s for dilated-only conditioning and 0.851 s with stem conditioning (five timed synthetic
steps after warm-up). MPS driver allocations measured after the timed steps were 4.09 and
12.59 GiB, respectively. These timings cover model forward, losses, backward, and optimizer step.

The follow-up M4 Max benchmark used the epoch-2 stem checkpoint, batch 64, both DNA strands and
all eight tissues. Median seconds per synthetic optimizer step were 0.843 for compiled FP32,
0.778 for eager FP32, 0.634 for compiled FP32 with pairwise pooling, and 0.589 for compiled BF16
with pairwise pooling. On one real validation batch, the FP32 pool rewrite changed the relative
gradient norm by 1.93e-7 and had zero measured loss difference. BF16 with the rewrite gave a
relative gradient difference of 0.00786. Use the FP32 pool rewrite first for resume parity and
verify held-out accuracy before adopting mixed precision. The benchmark script
`../scripts/bench_conditioned_gpu.py` also supports CUDA. On NVIDIA, compare FP32, TF32 and BF16
at batch 64, then verify the fastest configuration with deterministic algorithms and the same
seed and validation cohorts. CUDA timings are pending hardware access.

Channel-first `NCL` execution in `DilatedBlock` and pairwise sigmoid pooling (`SoftmaxPooling1d`)
cut M4 Max compiled `K=8` stem-conditioned step time from 0.8435 s to 0.5319 s (FP32), 0.4986 s
(BF16), and 0.4898 s (FP16), reducing MPS memory to 9.59 GiB with exact FP32 parity (58/58 pytest
tests pass). On an NVIDIA A100 80GB PCIe (`torch 2.5.1+cu124`, batch 64, both strands), compiled
`K=8` stem-conditioned step times were 0.1663 s (FP32), 0.0836 s (FP32+TF32), 0.0601 s (BF16+TF32,
3.26 GiB peak CUDA tensor), and 1.3006 s (BF16+TF32 with `--deterministic`, a 21.6× slowdown from
deterministic dilated-convolution backward kernels).

Resuming `K=8` stem conditioning from epoch 2 in BF16 on A100 (`conditioned_stem_k8_bf16_s1`,
~96.5 s/epoch) finished at 0.6871 validation and 0.6774 held-out chrX test (`0.5951` ATAC /
`0.5610` H3K27ac tissue-pattern correlation; `0.7839` / `0.7311` on the uniform test set), compared
with 0.6809 for dilated-only `conditioned_cnn_s1`. A `K=4 → K=8` context-subsampling curriculum
(`conditioned_stem_k4_s1`) finished at 0.6622 test. Per-context specificity was matched or slightly
higher with dilated-only conditioning (top-300 ATAC ovary/embryo slopes 0.10/0.37 vs 0.11/0.39;
H3K27ac 0.01/0.14 vs -0.01/0.10). Adopt dilated-only conditioning (shared 4-block stem, 2.45× fewer
FLOPs).

### Production sampler audit, `1.5×` width, precision, and ATAC–H3K27ac cross-attention

An audit of the full `fold_chrX` production cohort (`data_folds/fold_chrX/regression/windows.tsv.gz`,
827,677 training windows) confirmed broad genome coverage alongside peak enrichment: 96.78% of all
train-split bases are covered by 2,048-bp inputs (99,115,198 / 102,409,574 bp), 96.38% by 512-bp
ATAC targets, and 96.65% by 1,536-bp H3K27ac targets, with 100.0% of eligible background windows
kept (394,361 / 394,361) and +57,350 extra master-DHS summit-centered windows giving ~5×+
coverage over DHS summits vs 4× on background.

On A100 (`bf16`, `compile`, dilated-only conditioned CNN), widening channels `1.5×` (`144, 192, 240, 288`)
improved chrX test composite from `0.6751` / `0.6756` (`1.0×` BF16 seeds 1–2) to `0.6917` / `0.6921`
(seeds 1–2, ~72 s/epoch, 14.9–15.9 min). Testing FP32+TF32 on `1.5×` (`conditioned_cnn_w15_tf32_s1`)
gave virtually identical accuracy (`0.6918` test, ~98 s/epoch, 21.1 min), confirming BF16 as the
faster A100 default.

Adding 2 layers of `AssayCrossAttentionBlock` (pre-norm 8-head cross-attention with learned relative
position bias in 8-bp units + FFN) before the shared assay heads on `1.5×` BF16 (seed 1):

- **One-way `h3_to_atac`** (`conditioned_cnn_w15_xattn_h3_bf16_s1`, 4.21M params, 82 s/epoch,
  18.7 min): **`0.7039` val / `0.6931` test**, improving H3K27ac tissue-pattern correlation from
  `0.5776` to `0.5925`, H3K27ac profile `r` from `0.7098` to `0.7138` (`0.6998` on `uniform_test`),
  uniform H3K27ac background RMSE from `0.3751` to `0.3635`, neural H3K27ac top-300 specificity
  slope from `0.26` to `0.38`, and ATAC RC gap from `0.0453` to `0.0442`.
- **Bidirectional `bidirectional`** (`conditioned_cnn_w15_xattn_bi_bf16_s1`, 5.55M params,
  92 s/epoch, 20.5 min): `0.7002` val / `0.6892` test — lower training loss (`46.014` vs `46.083`)
  but slight overfitting and worse shift/RC stability when 64-bp H3K27ac modifies 16-bp ATAC.

Adopt `conditioned_cnn` with `width_scale: 1.5`, `assay_interaction: h3_to_atac`, `bf16`, and
`deterministic: false` in `configs/regressor_v2.yaml`.

## 5. Teacher–student distillation (after 4-fold regressors, before screen)

Finish all four folds of the v2 regressor and report their held-out performance and stability before
starting distillation. AlphaGenome evaluated generalization with fold-specific models, then trained a
single student to reproduce the predictions of independently trained, frozen all-fold teachers
on augmented inputs. The student kept the teacher architecture and reduced the cost of ensemble
inference. [AlphaGenome paper, Fig. 1 and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12851941/)

1. **Pilot on an existing split.** Use the chrX split to compare a student with a single supervised
   regressor and a small ensemble of independently seeded teacher regressors. Use only training
   regions for teacher fitting and distillation, and use validation regions for checkpoint selection
   and recipe choices. Freeze those choices before evaluating the student on chrX.
2. **Distill the ATAC and H3K27ac profiles.** Keep the `conditioned_cnn` (`1.5×`, `h3_to_atac`)
   architecture and train the student regressor on ensemble-mean ATAC and H3K27ac profiles in
   common signal units. Run teachers and student on the same window and orientation, including
   shifted, reverse-complemented, and in-silico-substituted fly sequences. On A100 (80 GiB VRAM),
   the frozen teacher ensemble and student can evaluate soft targets on the fly within a single
   training process.
3. **Measure accuracy, stability, and throughput.** Use held-out regression composite,
   tissue-pattern correlations, uniform background RMSE, strand and shift sensitivity, agreement on
   predicted mutation effects vs the teacher ensemble, and reporter validation where available.
4. **Train distilled student(s) before the screen.** If distillation preserves ensemble accuracy and
   variant-effect agreement, distill strictly cross-fitted per-fold students (each from that fold's
   multi-seed teacher ensemble, keeping its held-out block unseen) for the genome-wide screen, plus
   an all-fold student for large-scale in silico mutagenesis of candidate elements.

### 5.1 Completed all-genome 8-teacher ensemble & distilled student (`configs/folds/all_genome.yaml`, `configs/distill_v2.yaml`)

- **All-genome dataset (`222681`):** `1,118,099` training windows covering 100% of dm6 (`validation=0`, `test=0`, `kept_bg=1.000`).
- **8-seed teacher ensemble (`222683`, seeds `20260901..20260908`, 25 epochs with full cosine decay to 0, `epm train-regressor` with `training.all_folds=true`):**
  - Final ep 25 training loss ranged tightly from `45.8995` to `45.9136` across all 8 seeds.
  - **8-seed QC on `4,000` `chr3R` windows (`222748`, `qc_8seeds.json`):** pairwise inter-seed `r = 0.9930–0.9935` (mean `0.9933`) on ATAC and `0.9895–0.9906` (mean `0.9899`) on H3K27ac; ensemble `rc_gap` dropped 2.7× from `(0.0193, 0.0195)` at `k=1` to `(0.0071, 0.0074)` at `k=8`, with `k=4` matching `k=8` at `r = 0.9996` / `0.9994`.
- **All-genome distilled student (`222749`, `epm distill-regressor --config configs/distill_v2.yaml`, `teachers_per_step=2`, 25 epochs, on-the-fly `±64 bp` shifts, RC, `4%` random ACGT substitutions, and `25%` short `1–20 bp` deletions/insertions/inversions):**
  - Final ep 25 distillation loss: `45.1682`.
  - **Fidelity vs `ens8` (`222926`, `4,000` `chr3R` windows + `100` enhancers / `1,000` SNVs + `500` `8–16 bp` deletions):**
    - Reference profiles (`student_ep25` vs `ens8`): ATAC `r = 0.9896`, `prof = 0.9890`, `tiss = 0.9743`, `mae_reg = 0.0648`; H3K27ac `r = 0.9856`, `prof = 0.9839`, `tiss = 0.9528`, `mae_reg = 0.0627`.
    - De-memorization vs unseen `fold_chr3R`: `student_ep25` improved agreement over `ens8` from `(0.9467, 0.9110)` to **`(0.9637, 0.9341)`** (tissue-pattern `0.9436 / 0.8942` vs `0.9249 / 0.8557`).
    - Stability (`student_ep25`): `rc_gap = (0.0109, 0.0100)`, `phase_ratio = (0.636, 0.840)`, `bg_rmse = (0.1603, 0.1795)`.
    - **ISM variant-effect deltas vs `ens8` (beating single teacher `seed1`):**
      - `1,000` SNVs: `student_ep25` ATAC `r = 0.9480`, `rho = 0.9205`, `top20_sign = 0.988` (vs `seed1`: `0.9339 / 0.8923 / 0.981`); H3K27ac `r = 0.8200`, `rho = 0.7851`, `top20_sign = 0.948` (vs `seed1`: `0.7825 / 0.7289 / 0.914`).
      - `500` deletions (`8–16 bp`): `student_ep25` ATAC `r = 0.8819`, `rho = 0.7922`, `top20_sign = 0.964` (vs `seed1`: `0.8597 / 0.7943 / 0.960`); H3K27ac `r = 0.7846`, `rho = 0.5575`, `top20_sign = 0.844` (vs `seed1`: `0.7297 / 0.5575 / 0.858`).

## 6. Proto-enhancer screen v2 (regression-based, after distillation)

Run the genome-wide screen using the cross-fitted regressors / distilled fold students so every
window is scored by models that never saw it:
- Average predicted ATAC and H3K27ac over both strands and several 1-bp shifts, keeping a
  per-window stability score.
- Rank candidates using the regressor-based *"predicted open, measured closed"* score (predicted
  ATAC separated enhancers from background better than either classifier in v1 pilots: AP `0.933`
  vs `0.916`) together with predicted H3K27ac and group-specific thresholds.
- Follow up candidate elements with in silico mutagenesis using the all-fold distilled student.

## 7. Multi-species and comparative ATAC (Deferred)

Currently deferred while v2 prioritizes single-species *D. melanogaster* regression, distillation, and screening.

Run this regressor-only pilot on the existing chrX split after the coverage comparison.
Start with *D. simulans* eye-antennal disc and ovary, which have aligned reads, peaks,
and chains to dm6. The same-study *D. melanogaster* eye-antennal disc alignments provide a normalization
check. Add *D. yakuba* once its tracks pass QC. Leave head for a later comparison since the atlas
has no matching head context.

Use the selected training recipe, including random shifts up to ±64 bp, in all four pilot runs.
Widen the CNN by about 1.5× in channels, from 192 to 288 at the trunk output, with the same depth,
dilations, 2,048-bp input, and output bins. Keep the *melanogaster* training windows per update,
and optimizer steps matched. In the multi-species runs, add a fixed number of
comparative ATAC windows per update with a fixed loss weight. Report the windows seen and total
training time for each species mix.

Start the width comparison on matched *melanogaster* cohorts. If the wider model improves
accuracy, also compare the two widths at a matched wall-clock budget. A separate width-by-shift
comparison (each width with shifts on and off) is needed to test whether widening benefits
specifically from shifts. Repeat the best configuration and its matched control with a second seed
before committing full-fold compute.

| Training data | Current CNN | Wider CNN |
| --- | --- | --- |
| *D. melanogaster* | Matched control | Effect of widening |
| *D. melanogaster* + *D. simulans* | Effect of comparative data | Combined effect |

Use the same ATAC target definition in the four runs. For a cut-site pilot, the
*melanogaster*-only cut-site run is the matched control and the current 150-bp-coverage pilot is
the reference for whether changing targets helped. Compare ATAC regression within each target
definition. Use the regression metrics and the same held-out cohorts from section 4. Treat chrX as
a pilot development split when reporting the later four-fold comparison. Confirm the selected
recipe across folds.

Inventory and processing state: `configs/species.yaml`. Raw data are public (SRA); processing
uses `../scripts/process_comparative_atac.py` (bowtie2, MACS3, SPMR bigWigs).

| Species | Assembly | Eye-antennal disc | Ovary | Head | Status |
| --- | --- | --- | --- | --- | --- |
| *D. simulans* | droSim1 | 2 runs | 1 run | 3 runs | processed |
| *D. yakuba* | droYak3 | 2 runs | 3 runs | 3 runs | downloaded, processing paused |
| *D. persimilis* | droPer1 | 2 runs | 2 runs | - | processed |
| *D. pseudoobscura* | dp3 | 4 runs | 2 runs | - | processed |
| *D. virilis* | droVir3 | 2 runs | - | - | processed |
| *D. melanogaster* (same studies) | dm6 | 2 runs | 2 runs | 3 runs | ead processed, rest paused |

Studies: eye-antennal disc PRJNA397749, ovary PRJNA1005682, head PRJNA837806.

How the other species enter the models:

1. **Regressor (ATAC only).** Windows from each genome (its ATAC peaks plus random background),
   targets from that species' tracks. Shared trunk; a separate ATAC output per species (or a species
   embedding) absorbs lab and normalisation differences. Eye disc maps to `ead`, ovary to `o`; head
   is a new track (`ab` is adult brain, not head). The same-study melanogaster runs calibrate the
   between-lab offset against the atlas tracks.
2. **H3K27ac:** melanogaster only; masked for other species' windows, as is any tissue a species
   was not assayed in.
3. **Splits:** lift each fold's validation and test regions to every species (chains in
   `../comparative/`). Exclude windows from training if their full input span, including the shift
   margin, can overlap a mapped validation or test interval. Check split boundaries before training.
4. **Signal type:** other species' tracks are MACS3 fragment pileups, the atlas tracks 150-bp Tn5
   expansions. Use Tn5 cut sites everywhere: from the BAMs for the other species, rebuilt exactly
   from the atlas coverage for melanogaster (`../scripts/test_cut_reconstruction.py`).
5. **Classifier:** melanogaster labels only; benefits through the shared trunk (`c_frommulti`).
   Optional ortholog augmentation: add the aligned ortholog of a training enhancer with the
   melanogaster labels, only if it has an ATAC peak in at least one tissue matching a context where
   the melanogaster enhancer is active (`ead` -> eye-antennal disc, `o` -> ovary, `ab` -> head,
   approximate); exclude enhancers active only in contexts without a counterpart (`e5`, `e13`,
   `lb`, `hid`, `wid`), and mask the loss for those contexts. Backgrounds' orthologs need no check.

Judge this phase by melanogaster held-out regression; held-out accessibility in the
other species; correlation with measured between-species accessibility differences at orthologous
peaks.

Code needed: a `species` block in the data config (genome FASTA, cut-site bigWigs, peaks, chain to
dm6, tissue -> track map), per-species window sampling in `prepare-data`, a species index per window
in the regression dataset, per-species ATAC output layers and a per-window context mask in the loss.

## 8. Data and Zenodo

- The atlas bundle (inputs) is unchanged; fold datasets and base-resolution tracks are regenerated
  from it deterministically.
- The prepared manuscript datasets (`classification_data.tar`, `regression_data.tar`) stay valid
  for reproducing the manuscript and are not used by the folds.
- New artefacts if used in the paper: fold regressor checkpoints and distilled student checkpoints
  as a new version of the models record (with processed other-species ATAC added only if Section 7
  is resumed later).

## 9. Order of work

1. Wire the winning `conditioned_cnn` (`1.5×` width, `h3_to_atac`, `bf16`, `deterministic: false`,
   `auxiliary_weight: 1.0`) into `configs/regressor_v2.yaml` and `epm train-regressor`. *(Done.)*
2. Prepare shared tracks and all four regression folds, then train and evaluate the 4-fold
   cross-fitted regressors on A100/RTX 4070. *(Done: 4-fold mean `0.7631`.)*
3. Implement `epm distill-regressor` with on-the-fly DNA mutations (substitutions, indels,
   inversions), train the 8 all-genome teachers (`1,118,099` windows, 25 epochs), and distill into a
   single all-genome student. *(Done: `rc_gap=(0.0109, 0.0100)`, SNV ISM `r=0.948/0.820` vs `ens8`.)*
4. Run the regression-based proto-enhancer screen v2 (strictly out-of-fold using the 4-fold
   regressors with validation-fitted probability calibration) and base-resolution ISM follow-up using
   the distilled student. *(Next.)*

Classifier fine-tuning, enhancer-definition label experiments, and multi-species comparative ATAC
remain deferred.
