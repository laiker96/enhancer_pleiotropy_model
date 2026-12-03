# Model v2 plan: cross-fitted folds, a more stable training recipe, other species

Branch `model-v2`. Every change is opt-in through configuration: with the existing configs
(`configs/data.yaml`, `configs/regressor.yaml`, `configs/classifier.yaml`) the code reproduces
the manuscript models exactly. The new recipe lives in new config files.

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
| Classifier: fine-tune from the improved regressor | macro AP 0.515 -> 0.558, background FPR@80 % recall 0.140 -> 0.110 | adopt |
| Classifier: shifts, linear-probe-first, soft labels, auxiliary regression loss | no change | drop |
| Classifier: strand penalty 0.5 | macro AP -0.06 | retune (pilot round 2: 0.02 / 0.05 / 0.1) |
| Regressor: cross-context loss weight 0.5 or 1.0 (now 0.1) | - | pilot round 2 |
| Tn5 cut-site ATAC targets | classifier +0.004, grid artefact back | not alone; revisit with other species |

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
| Base-resolution genome-wide tracks (uint8 sequence, float16 signal, ~4.5 GB, shared by all folds) | `data/tracks.py`, `epm prepare-data --only tracks` | `tracks` (not built by default) |
| Random 1-bp shifts of input and targets, clamped to the window's split region | `data/regression.py` (`ShiftedProfileDataset`) | `training.max_shift_bp` (0) |
| Prediction averaged over window offsets, with a stability column | `predict.py`, `epm predict --bed ... --shifts=-16,-8,0,8,16` | - |
| New recipe | `configs/regressor_v2.yaml`, `configs/classifier_v2.yaml` | - |

Tests added: fast path equals the masked path (outputs, gradients, batch-norm statistics; all five
architectures, train and eval); shifted windows equal the reference and bigWig bin means at the
shifted position; EMA weights are what gets saved and resumed; v2 configs train end to end;
shift-averaged prediction with offset 0 equals plain prediction.

Usage for one fold:

```bash
epm prepare-data --config configs/folds/fold_chr3R.yaml --only tracks       # once, all folds
epm prepare-data --config configs/folds/fold_chr3R.yaml                     # per fold
epm train-regressor --config configs/regressor_v2.yaml
epm train-classifier --config configs/classifier_v2.yaml
epm calibrate runs_v2/fold_chr3R/classifiers/cnn_pretrained_20260914
```

Still to do: fix `loss.auxiliary_weight` and the classifier `rc_consistency_weight` from pilot
round 2; check on CUDA that `compile` works with deterministic algorithms and measure speed.

## 4. Cross-fitting

Folds (test blocks tile the genome; chrY and unplaced contigs always train):

| Fold | Test | Validation |
| --- | --- | --- |
| `fold_chr3R` | chr3R (manuscript split) | chr2L:0-11,751,856 |
| `fold_chrX` | chrX | chr2L:0-11,751,856 |
| `fold_chr2R_chr3L` | chr2R, chr3L | chr2L:0-11,751,856 |
| `fold_chr2L_chr4` | chr2L, chr4 | chr3L:0-12,000,000 |

Per fold: a regressor, then a classifier fine-tuned from it, then calibration; the held-out block is
excluded from every stage. The screen scores each window with its fold's models. About 10-12 L4
GPU-hours per regressor fold with the fast path (the strand penalty doubles the per-epoch cost).

Proto-enhancer screen v2: average scores over both strands and several 1-bp shifts, keep a
per-window stability score, report candidates per tissue group with group-specific thresholds, and
compare with a regressor-based "predicted open, measured closed" score (predicted ATAC separated
enhancers from background better than either classifier: AP 0.933 vs 0.916).

## 5. Other species (after the folds)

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
3. **Splits:** lift each fold's held-out blocks to every species (UCSC chains in
   `../comparative/`) and hold the orthologs out there too, so a near-identical simulans copy of a
   test region never trains the model.
4. **Signal type:** other species' tracks are MACS3 fragment pileups, the atlas tracks 150-bp Tn5
   expansions. Use Tn5 cut sites everywhere: from the BAMs for the other species, rebuilt exactly
   from the atlas coverage for melanogaster (`../scripts/test_cut_reconstruction.py`).
5. **Classifier:** melanogaster labels only; benefits through the shared trunk (`c_frommulti`).
   Optional ortholog augmentation: add the aligned ortholog of a training enhancer with the
   melanogaster labels, only if it has an ATAC peak in at least one tissue matching a context where
   the melanogaster enhancer is active (`ead` -> eye-antennal disc, `o` -> ovary, `ab` -> head,
   approximate); exclude enhancers active only in contexts without a counterpart (`e5`, `e13`,
   `lb`, `hid`, `wid`), and mask the loss for those contexts. Backgrounds' orthologs need no check.

Judged by: melanogaster held-out regression and classifier metrics; held-out accessibility in the
other species; correlation with measured between-species accessibility differences at orthologous
peaks.

Code needed: a `species` block in the data config (genome FASTA, cut-site bigWigs, peaks, chain to
dm6, tissue -> track map), per-species window sampling in `prepare-data`, a species index per window
in the regression dataset, per-species ATAC output layers and a per-window context mask in the loss.

## 6. Data and Zenodo

- The atlas bundle (inputs) is unchanged; fold datasets and base-resolution tracks are regenerated
  from it deterministically.
- The prepared manuscript datasets (`classification_data.tar`, `regression_data.tar`) stay valid
  for reproducing the manuscript and are not used by the folds.
- New artefacts if used in the paper: fold checkpoints (and possibly fold datasets) as a new
  version of the models record; processed other-species ATAC (cut-site bigWigs, peaks, QC) as a
  separate deposit, since the raw data are public but the processing is ours.

## 7. Order of work

1. Pilot round 2 (`../scripts/pilot_queue_round2.sh`, restartable): cross-context loss weight,
   classifier strand-penalty weight.
2. Code changes in section 3, with tests; fix the two weights from step 1 in the v2 configs.
3. CUDA check of speed and determinism; then the four folds.
4. Screen v2 from the fold models.
5. Resume melanogaster / yakuba ATAC processing; multi-species pretraining pilot on the chrX fold
   sample (`all` recipe + other species), then folds if it helps.
