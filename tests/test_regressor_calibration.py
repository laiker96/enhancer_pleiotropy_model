"""Tests for post-hoc per-context probability calibration of trained regressors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from conftest import repository_config
from enhancer_pleiotropy_model.cli import main
from enhancer_pleiotropy_model.constants import CONTEXTS
from enhancer_pleiotropy_model.data.background import load_background
from enhancer_pleiotropy_model.data.enhancers import load_split
from enhancer_pleiotropy_model.regressor_calibration import (
    FEATURE_SETS, apply_calibrator, calibrate_regressor_run, classification_metrics,
    extract_features, fit_logistic, load_regressor_calibration, predict_regressor_codes,
    regressor_calibration_study,
)
from enhancer_pleiotropy_model.models import load_regressor
from enhancer_pleiotropy_model.training.common import resolve_device

ROOT = Path(__file__).resolve().parents[1]


def test_extract_features_and_fit_logistic():
    rng = np.random.default_rng(0)
    n = 400
    pred_a = rng.gamma(1.0, 2.0, size=(n, 32, len(CONTEXTS))).astype(np.float32)
    pred_h = rng.gamma(1.0, 2.0, size=(n, 24, len(CONTEXTS))).astype(np.float32)

    expected_dims = {
        "atac_mean_max": 2,
        "h3_mean_max": 2,
        "joint_mean": 2,
        "joint_mean_max": 4,
        "joint_mean_max_ctx": 6,
        "joint_cross_ctx": 40,
        "joint_cross_ctx_sat": 44,
    }
    for fset, dims in expected_dims.items():
        feats = extract_features(pred_a, pred_h, fset)
        assert feats.shape == (n, len(CONTEXTS), dims)
    with pytest.raises(ValueError, match="Unknown feature_set"):
        extract_features(pred_a, pred_h, "unknown")

    logits_true = 2.0 * np.log1p(pred_a.mean(axis=1)) + 2.0 * np.log1p(pred_h.mean(axis=1)) - 4.0
    labels = (logits_true > 0).astype(np.uint8)
    cal = fit_logistic(extract_features(pred_a, pred_h, "joint_mean_max"), labels, feature_set="joint_mean_max")
    probs = apply_calibrator(pred_a, pred_h, cal)
    assert probs.shape == (n, len(CONTEXTS))
    assert np.all((probs > 0.0) & (probs < 1.0))

    # Check folded raw (w, b) matches explicit standardized inference to <1e-10
    noisy_labels = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits_true))).astype(np.uint8)
    feats_sat = extract_features(pred_a, pred_h, "joint_cross_ctx_sat")
    cal_sat_reg = fit_logistic(feats_sat, noisy_labels, feature_set="joint_cross_ctx_sat", l2=1e-3)
    w_raw = np.asarray(cal_sat_reg["weights"])
    b_raw = np.asarray(cal_sat_reg["bias"])
    mu = feats_sat.mean(axis=0)
    sigma = np.where(feats_sat.std(axis=0) > 1e-8, feats_sat.std(axis=0), 1.0)
    w_std = w_raw * sigma
    b_std = b_raw + np.einsum("cf,cf->c", mu / sigma, w_std)
    logits_folded = np.einsum("ncf,cf->nc", feats_sat, w_raw) + b_raw
    logits_explicit = np.einsum("ncf,cf->nc", (feats_sat - mu) / sigma, w_std) + b_std
    np.testing.assert_allclose(logits_folded, logits_explicit, atol=1e-10)
    probs_sat = apply_calibrator(pred_a, pred_h, cal_sat_reg)
    assert np.all((probs_sat > 0.0) & (probs_sat < 1.0))

    report = classification_metrics(labels, probs)
    assert report["enhancers_only"]["macro_average_precision"] > 0.99
    assert report["enhancers_only"]["macro_auroc"] > 0.99


def test_regressor_calibration_study_selects_joint_features():
    rng = np.random.default_rng(42)
    n, m = 240, 240
    enh_a = rng.uniform(0.0, 6.0, size=(n, 32, len(CONTEXTS))).astype(np.float32)
    enh_h = rng.uniform(0.0, 6.0, size=(n, 24, len(CONTEXTS))).astype(np.float32)
    # Require BOTH elevated ATAC and elevated H3K27ac so joint beats single-assay baselines
    labels = ((enh_a.mean(axis=1) > 2.8) & (enh_h.mean(axis=1) > 2.8)).astype(np.uint8)
    # Ensure both classes exist in every context
    for j in range(len(CONTEXTS)):
        if labels[:, j].sum() == 0:
            labels[0, j] = 1
        if labels[:, j].sum() == n:
            labels[-1, j] = 0

    bg_a = rng.uniform(0.0, 1.0, size=(m, 32, len(CONTEXTS))).astype(np.float32)
    bg_h = rng.uniform(0.0, 1.0, size=(m, 24, len(CONTEXTS))).astype(np.float32)
    chrom = np.where(np.arange(n) < n // 2, "chr2L", "chr3L")
    summit = np.arange(n, dtype=np.int64) * 5_000 + 2_000
    bg_pair = np.arange(m, dtype=np.int64)
    bg_chrom = chrom[bg_pair]
    bg_start = summit + 1_000
    bg_end = bg_start + 2048

    calibrators, study = regressor_calibration_study(
        enh_a, enh_h, labels, chrom, summit,
        bg_a, bg_h, bg_chrom, bg_start, bg_end, bg_pair,
        feature_sets=FEATURE_SETS,
    )
    assert set(calibrators) == {"enhancers_only", "enhancers_plus_background_1to1"}
    for pop in ("enhancers_only", "enhancers_plus_background_1to1"):
        selected = study["selected"][pop]
        assert selected.startswith("joint_")
        selected_loss = study["results"][pop][selected][pop]["log_loss"]
        assert selected_loss < study["results"][pop]["atac_mean_max"][pop]["log_loss"]
        assert selected_loss < study["results"][pop]["h3_mean_max"][pop]["log_loss"]

    cal = calibrators["enhancers_plus_background_1to1"]
    probs = apply_calibrator(enh_a, enh_h, cal)
    bg_probs = apply_calibrator(bg_a, bg_h, cal)
    metrics = classification_metrics(labels, probs, bg_probs, paired_index=bg_pair)
    comb = metrics["enhancers_plus_background"]
    assert comb["any_active_ap_max"] > 0.90
    assert comb["macro_background_fpr_at_80_recall"] < 0.05
    assert set(comb["bg_moderate_frac"]) == {"0.2_to_0.5", "0.3_to_0.7", "0.2_to_0.8"}


def test_calibrate_regressor_run_end_to_end(workspace: Path, tmp_path: Path):
    reg_out = tmp_path / "reg"
    main(["train-regressor", "--config", str(ROOT / "configs/regressor.yaml"), "--architecture", "cnn",
          "--set", f"data={workspace / 'data/regression'}", "--set", f"output={reg_out}",
          "--set", "device=cpu", "--set", "training.mixed_precision=none",
          "--set", "training.epochs=1", "--set", "training.batch_size=8",
          "--set", "training.eval_batch_size=8", "--set", "training.max_batches_per_epoch=2",
          "--set", "training.max_validation_batches=2"])
    run_dir = reg_out / "cnn"
    cal_data = workspace / "data/classification"
    calibrators, study = calibrate_regressor_run(run_dir, cal_data, device_name="cpu", batch_size=16)

    assert (run_dir / "regressor_calibration.json").is_file()
    assert (run_dir / "regressor_calibration_study.json").is_file()
    assert (run_dir / "regressor_calibration_report.md").is_file()
    assert "enhancers_plus_background_1to1" in calibrators
    loaded = load_regressor_calibration(run_dir / "regressor_calibration.json", "enhancers_plus_background_1to1")
    assert loaded["feature_set"] == study["selected"]["enhancers_plus_background_1to1"]

    test_split = load_split(cal_data, "test")
    test_bg = load_background(cal_data, "test", test_split)
    model, _ = load_regressor(run_dir / "best_model.pt")
    ta, th = predict_regressor_codes(model, test_split["sequence"], resolve_device("cpu"), batch_size=16)
    ba, bh = predict_regressor_codes(model, test_bg["sequence"], resolve_device("cpu"), batch_size=16)
    eval_report = classification_metrics(
        test_split["labels"], apply_calibrator(ta, th, loaded), apply_calibrator(ba, bh, loaded),
        paired_index=test_bg["enhancer_index"],
    )
    assert np.isfinite(eval_report["enhancers_plus_background"]["macro_average_precision"])
    assert json.loads((run_dir / "regressor_calibration_study.json").read_text())["selected"] == study["selected"]
