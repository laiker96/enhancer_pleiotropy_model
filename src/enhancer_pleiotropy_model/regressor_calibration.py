"""Post-hoc per-context probability calibration of a trained profile regressor."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from .calibration import DEFAULT_POPULATION, FOLDS, POPULATIONS, evaluate, spatial_folds
from .constants import CONTEXTS, INPUT_BP
from .data.background import load_background
from .data.enhancers import load_split
from .io import read_json, write_json
from .models import load_regressor, set_unpadded
from .training.classification_metrics import average_precision, background_metrics, summarize
from .training.classifier import one_hot
from .training.common import resolve_device

FEATURE_SETS = (
    "atac_mean_max",
    "h3_mean_max",
    "joint_mean",
    "joint_mean_max",
    "joint_mean_max_ctx",
    "joint_cross_ctx",
    "joint_cross_ctx_sat",
)


def extract_features(pred_atac: np.ndarray, pred_h3: np.ndarray, feature_set: str) -> np.ndarray:
    """Build per-context calibration features ``[n, contexts, features]`` from predicted tracks."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set {feature_set!r}; choose from {FEATURE_SETS}")
    a_pos = np.maximum(np.asarray(pred_atac, dtype=np.float64), 0.0)
    h_pos = np.maximum(np.asarray(pred_h3, dtype=np.float64), 0.0)
    mean_a, max_a = np.log1p(a_pos.mean(axis=1)), np.log1p(a_pos.max(axis=1))
    mean_h, max_h = np.log1p(h_pos.mean(axis=1)), np.log1p(h_pos.max(axis=1))
    if feature_set == "atac_mean_max":
        return np.stack((mean_a, max_a), axis=-1)
    if feature_set == "h3_mean_max":
        return np.stack((mean_h, max_h), axis=-1)
    if feature_set == "joint_mean":
        return np.stack((mean_a, mean_h), axis=-1)
    if feature_set == "joint_mean_max":
        return np.stack((mean_a, max_a, mean_h, max_h), axis=-1)
    if feature_set == "joint_mean_max_ctx":
        pan_a = np.broadcast_to(mean_a.mean(axis=1, keepdims=True), mean_a.shape)
        pan_h = np.broadcast_to(mean_h.mean(axis=1, keepdims=True), mean_h.shape)
        return np.stack((mean_a, max_a, mean_h, max_h, pan_a, pan_h), axis=-1)

    n, c = mean_a.shape
    global_32 = np.broadcast_to(
        np.concatenate((mean_a, max_a, mean_h, max_h), axis=1)[:, None, :], (n, c, 32)
    )
    a_log, h_log = np.log1p(a_pos), np.log1p(h_pos)
    # Central enhancer window vs flanks (16-bp ATAC bins [0..31], 64-bp H3K27ac bins [0..23]).
    center_a = a_log[:, 12:20, :].mean(axis=1)
    flank_a = np.concatenate((a_log[:, :8, :], a_log[:, 24:, :]), axis=1).mean(axis=1)
    sharp_a = max_a - mean_a
    center_h = h_log[:, 8:16, :].mean(axis=1)
    flank_h = np.concatenate((h_log[:, :8, :], h_log[:, 16:, :]), axis=1).mean(axis=1)
    min_ah = np.minimum(max_a, max_h)
    prod_ah = max_a * max_h
    diff_ah = max_h - max_a
    base40 = np.concatenate(
        (global_32, np.stack((center_a, flank_a, sharp_a, center_h, flank_h, min_ah, prod_ah, diff_ah), axis=-1)),
        axis=-1,
    )
    if feature_set == "joint_cross_ctx":
        return base40
    sat4 = np.stack((np.tanh(max_a / 1.5), np.tanh(max_h / 1.5), max_a * max_a, max_h * max_h), axis=-1)
    return np.concatenate((base40, sat4), axis=-1)


def fit_logistic(features: np.ndarray, labels: np.ndarray, *, feature_set: str, l2: float = 1e-4,
                 standardize: bool | None = None) -> dict:
    """Fit independent per-context logistic heads ``sigmoid(x @ w + b)``."""
    x_all = np.asarray(features, dtype=np.float64)
    y_all = np.asarray(labels, dtype=np.float64)
    use_std = feature_set.startswith("joint_cross_ctx") if standardize is None else bool(standardize)
    n_contexts, n_features = x_all.shape[1], x_all.shape[2]
    weights, bias = [], []
    for j in range(n_contexts):
        x, y = x_all[:, j, :], y_all[:, j]
        if use_std:
            mu = x.mean(axis=0)
            std = x.std(axis=0)
            sigma = np.where(std > 1e-8, std, 1.0)
            x_fit = (x - mu) / sigma
        else:
            mu = np.zeros(n_features, dtype=np.float64)
            sigma = np.ones(n_features, dtype=np.float64)
            x_fit = x

        def objective(params: np.ndarray):
            w, b = params[:n_features], params[n_features]
            z = x_fit @ w + b
            p = expit(z)
            err = p - y
            loss = float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * np.sum(w * w))
            grad = np.empty(n_features + 1, dtype=np.float64)
            grad[:n_features] = (x_fit.T @ err) / len(y) + l2 * w
            grad[n_features] = float(err.mean())
            return loss, grad

        initial = np.zeros(n_features + 1, dtype=np.float64)
        result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                          options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8})
        if not result.success and not (np.isfinite(result.x).all() and result.fun <= objective(initial)[0]
                                       and np.abs(objective(result.x)[1]).max() < 1e-4):
            raise RuntimeError(f"Regressor calibration failed for {CONTEXTS[j]}: {result.message}")
        w_fit, b_fit = result.x[:n_features], float(result.x[n_features])
        # Fold standardization back into raw (w, b) so inference stays a single linear pass.
        w_raw = w_fit / sigma
        b_raw = b_fit - float(np.dot(mu / sigma, w_fit))
        weights.append(w_raw.tolist())
        bias.append(b_raw)
    return {
        "feature_set": feature_set,
        "l2": float(l2),
        "weights": weights,
        "bias": bias,
        "contexts": list(CONTEXTS),
    }


def _apply_feature_matrix(features: np.ndarray, calibrator: dict) -> np.ndarray:
    weights = np.asarray(calibrator["weights"], dtype=np.float64)
    bias = np.asarray(calibrator["bias"], dtype=np.float64)
    return expit(np.einsum("ncf,cf->nc", features, weights) + bias)


def apply_calibrator(pred_atac: np.ndarray, pred_h3: np.ndarray, calibrator: dict) -> np.ndarray:
    """Map predicted ATAC and H3K27ac tracks to calibrated per-context probabilities ``[n, 8]``."""
    feats = extract_features(pred_atac, pred_h3, calibrator["feature_set"])
    return _apply_feature_matrix(feats, calibrator)


@torch.no_grad()
def predict_regressor_codes(model: torch.nn.Module, codes: np.ndarray, device: torch.device,
                            batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Forward/reverse-complement averaged track predictions for ``[n, 2048]`` uint8 DNA codes."""
    set_unpadded(model)
    model = model.to(device).eval()
    mask_base = torch.ones((1, INPUT_BP), dtype=torch.bool, device=device)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    out_a, out_h = [], []
    for start in range(0, len(codes), batch_size):
        x = one_hot(codes[start:start + batch_size], device)
        m = mask_base.expand(len(x), -1)
        with amp:
            fa, fh = model(x, m, m, m)
            ra, rh = model(x.flip((1, 2)), m, m, m)
            pa = 0.5 * (fa + ra.flip(1))
            ph = 0.5 * (fh + rh.flip(1))
        out_a.append(pa.float().cpu().numpy())
        out_h.append(ph.float().cpu().numpy())
    return np.concatenate(out_a), np.concatenate(out_h)


def regressor_calibration_study(enh_a: np.ndarray, enh_h: np.ndarray, labels: np.ndarray,
                                chrom: np.ndarray, summit: np.ndarray,
                                bg_a: np.ndarray, bg_h: np.ndarray,
                                bg_chrom: np.ndarray, bg_start: np.ndarray,
                                bg_end: np.ndarray, bg_pair: np.ndarray, *,
                                feature_sets: Sequence[str] = FEATURE_SETS,
                                l2: float | None = None) -> tuple[dict, dict]:
    """Spatially blocked 5-fold validation CV across feature sets for both calibration populations."""
    order = np.argsort(bg_pair, kind="stable")
    bg_a, bg_h, bg_chrom, bg_start, bg_end, bg_pair = (
        np.asarray(v)[order] for v in (bg_a, bg_h, bg_chrom, bg_start, bg_end, bg_pair))
    n, m = len(enh_a), len(bg_a)
    all_a = np.vstack((enh_a, bg_a))
    all_h = np.vstack((enh_h, bg_h))
    all_labels = np.vstack((labels, np.zeros((m, labels.shape[1]), labels.dtype)))
    fold, masks, fold_records = spatial_folds(chrom, summit, bg_chrom, bg_start, bg_end, bg_pair)
    held_out = [np.r_[fold == k, fold[bg_pair] == k] for k in range(FOLDS)]
    views = {
        "enhancers_only": np.r_[np.ones(n, bool), np.zeros(m, bool)],
        "enhancers_plus_background_1to1": np.ones(n + m, bool),
    }

    feature_sets = tuple(feature_sets)
    feats_by_set = {fset: extract_features(all_a, all_h, fset) for fset in feature_sets}

    def reg_for(fset: str) -> float:
        if l2 is not None:
            return float(l2)
        return 1e-3 if fset.startswith("joint_cross_ctx") else 1e-4

    results, calibrators = {}, {}
    for population in POPULATIONS:
        results[population] = {}
        for fset in feature_sets:
            feats = feats_by_set[fset]
            reg = reg_for(fset)
            oof = np.full((n + m, labels.shape[1]), np.nan, dtype=np.float64)
            for k, mask in enumerate(masks):
                train = np.r_[mask, mask[bg_pair] if population.endswith("1to1") else np.zeros(m, bool)]
                cal = fit_logistic(feats[train], all_labels[train], feature_set=fset, l2=reg)
                oof[held_out[k]] = _apply_feature_matrix(feats[held_out[k]], cal)
            results[population][fset] = {view: evaluate(all_labels[rows], oof[rows])
                                         for view, rows in views.items()}
        chosen = min(feature_sets, key=lambda fset: results[population][fset][population]["log_loss"])
        rows = views[population]
        final_cal = fit_logistic(feats_by_set[chosen][rows], all_labels[rows],
                                 feature_set=chosen, l2=reg_for(chosen))
        calibrators[population] = dict(final_cal, fitting_population=population, training_examples=int(rows.sum()))
    return calibrators, {
        "folds": fold_records,
        "results": results,
        "selected": {p: c["feature_set"] for p, c in calibrators.items()},
    }


def report_markdown(study: dict) -> str:
    lines = [
        "# Regressor probability calibration",
        "",
        "Out-of-fold estimates from five spatially blocked validation folds (no test data).",
        "",
        "| Fitted on | Feature set | Evaluated on | Log loss | Brier | ECE (10 bins) | Breadth MAE | Breadth bias |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for population in POPULATIONS:
        for fset, by_view in study["results"][population].items():
            for view, r in by_view.items():
                lines.append(
                    f"| {population} | {fset} | {view} | {r['log_loss']:.5f} | {r['brier']:.5f} | "
                    f"{r['macro_ece10']:.5f} | {r['breadth']['mae']:.4f} | {r['breadth']['bias']:+.4f} |"
                )
    lines += [
        "",
        f"Selected (lowest out-of-fold log loss): {study['selected']}.",
        f"`regressor_calibration.json` holds both final calibrators; genome-wide screening uses `enhancers_plus_background_1to1`.",
    ]
    return "\n".join(lines) + "\n"


def calibrate_regressor_run(run_dir: Path, classification_data: Path, device_name: str = "auto",
                          batch_size: int = 64) -> tuple[dict, dict]:
    """Predict validation enhancers + matched backgrounds, run spatial CV study, and save calibration files."""
    run_dir = Path(run_dir)
    classification_data = Path(classification_data)
    device = resolve_device(device_name)
    model, _ = load_regressor(run_dir / "best_model.pt")

    validation = load_split(classification_data, "validation")
    background = load_background(classification_data, "validation", validation)
    enh_a, enh_h = predict_regressor_codes(model, validation["sequence"], device, batch_size=batch_size)
    bg_a, bg_h = predict_regressor_codes(model, background["sequence"], device, batch_size=batch_size)

    calibrators, study = regressor_calibration_study(
        enh_a, enh_h, validation["labels"], validation["chrom"], validation["summit"],
        bg_a, bg_h, background["chrom"], background["start"], background["end"], background["enhancer_index"],
    )
    write_json(run_dir / "regressor_calibration.json", calibrators)
    write_json(run_dir / "regressor_calibration_study.json", study)
    (run_dir / "regressor_calibration_report.md").write_text(report_markdown(study))
    return calibrators, study


def load_regressor_calibration(path: Path, population: str = DEFAULT_POPULATION) -> dict:
    value = read_json(path)
    return value.get(population, value)


def _combined_summary(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    summary = summarize(labels, probabilities)
    cal = evaluate(labels, probabilities)
    return {
        **summary,
        **cal,
        "breadth": {**summary["breadth"], **cal["breadth"]},
    }


def classification_metrics(labels: np.ndarray, probabilities: np.ndarray,
                           bg_probabilities: np.ndarray | None = None,
                           paired_index: np.ndarray | None = None) -> dict:
    """Compute held-out enhancer classification, calibration, and background separation metrics."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    out = {"enhancers_only": _combined_summary(labels, probabilities)}
    if bg_probabilities is not None:
        bg_probabilities = np.asarray(bg_probabilities, dtype=np.float64)
        comb_y = np.vstack((labels, np.zeros((len(bg_probabilities), labels.shape[1]), labels.dtype)))
        comb_p = np.vstack((probabilities, bg_probabilities))

        y_any = np.r_[(labels.sum(1) > 0).astype(np.int8), np.zeros(len(bg_probabilities), dtype=np.int8)]
        p_max_enh = probabilities.max(axis=1)
        p_max_bg = bg_probabilities.max(axis=1)
        p_union_enh = 1.0 - np.prod(1.0 - probabilities, axis=1)
        p_union_bg = 1.0 - np.prod(1.0 - bg_probabilities, axis=1)

        idx = np.arange(len(bg_probabilities)) if paired_index is None else np.asarray(paired_index)
        bg_sep = background_metrics(labels, probabilities, bg_probabilities, idx)
        out["enhancers_plus_background"] = {
            **_combined_summary(comb_y, comb_p),
            **bg_sep,
            "any_active_ap_max": average_precision(y_any, np.r_[p_max_enh, p_max_bg]),
            "any_active_ap_union": average_precision(y_any, np.r_[p_union_enh, p_union_bg]),
            "bg_moderate_frac": {
                "0.2_to_0.5": float(((p_max_bg >= 0.2) & (p_max_bg <= 0.5)).mean()),
                "0.3_to_0.7": float(((p_max_bg >= 0.3) & (p_max_bg <= 0.7)).mean()),
                "0.2_to_0.8": float(((p_max_bg >= 0.2) & (p_max_bg <= 0.8)).mean()),
            },
        }
    return out
