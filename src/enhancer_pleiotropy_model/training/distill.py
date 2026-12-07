"""Train a student regressor to match an ensemble of frozen teacher regressors."""

from __future__ import annotations

import glob
import hashlib
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch

from ..config import without_private
from ..constants import ASSAYS, ATAC_BINS, CONTEXTS, H3K27AC_BINS, H3K27AC_OUTPUT_POOL_SIZE
from ..data.mutations import DistillationDataset, MutationConfig, make_distill_loader
from ..data.regression import ProfileDataset, load_profiles, make_loader, profile_means, read_windows
from ..data.tracks import Tracks
from ..data.windows import split_regions
from ..io import read_json, sha256_file, write_json
from ..models import load_regressor, make_regressor, set_unpadded
from .common import atomic_torch_save, capture_rng_state, resolve_device, restore_rng_state, seed_everything
from .losses import AlphaGenomeProfileLoss
from .regression_metrics import assay_metrics, per_context, scientific_composite
from .regressor import (WarmupPlateauScheduler, autocast, evaluate, log, make_ema, optimizer_step,
                        strand_consistency, strand_pair, total_loss)


def resolve_teacher_paths(spec: str | Path | Sequence[str | Path] | None) -> list[Path]:
    """Expand explicit checkpoint paths and globs into a deduplicated, verified list."""
    if spec is None:
        raise ValueError("distillation.teachers must name one or more teacher checkpoints")
    items = [spec] if isinstance(spec, (str, Path)) else list(spec)
    resolved: list[Path] = []
    seen: set[Path] = set()
    for item in items:
        text = str(item)
        matches = sorted(Path(p) for p in glob.glob(text)) if any(c in text for c in "*?[") else [Path(text)]
        if not matches:
            raise FileNotFoundError(f"Teacher pattern {text!r} matched no files")
        for path in matches:
            key = path.resolve()
            if key not in seen:
                if not path.is_file():
                    raise FileNotFoundError(f"Missing teacher checkpoint: {path}")
                seen.add(key)
                resolved.append(path)
    if not resolved:
        raise ValueError("distillation.teachers must match at least one checkpoint")
    return resolved


def _load_teachers(paths: Sequence[Path], device: torch.device, *, fast_path: bool, compile_models: bool):
    models, records, scalings, target_mean_list = [], [], [], []
    for path in paths:
        model, ckpt = load_regressor(path)
        scaling = ckpt.get("output_scaling")
        if scaling is None:
            raise ValueError(f"{path}: teacher checkpoint is missing output_scaling")
        if fast_path:
            set_unpadded(model)
        model = model.to(device).eval()
        for param in model.parameters():
            param.requires_grad_(False)
        step_model = torch.compile(model) if compile_models and device.type == "cuda" else model
        models.append(step_model)
        scalings.append(scaling)
        if ckpt.get("training_target_means") is not None:
            target_mean_list.append(ckpt["training_target_means"])
        records.append({
            "path": str(path),
            "sha256": sha256_file(path),
            "epoch": ckpt.get("epoch"),
            "architecture": ckpt.get("architecture_name"),
        })
    track_means = {assay: np.mean([np.asarray(s[assay], np.float32) for s in scalings], axis=0) for assay in ASSAYS}
    target_means = None
    if len(target_mean_list) == len(paths):
        target_means = {assay: np.mean([np.asarray(t[assay], np.float32) for t in target_mean_list], axis=0)
                        for assay in ASSAYS}
    return models, records, track_means, target_means


def _select_teachers(teachers: list, teachers_per_step: int | None, seed: int, epoch: int, step_idx: int) -> list:
    if teachers_per_step is None or teachers_per_step >= len(teachers):
        return teachers
    if teachers_per_step < 1:
        raise ValueError("distillation.teachers_per_step must be >= 1 or null")
    digest = hashlib.sha256(f"teachers\t{seed}\t{epoch}\t{step_idx}".encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "big"))
    indices = torch.randperm(len(teachers), generator=generator)[:teachers_per_step].tolist()
    return [teachers[i] for i in indices]


def _teacher_predict_batch(teachers: Sequence[torch.nn.Module], x: torch.Tensor, mask: torch.Tensor,
                           atac_mask: torch.Tensor, h3_mask: torch.Tensor, *, strand_average: bool,
                           precision: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen teachers under inference_mode and return regular autograd-safe target tensors."""
    with torch.inference_mode(), autocast(device, precision):
        if strand_average:
            x_rc, m_rc = x.flip((1, 2)), mask.flip(1)
            am_rc, hm_rc = atac_mask.flip(1), h3_mask.flip(1)
        sum_a = sum_h = None
        for teacher in teachers:
            fa, fh = teacher(x, mask, atac_mask, h3_mask)
            if strand_average:
                ra, rh = teacher(x_rc, m_rc, am_rc, hm_rc)
                pa = 0.5 * (fa.float() + ra.float().flip(1))
                ph = 0.5 * (fh.float() + rh.float().flip(1))
            else:
                pa, ph = fa.float(), fh.float()
            sum_a = pa if sum_a is None else sum_a + pa
            sum_h = ph if sum_h is None else sum_h + ph
        inv = 1.0 / len(teachers)
        atac_t = (sum_a * inv).clamp_min_(0.0)
        h3_t = (sum_h * inv).clamp_min_(0.0)
    return atac_t.clone(), h3_t.clone()


def _input_tensors(batch: dict[str, torch.Tensor], device: torch.device):
    names = ("one_hot", "attention_mask", "atac_target_mask", "h3k27ac_target_mask")
    return tuple(batch[name].to(device, non_blocking=True) for name in names)


@torch.no_grad()
def _precompute_validation_teachers(teachers: Sequence[torch.nn.Module], loader, device: torch.device,
                                    precision: str, max_batches: int | None) -> dict[str, np.ndarray]:
    outputs: dict[str, list[np.ndarray]] = {assay: [] for assay in ASSAYS}
    for index, batch in enumerate(loader, start=1):
        x, mask, atac_mask, h3_mask = _input_tensors(batch, device)
        pa, ph = _teacher_predict_batch(teachers, x, mask, atac_mask, h3_mask,
                                        strand_average=True, precision=precision, device=device)
        outputs["atac"].append(pa.cpu().numpy())
        outputs["h3k27ac"].append(ph.cpu().numpy())
        if max_batches and index >= max_batches:
            break
    return {assay: np.concatenate(chunks) for assay, chunks in outputs.items()}


def distill_regressor(config: dict[str, Any], *, resume: bool = False) -> Path:
    """Distill a frozen ensemble of regressors into a single student regressor."""
    architecture = config["architecture"]
    seed = int(config["seed"])
    t = config["training"]
    distill_cfg = config.get("distillation") or {}
    precision = str(t["mixed_precision"]).lower()
    precision = "no" if precision in ("no", "none", "false", "off") else precision
    if precision not in ("no", "fp16", "bf16"):
        raise ValueError("training.mixed_precision must be fp16, bf16 or none")
    device = resolve_device(config["device"])
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("fp16 training needs a GPU; use --set training.mixed_precision=none on CPU")
    deterministic = bool(t.get("deterministic", True))
    seed_everything(seed, device, deterministic=deterministic)
    tf32 = bool(t.get("tf32", False))
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.set_float32_matmul_precision("high" if tf32 else "highest")

    data = Path(config["data"])
    output = Path(config["output"]) / architecture
    last_path, best_path = output / "last_checkpoint.pt", output / "best_model.pt"
    if not resume and best_path.exists():
        raise FileExistsError(f"{output} already contains a distilled model; use --resume or another output")

    fast_path = bool(t.get("fast_path", False))
    compile_teachers = bool(distill_cfg.get("compile_teachers", False))
    teacher_paths = resolve_teacher_paths(distill_cfg.get("teachers"))
    teachers, teacher_records, track_means, target_means = _load_teachers(
        teacher_paths, device, fast_path=fast_path, compile_models=compile_teachers)
    teachers_per_step = distill_cfg.get("teachers_per_step")
    if teachers_per_step is not None:
        teachers_per_step = int(teachers_per_step)
        if teachers_per_step < 1:
            raise ValueError("distillation.teachers_per_step must be >= 1 or null")
    teacher_strand_average = bool(distill_cfg.get("teacher_strand_average", True))
    mutation = MutationConfig.from_dict(distill_cfg)

    all_folds = bool(t.get("all_folds", False))
    windows_path = data / "windows.tsv.gz"
    windows = read_windows(windows_path, allow_empty_eval=all_folds)
    has_validation = len(windows["validation"]) > 0
    if not has_validation and not all_folds:
        raise ValueError("Empty validation split requires training.all_folds=true")
    counts = {split: len(values) for split, values in windows.items()}

    pool = H3K27AC_OUTPUT_POOL_SIZE
    max_shift = int(t.get("max_shift_bp") or 0)
    tracks = None
    split_intervals = None
    if config.get("tracks"):
        tracks = Tracks(Path(config["tracks"]), CONTEXTS)
        splits = read_json(data / "prepared.json")["config"]["splits"]
        split_intervals = split_regions({c: range(n) for c, n in tracks.lengths.items()}, splits,
                                        allow_empty_eval=all_folds)
    elif max_shift:
        raise ValueError("training.max_shift_bp needs `tracks`: the directory written by prepare-data --only tracks")

    train_set = DistillationDataset(
        windows["train"], tracks=tracks, split_intervals=split_intervals,
        max_shift=max_shift, rc_probability=float(t["rc_probability"]),
        mutation=mutation, seed=seed,
    )
    num_workers = int(t.get("num_workers") or 0)
    snapshot_every = int(t.get("snapshot_every_epochs") or 0)
    if num_workers < 0:
        raise ValueError("training.num_workers must be >= 0")
    if snapshot_every < 0:
        raise ValueError("training.snapshot_every_epochs must be >= 0")

    profiles_dir = data / "profiles" / "atac"
    if has_validation or (target_means is None and profiles_dir.is_dir()):
        atac, _ = load_profiles(data / "profiles" / "atac", windows_path, counts)
        h3, _ = load_profiles(data / "profiles" / "h3k27ac", windows_path, counts)
    else:
        atac = h3 = None

    if target_means is None:
        if atac is not None and h3 is not None:
            target_means = {"atac": profile_means(atac["train"]), "h3k27ac": profile_means(h3["train"], pool)}
        else:
            target_means = {assay: track_means[assay].copy() for assay in ASSAYS}

    validation_loader = None
    regulatory = None
    val_teacher_preds = None
    if has_validation:
        assert atac is not None and h3 is not None
        validation_set = ProfileDataset(windows["validation"], atac["validation"], h3["validation"], pool,
                                        training=False, rc_probability=0, seed=seed)
        validation_loader = make_loader(validation_set, batch_size=int(t["eval_batch_size"]), epoch=0, seed=seed,
                                        training=False, pin_memory=device.type == "cuda", num_workers=num_workers)
        regulatory = np.asarray([w.source != "genomic_background" for w in windows["validation"]])
        val_teacher_preds = _precompute_validation_teachers(
            teachers, validation_loader, device, precision, t.get("max_validation_batches"))

    output_scaling = {assay: values.tolist() for assay, values in track_means.items()}
    model_cfg = config["model"]
    model_kwargs: dict[str, Any] = {}
    for key in ("width_scale", "convolution_filters", "condition_stem",
                "assay_interaction", "assay_interaction_layers"):
        if key in model_cfg and model_cfg[key] is not None:
            model_kwargs[key] = model_cfg[key]
    student = make_regressor(architecture, output_scaling, float(model_cfg["dropout"]),
                             float(model_cfg["head_dropout"]), **model_kwargs).to(device)
    student.initialize_output_means(target_means["atac"], target_means["h3k27ac"])
    loss_cfg = config["loss"]
    weights = {k: float(loss_cfg[k]) for k in ("positional_weight", "cross_context_weight", "auxiliary_weight")}
    criteria = tuple(AlphaGenomeProfileLoss(track_means[assay], bins=bins, **weights).to(device)
                     for assay, bins in (("atac", ATAC_BINS), ("h3k27ac", H3K27AC_BINS)))
    optimizer = torch.optim.AdamW(student.parameters(), lr=float(t["max_learning_rate"]),
                                  weight_decay=float(t["weight_decay"]))
    batch_size, epochs = int(t["batch_size"]), int(t["epochs"])
    batches_per_epoch = math.ceil(len(train_set) / batch_size)
    scheduler = WarmupPlateauScheduler(
        optimizer, float(t["max_learning_rate"]), float(t["post_warmup_learning_rate"]),
        warmup_steps=max(1, round(epochs * batches_per_epoch * float(t["warmup_fraction"]))),
        decay_steps=max(0, round(batches_per_epoch * float(t["post_warmup_decay_epochs"]))),
        plateau_factor=float(t["plateau_factor"]), plateau_patience=int(t["plateau_patience"]),
        plateau_threshold=float(t["plateau_threshold"]), minimum_learning_rate=float(t["minimum_learning_rate"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")
    if fast_path:
        set_unpadded(student)
    ema = make_ema(student, float(t.get("ema_decay") or 0))
    step_model = torch.compile(student) if t.get("compile", False) else student
    rc_weight = float(t.get("rc_consistency_weight") or 0)
    signature = {
        "config": without_private(config),
        "windows_sha256": sha256_file(windows_path),
        "teachers": [r["sha256"] for r in teacher_records],
    }
    progress: dict[str, Any] = {
        "next_epoch": 0, "next_batch": 0, "history": [], "best_score": -math.inf, "best_epoch": 0,
    }

    def checkpoint_payload(selected_model: torch.nn.Module, epoch_number: int, score: float | None) -> dict[str, Any]:
        return {
            "kind": "regressor", "architecture": architecture, "contexts": list(CONTEXTS),
            "model_kwargs": model_kwargs, "state_dict": selected_model.state_dict(),
            "output_scaling": output_scaling, "epoch": epoch_number, "validation_score": score,
            "training_target_means": {a: np.asarray(v, np.float32).tolist() for a, v in target_means.items()},
            "teachers": teacher_records,
            "config": without_private(config), "windows_sha256": signature["windows_sha256"],
        }

    def save_state() -> None:
        atomic_torch_save({"kind": "regressor_distill_state", "signature": signature,
                           "model": student.state_dict(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                           "ema": ema.state_dict() if ema is not None else None,
                           "rng": capture_rng_state(device), "progress": progress}, last_path)

    if resume and last_path.is_file():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Configuration, data, or teachers changed since this run started; cannot resume")
        student.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for values in optimizer.state.values():
            for key, value in values.items():
                if torch.is_tensor(value):
                    values[key] = value.to(device)
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        restore_rng_state(state["rng"], device)
        progress = state["progress"]
        log(f"resuming {architecture} distillation at epoch {progress['next_epoch'] + 1}, batch {progress['next_batch']}")

    output.mkdir(parents=True, exist_ok=True)
    log(f"distilling {len(teachers)} teacher(s) -> {architecture} student ({sum(p.numel() for p in student.parameters()):,} params): "
        f"{counts['train']:,} train / {counts['validation']:,} val windows, "
        f"sub={mutation.substitution_rate:.3f}, sv_p={mutation.sv_probability:.2f}, device {device}")

    max_batches = t.get("max_batches_per_epoch")
    checkpoint_every = int(t["checkpoint_every_batches"])
    for epoch in range(progress["next_epoch"], epochs):
        start_batch = progress["next_batch"] if epoch == progress["next_epoch"] else 0
        if not start_batch:
            progress["running"] = {"loss": 0.0, "n": 0}
        loader = make_distill_loader(train_set, batch_size=batch_size, epoch=epoch, seed=seed,
                                     start_batch=start_batch, pin_memory=device.type == "cuda", num_workers=num_workers)
        student.train()
        rng_state = torch.get_rng_state() if start_batch else None
        iterator = iter(loader)
        if rng_state is not None:
            torch.set_rng_state(rng_state)
        pending_loss = 0.0
        for relative, batch in enumerate(iterator, start=1):
            absolute = start_batch + relative
            x, mask, atac_mask, h3_mask = _input_tensors(batch, device)
            active_teachers = _select_teachers(teachers, teachers_per_step, seed, epoch, absolute)
            if teacher_strand_average:
                atac_y, h3_y = _teacher_predict_batch(
                    active_teachers, x, mask, atac_mask, h3_mask,
                    strand_average=True, precision=precision, device=device)
                if rc_weight:
                    x, mask, atac_mask, h3_mask, atac_y, h3_y = strand_pair(
                        x, mask, atac_mask, h3_mask, atac_y, h3_y)
            else:
                if rc_weight:
                    x = torch.cat((x, x.flip((1, 2))))
                    mask = torch.cat((mask, mask.flip(1)))
                    atac_mask = torch.cat((atac_mask, atac_mask.flip(1)))
                    h3_mask = torch.cat((h3_mask, h3_mask.flip(1)))
                atac_y, h3_y = _teacher_predict_batch(
                    active_teachers, x, mask, atac_mask, h3_mask,
                    strand_average=False, precision=precision, device=device)

            optimizer.zero_grad(set_to_none=True)
            with autocast(device, precision):
                predictions = step_model(x, mask, atac_mask, h3_mask)
                loss_value, _ = total_loss(predictions, (atac_y, h3_y), criteria)
                if rc_weight:
                    loss_value = loss_value + rc_weight * strand_consistency(predictions)
            skipped = optimizer_step(loss_value, student, optimizer, scheduler, scaler, float(t["gradient_clip_norm"]))
            if ema is not None and not skipped:
                ema.update_parameters(student)
            if fast_path:
                pending_loss = pending_loss + loss_value.detach().float() * len(atac_y)
            else:
                progress["running"]["loss"] += float(loss_value.item()) * len(atac_y)
            progress["running"]["n"] += len(atac_y)
            if fast_path and (absolute % 100 == 0 or absolute == batches_per_epoch
                              or (checkpoint_every and absolute % checkpoint_every == 0)):
                progress["running"]["loss"] += float(pending_loss)
                pending_loss = 0.0
            if absolute % 100 == 0 or absolute == batches_per_epoch:
                log(f"epoch {epoch + 1}/{epochs} batch {absolute}/{batches_per_epoch} "
                    f"distill_loss {progress['running']['loss'] / progress['running']['n']:.4f} "
                    f"lr {optimizer.param_groups[0]['lr']:.2e}")
            if checkpoint_every and absolute % checkpoint_every == 0:
                progress.update(next_epoch=epoch, next_batch=absolute)
                save_state()
            if max_batches and relative >= max_batches:
                break
        progress["running"]["loss"] += float(pending_loss)

        selected_model = ema.module if ema is not None else student
        train_loss = progress["running"]["loss"] / max(1, progress["running"]["n"])
        if has_validation:
            assert val_teacher_preds is not None
            losses, labels, predictions = evaluate(selected_model, validation_loader, criteria, device, precision,
                                                   t.get("max_validation_batches"))
            metrics = {assay: assay_metrics(labels[assay], predictions[assay], regulatory[:len(labels[assay])])
                       for assay in ASSAYS}
            score = scientific_composite(metrics)
            fidelity = {
                assay: {
                    "window_mean_r": per_context(
                        np.log1p(np.maximum(val_teacher_preds[assay], 0.0).mean(axis=1)),
                        np.log1p(np.maximum(predictions[assay], 0.0).mean(axis=1)),
                    )["macro"]["pearson"],
                }
                for assay in ASSAYS
            }
            scheduler.step_validation(score)
            improved = score > progress["best_score"]
        else:
            losses, metrics, score, fidelity = None, None, None, None
            improved = (epoch + 1 == epochs)

        progress["history"].append({
            "epoch": epoch + 1, "training_loss": train_loss,
            "validation_loss": losses, "validation_score": score, "selected": improved,
            "learning_rate": optimizer.param_groups[0]["lr"], "optimizer_steps": scheduler.optimizer_steps,
            "validation": metrics, "teacher_fidelity": fidelity,
        })
        payload = None
        if improved:
            progress.update(best_score=score, best_epoch=epoch + 1)
            payload = checkpoint_payload(selected_model, epoch + 1, score)
            atomic_torch_save(payload, best_path)
        if snapshot_every > 0 and ((epoch + 1) % snapshot_every == 0 or epoch + 1 == epochs):
            payload = payload or checkpoint_payload(selected_model, epoch + 1, score)
            atomic_torch_save(payload, output / "checkpoints" / f"epoch_{epoch + 1:03d}.pt")
        write_json(output / "history.json", progress["history"])
        progress.update(next_epoch=epoch + 1, next_batch=0)
        save_state()
        if has_validation:
            log(f"epoch {epoch + 1} validation score {score:.4f} (ATAC r {metrics['atac']['window_mean']['macro']['pearson']:.3f}, "
                f"H3K27ac r {metrics['h3k27ac']['window_mean']['macro']['pearson']:.3f} | "
                f"teacher fidelity ATAC {fidelity['atac']['window_mean_r']:.4f}, H3 {fidelity['h3k27ac']['window_mean_r']:.4f})"
                + ("  * best" if improved else ""))
        else:
            log(f"epoch {epoch + 1}/{epochs} distill loss {train_loss:.4f} (all-fold mode)")

    write_json(output / "metrics.json", {
        "architecture": architecture, "best_epoch": progress["best_epoch"],
        "best_validation_score": progress["best_score"],
        "checkpoint_sha256": sha256_file(best_path),
        "teachers": teacher_records,
        "history": progress["history"], "config": without_private(config),
    })
    score_text = "all-fold" if progress["best_score"] is None else f"score {progress['best_score']:.4f}"
    log(f"done: best epoch {progress['best_epoch']} ({score_text}) -> {best_path}")
    return best_path
