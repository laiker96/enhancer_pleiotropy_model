"""Tests for distillation sequence mutations, dataset bounds, and teacher-student training."""

from __future__ import annotations

import json
from pathlib import Path
import pickle

import numpy as np
import pytest
import torch
import yaml

from conftest import repository_config
from enhancer_pleiotropy_model.cli import build_parser, main
from enhancer_pleiotropy_model.config import load_config
from enhancer_pleiotropy_model.data.mutations import (
    DistillationDataset, MutationConfig, make_distill_loader, mutate_sequence,
)
from enhancer_pleiotropy_model.data.prepare import prepare
from enhancer_pleiotropy_model.data.regression import Window, read_windows, reverse_complement
from enhancer_pleiotropy_model.data.tracks import Tracks
from enhancer_pleiotropy_model.data.windows import split_regions
from enhancer_pleiotropy_model.constants import CONTEXTS
from enhancer_pleiotropy_model.models import load_regressor

ROOT = Path(__file__).resolve().parents[1]
TINY_TEACHER = [
    "training.mixed_precision=none", "training.epochs=1", "training.batch_size=4",
    "training.eval_batch_size=8", "training.max_batches_per_epoch=2", "training.max_validation_batches=2",
]
TINY_DISTILL = [
    "architecture=cnn", "model.width_scale=1.0", "model.assay_interaction=none",
    "training.mixed_precision=none", "training.compile=false", "training.num_workers=0",
    "training.fast_path=true", "training.batch_size=4", "training.eval_batch_size=8",
    "training.max_batches_per_epoch=2", "training.max_validation_batches=2",
    "training.post_warmup_decay_epochs=1", "training.snapshot_every_epochs=1",
]


def _overrides(values: list[str]) -> list[str]:
    return [item for value in values for item in ("--set", value)]


@pytest.fixture(scope="session")
def distill_tracks(workspace: Path) -> Path:
    prepare(load_config(workspace / "data.yaml"), only="tracks")
    return workspace / "data/tracks"


def test_mutate_sequence_edits_length_and_determinism():
    seq = "ACGT" * 200 + "NNNN" + "TGCA" * 100  # 1,204 bp with Ns in interior
    n_start = 800

    # Clean bypass returns exact uppercase sequence
    clean_cfg = MutationConfig(substitution_rate=0.5, sv_probability=1.0, clean_probability=1.0)
    assert mutate_sequence(seq.lower(), np.random.default_rng(1), clean_cfg) == seq

    # Substitutions mutate ACGT while leaving N untouched and are deterministic
    sub_cfg = MutationConfig(substitution_rate=0.5, sv_probability=0.0, clean_probability=0.0)
    out1 = mutate_sequence(seq, np.random.default_rng(7), sub_cfg)
    out2 = mutate_sequence(seq, np.random.default_rng(7), sub_cfg)
    assert out1 == out2 and len(out1) == len(seq)
    assert out1[n_start:n_start + 4] == "NNNN"
    diffs = sum(a != b for a, b in zip(seq, out1, strict=True))
    assert 350 < diffs < 550

    # Deletion refills exact length using left_flank tail and right_flank head
    del_cfg = MutationConfig(substitution_rate=0.0, sv_probability=1.0, sv_min_bp=8, sv_max_bp=8,
                             sv_types=("deletion",), sv_margin_bp=10, clean_probability=0.0)
    left_flank = "GGGGGGGGGGGGGGGG"
    right_flank = "TTTTTTTTTTTTTTTT"
    out_del = mutate_sequence("A" * 64, np.random.default_rng(3), del_cfg,
                              left_flank=left_flank, right_flank=right_flank)
    assert len(out_del) == 64
    assert out_del[:4] == left_flank[-4:] and out_del[-4:] == right_flank[:4]
    assert set(out_del[4:-4]) == {"A"}

    # Deletion without flanks still preserves exact length via ACGT fallback
    out_del_noflank = mutate_sequence("C" * 64, np.random.default_rng(3), del_cfg)
    assert len(out_del_noflank) == 64 and set(out_del_noflank) <= set("ACGT")

    # Insertion preserves exact length
    ins_cfg = MutationConfig(substitution_rate=0.0, sv_probability=1.0, sv_min_bp=10, sv_max_bp=10,
                             sv_types=("insertion",), sv_margin_bp=10, clean_probability=0.0)
    out_ins = mutate_sequence("A" * 64, np.random.default_rng(5), ins_cfg)
    assert len(out_ins) == 64 and set(out_ins) <= set("ACGT")

    # Inversion flips an internal slice into its reverse complement
    inv_cfg = MutationConfig(substitution_rate=0.0, sv_probability=1.0, sv_min_bp=12, sv_max_bp=12,
                             sv_types=("inversion",), sv_margin_bp=10, clean_probability=0.0)
    base = ("AAACCCTTTGGG" * 6)[:64]
    out_inv = mutate_sequence(base, np.random.default_rng(11), inv_cfg)
    assert len(out_inv) == 64 and out_inv != base
    changed = [i for i, (a, b) in enumerate(zip(base, out_inv, strict=True)) if a != b]
    lo, hi = min(changed), max(changed) + 1
    assert hi - lo <= 12
    assert out_inv[lo:hi] == reverse_complement(base[lo:hi])

    with pytest.raises(ValueError):
        MutationConfig(substitution_rate=1.2)
    with pytest.raises(ValueError):
        MutationConfig(sv_types=("translocation",))
    with pytest.raises(ValueError):
        MutationConfig(sv_min_bp=10, sv_max_bp=5)


def test_distillation_dataset_split_bounds_and_pickling(workspace: Path, distill_tracks: Path):
    data = workspace / "data/regression"
    tracks = Tracks(distill_tracks, CONTEXTS)
    splits = json.loads((data / "prepared.json").read_text())["config"]["splits"]
    intervals = split_regions({c: range(n) for c, n in tracks.lengths.items()}, splits)
    windows = read_windows(data / "windows.tsv.gz")["train"][:16]

    mut_cfg = MutationConfig(substitution_rate=0.04, sv_probability=1.0, sv_min_bp=10, sv_max_bp=20,
                             sv_types=("deletion", "insertion", "inversion"), clean_probability=0.0)
    ds = DistillationDataset(windows, tracks=tracks, split_intervals=intervals, max_shift=32,
                             rc_probability=0.5, mutation=mut_cfg, seed=9)
    for i, w in enumerate(windows):
        assert w.start + ds.lowest[i] >= ds.region_lo[i]
        assert w.end + ds.highest[i] <= ds.region_hi[i]

    # Flanks around a boundary window must never cross region_lo/region_hi
    tiny_intervals = {"chrA": [(1000, 3048, "train")]}
    edge_win = [Window("edge", "genomic_background", "chrA", 1000, 3048, "train",
                       tracks.sequence("chrA", 1000, 3048))]
    edge_ds = DistillationDataset(
        edge_win, tracks=tracks, split_intervals=tiny_intervals, max_shift=16, rc_probability=0.0,
        mutation=MutationConfig(substitution_rate=0.0, sv_probability=1.0, sv_min_bp=20, sv_max_bp=20,
                                sv_types=("deletion",), clean_probability=0.0),
        seed=1,
    )
    assert edge_ds.lowest[0] == 0 and edge_ds.highest[0] == 0
    assert len(edge_ds[0]) == 2048

    ds_reloaded = pickle.loads(pickle.dumps(ds))
    loader0 = make_distill_loader(ds, batch_size=4, epoch=1, seed=9, num_workers=0)
    loader_reloaded = make_distill_loader(ds_reloaded, batch_size=4, epoch=1, seed=9, num_workers=0)
    loader2 = make_distill_loader(ds, batch_size=4, epoch=1, seed=9, num_workers=2)
    assert loader0.num_workers == 0 and loader2.num_workers == 2 and loader2.prefetch_factor == 2

    batches_a = list(loader0)
    batches_b = list(loader_reloaded)
    assert len(batches_a) == len(batches_b) > 0
    for left, right in zip(batches_a, batches_b, strict=True):
        for key in left:
            assert torch.equal(left[key], right[key])

    ds.set_epoch(2)
    loader_ep2 = list(make_distill_loader(ds, batch_size=4, epoch=2, seed=9, num_workers=0))
    assert not torch.equal(batches_a[0]["one_hot"], loader_ep2[0]["one_hot"])


def test_distill_regressor_validation_fidelity_and_resume(workspace: Path, distill_tracks: Path, tmp_path: Path):
    teacher_root = tmp_path / "teachers"
    teacher_ckpts = []
    for seed in (11, 12):
        out = teacher_root / f"seed_{seed}"
        main(["train-regressor", "--config", str(ROOT / "configs/regressor.yaml"), "--architecture", "cnn",
              *_overrides(repository_config("regression", workspace, output=str(out), seed=seed) + TINY_TEACHER)])
        ckpt = out / "cnn/best_model.pt"
        assert ckpt.is_file()
        teacher_ckpts.append(str(ckpt))

    student_out = tmp_path / "student_val"
    common = [
        f"data={workspace / 'data/regression'}",
        f"tracks={distill_tracks}",
        f"output={student_out}",
        "device=cpu",
        f"distillation.teachers={json.dumps(teacher_ckpts)}",
        "distillation.substitution_rate=0.04",
        "distillation.sv_probability=0.5",
        "training.all_folds=false",
        "training.max_shift_bp=8",
        "training.ema_decay=0.9",
        "training.rc_consistency_weight=0.5",
        *TINY_DISTILL,
    ]
    main(["distill-regressor", "--config", str(ROOT / "configs/distill_v2.yaml"),
          *_overrides([*common, "training.epochs=2", "training.checkpoint_every_batches=1"])])

    run = student_out / "cnn"
    best = run / "best_model.pt"
    assert best.is_file()
    for ep in (1, 2):
        assert (run / "checkpoints" / f"epoch_{ep:03d}.pt").is_file()
    model, meta = load_regressor(best)
    assert meta["epoch"] in (1, 2) and len(meta["teachers"]) == 2
    assert model.context_count == len(CONTEXTS)
    history = json.loads((run / "history.json").read_text())
    assert len(history) == 2
    assert np.isfinite(history[0]["teacher_fidelity"]["atac"]["window_mean_r"])
    assert np.isfinite(history[0]["teacher_fidelity"]["h3k27ac"]["window_mean_r"])

    # Resuming with identical config verifies signature + state restoration cleanly
    main(["distill-regressor", "--config", str(ROOT / "configs/distill_v2.yaml"), "--resume",
          *_overrides([*common, "training.epochs=2", "training.checkpoint_every_batches=1"])])
    assert len(json.loads((run / "history.json").read_text())) == 2

    # Changing teacher ensemble must reject --resume
    changed = [c if not c.startswith("distillation.teachers=")
               else f"distillation.teachers={json.dumps([teacher_ckpts[0]])}" for c in common]
    with pytest.raises(ValueError, match="teachers changed"):
        main(["distill-regressor", "--config", str(ROOT / "configs/distill_v2.yaml"), "--resume",
              *_overrides([*changed, "training.epochs=2", "training.checkpoint_every_batches=1"])])


def test_distill_regressor_all_folds_and_stochastic_teachers(workspace: Path, distill_tracks: Path, tmp_path: Path):
    teacher_root = tmp_path / "teachers_glob"
    for seed in (21, 22):
        main(["train-regressor", "--config", str(ROOT / "configs/regressor.yaml"), "--architecture", "cnn",
              *_overrides(repository_config("regression", workspace,
                                            output=str(teacher_root / f"seed_{seed}"), seed=seed) + TINY_TEACHER)])

    data_cfg = yaml.safe_load((workspace / "data.yaml").read_text())
    all_dir = tmp_path / "data_all"
    data_cfg["output"] = str(all_dir)
    data_cfg["allow_empty_eval"] = True
    data_cfg["splits"] = {
        "train": {"chromosomes": ["chrA", "chrB", "chrC"], "regions": []},
        "validation": {"chromosomes": [], "regions": []},
        "test": {"chromosomes": [], "regions": []},
    }
    cfg_path = tmp_path / "data_all.yaml"
    cfg_path.write_text(yaml.safe_dump(data_cfg))
    prepare(load_config(cfg_path), only="regression")

    student_out = tmp_path / "student_all"
    glob_pattern = str(teacher_root / "seed_*" / "cnn" / "best_model.pt")
    args = [
        "distill-regressor", "--config", str(ROOT / "configs/distill_v2.yaml"),
        *_overrides([
            f"data={all_dir / 'regression'}", f"tracks={distill_tracks}", f"output={student_out}",
            "device=cpu", f"distillation.teachers={glob_pattern}",
            "distillation.teachers_per_step=1", "distillation.teacher_strand_average=false",
            "training.all_folds=true", "training.epochs=1", "training.max_shift_bp=8",
            "training.rc_consistency_weight=0.5", *TINY_DISTILL,
        ]),
    ]
    main(args)
    run = student_out / "cnn"
    assert (run / "best_model.pt").is_file()
    assert (run / "checkpoints/epoch_001.pt").is_file()
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["best_epoch"] == 1 and metrics["best_validation_score"] is None
    assert len(metrics["teachers"]) == 2
    main([*args, "--resume"])
    assert len(json.loads((run / "history.json").read_text())) == 1


def test_cli_distill_regressor_parser():
    args = build_parser().parse_args([
        "distill-regressor", "--config", str(ROOT / "configs/distill_v2.yaml"), "--resume",
    ])
    assert args.command == "distill-regressor" and args.resume is True
    assert args.config == ROOT / "configs/distill_v2.yaml"
