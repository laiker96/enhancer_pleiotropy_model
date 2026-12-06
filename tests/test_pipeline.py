"""End to end on synthetic inputs: prepare data, train, fine-tune, calibrate, predict (CPU)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import repository_config
from enhancer_pleiotropy_model.cli import main
from enhancer_pleiotropy_model.constants import CONTEXTS, SPLITS

ROOT = Path(__file__).resolve().parents[1]
TINY_REGRESSOR = ["training.mixed_precision=none", "training.epochs=2", "training.batch_size=4",
                  "training.eval_batch_size=8", "training.max_batches_per_epoch=3", "training.max_validation_batches=4"]
TINY_CLASSIFIER = ["training.epochs=2", "training.batch_size=8", "training.max_batches_per_epoch=3"]


def overrides(values):
    return [item for value in values for item in ("--set", value)]


def test_prepared_datasets(workspace):
    data = workspace / "data"
    windows = pd.read_csv(data / "regression/windows.tsv.gz", sep="\t")
    assert set(windows.split) == set(SPLITS)
    assert (windows.end - windows.start == 2048).all()
    assert {"genomic_background", "atac_h3k27ac_peak_overlap"} <= set(windows.source)
    assert not ((windows.chrom == "chrA") & (windows.start < 101_000) & (windows.end > 100_000)).any()
    atac = np.load(data / "regression/profiles/atac/train_profiles.npy")
    assert atac.shape == ((windows.split == "train").sum(), 32, 8) and atac.min() >= 0
    enhancers = pd.read_csv(data / "classification/enhancers.tsv.gz", sep="\t")
    catalog = pd.read_csv(workspace / "inputs/master_elements_wide.tsv.gz", sep="\t")
    active = catalog[[f"{c}__h3k27ac_active" for c in CONTEXTS]].any(axis=1)
    expected = catalog[active & (catalog.regulatory_class != "promoter_associated") & (catalog.blacklist_overlap == 0)]
    assert list(enhancers.master_dhs_id) == list(expected.master_dhs_id)
    for split in SPLITS:
        with np.load(data / f"classification/background/{split}.npz") as bg:
            assert bg["sequence"].shape[1] == 2048 and not bg["labels"].any()
            assert np.abs(bg["background_gc"] - bg["enhancer_gc"]).max() <= .05 + 1e-9


@pytest.mark.parametrize("architecture", ["cnn", "attention", "dense", "enhancernet_cnn", "enhancernet_attention"])
def test_train_regressor(workspace, architecture):
    main(["train-regressor", "--config", str(ROOT / "configs/regressor.yaml"), "--architecture", architecture,
          *overrides(repository_config("regression", workspace) + TINY_REGRESSOR)])
    run = workspace / "runs/regressors" / architecture
    assert (run / "best_model.pt").is_file()
    assert len(json.loads((run / "history.json").read_text())) == 2


def test_resume_regressor_is_noop_after_completion(workspace):
    args = ["train-regressor", "--config", str(ROOT / "configs/regressor.yaml"), "--architecture", "cnn", "--resume",
            *overrides(repository_config("regression", workspace) + TINY_REGRESSOR)]
    main(args)
    assert len(json.loads((workspace / "runs/regressors/cnn/history.json").read_text())) == 2


def test_train_regressor_v2_options(workspace):
    """EMA weights and the strand-consistency penalty: trains, saves the averaged weights, resumes."""
    import torch
    from enhancer_pleiotropy_model.models import load_regressor
    v2 = ["training.ema_decay=0.9", "training.rc_consistency_weight=0.5", "training.fast_path=true"]
    args = ["train-regressor", "--config", str(ROOT / "configs/regressor.yaml"), "--architecture", "cnn",
            *overrides(repository_config("regression", workspace, output=str(workspace / "runs/regressors_v2"))
                       + TINY_REGRESSOR + v2)]
    main(args)
    run = workspace / "runs/regressors_v2/cnn"
    state = torch.load(run / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    assert state["ema"] is not None and int(state["ema"]["n_averaged"]) == 6
    best = torch.load(run / "best_model.pt", map_location="cpu", weights_only=False)
    averaged = {k.removeprefix("module."): v for k, v in state["ema"].items() if k.startswith("module.")}
    if best["epoch"] == 2:
        assert all(torch.equal(best["state_dict"][k], averaged[k]) for k in best["state_dict"])
    assert not all(torch.equal(best["state_dict"][k], state["model"][k]) for k in best["state_dict"])
    load_regressor(run / "best_model.pt")
    main(args + ["--resume"])
    assert len(json.loads((run / "history.json").read_text())) == 2


@pytest.mark.parametrize("architecture,init", [("cnn", "pretrained"), ("cnn", "scratch"),
                                               ("dense", "pretrained"), ("enhancernet_attention", "pretrained")])
def test_train_classifier_calibrate_predict(workspace, architecture, init):
    if init == "pretrained" and not (workspace / "runs/regressors" / architecture / "best_model.pt").is_file():
        test_train_regressor(workspace, architecture)
    main(["train-classifier", "--config", str(ROOT / "configs/classifier.yaml"), "--architecture", architecture,
          "--init", init, "--seed", "7",
          *overrides(repository_config("classification", workspace,
                                       regressors=workspace / "runs/regressors") + TINY_CLASSIFIER)])
    run = workspace / "runs/classifiers" / f"{architecture}_{init}_7"
    history = json.loads((run / "history.json").read_text())
    assert len(history) == 2 and "background_metrics" in history[0]
    main(["calibrate", str(run), "--device", "cpu"])
    calibration = json.loads((run / "calibration.json").read_text())
    assert set(calibration) == {"enhancers_only", "enhancers_plus_background_1to1"}
    assert len(calibration["enhancers_only"]["a"]) == 8 and min(calibration["enhancers_only"]["a"]) > 0
    assert (run / "calibration_report.md").is_file()
    bed = workspace / "regions.bed"
    bed.write_text("chrB\t20000\t20300\tregion_1\nchrC\t50000\t50500\tregion_2\n")
    main(["predict", str(run / "best_model.pt"), "--bed", str(bed), "--genome",
          str(workspace / "inputs/dm6.fa"), "--output", str(run / "predictions.tsv"), "--device", "cpu"])
    predictions = pd.read_csv(run / "predictions.tsv", sep="\t")
    assert list(predictions.id) == ["region_1", "region_2"]
    assert predictions[[f"p_{c}" for c in CONTEXTS]].apply(lambda v: v.between(0, 1)).all().all()


def test_manuscript_lists_35_runs(capsys):
    import os
    os.chdir(ROOT)
    main(["manuscript"])
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("epm")]
    assert len(lines) == 35
    assert sum("train-regressor" in line for line in lines) == 5


def test_attribution_maps(workspace):
    run = workspace / "runs/classifiers/cnn_pretrained_7"
    if not (run / "calibration.json").is_file():
        test_train_classifier_calibrate_predict(workspace, "cnn", "pretrained")
    output = workspace / "runs/attribution"
    args = ["attribute", "--config", str(ROOT / "configs/attribution.yaml"), "--device", "cpu", "--limit", "1",
            *overrides([f"classifier={run / 'best_model.pt'}", f"data={workspace / 'data/classification'}",
                        f"output={output}", "references=4", "steps=4", "enhancers_per_chunk=3",
                        "reference_block=2", "pair_batch=3", "internal_batch=24"])]
    main(args)
    with np.load(output / "chunks/chunk_000000.npz") as z:
        chunk = dict(z)
    assert chunk["actual"].shape == (3, 8, 2048) and chunk["hypothetical"].shape == (3, 8, 4, 2048)
    projected = np.take_along_axis(chunk["hypothetical"], chunk["sequence"][:, None, None, :], axis=2)[:, :, 0]
    assert np.allclose(projected, chunk["actual"], atol=1e-7)
    assert np.allclose(chunk["actual_reference_halves"].mean(1), chunk["actual"], atol=1e-6)
    assert np.allclose(chunk["actual"].sum(2), chunk["delta"].mean(1) + chunk["target_difference"].mean(1), atol=1e-5)
    assert chunk["reference_hashes"].shape == (3, 4)
    offsets, lengths = chunk["native_offset"], chunk["native_length"]
    assert np.all(offsets >= 0) and np.all(offsets + lengths <= 2048)
    # An interrupted chunk resumes from its saved references and gives the same maps.
    (output / "chunks/chunk_000000.npz").unlink()
    from enhancer_pleiotropy_model import attribution
    original = attribution.integrate
    calls = []
    def interrupt_after_first_block(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise TimeoutError
        return original(*a, **k)
    attribution.integrate = interrupt_after_first_block
    try:
        with pytest.raises(TimeoutError):
            main(args)
    finally:
        attribution.integrate = original
    assert (output / "chunks/chunk_000000.state.npz").is_file()
    main(args)
    with np.load(output / "chunks/chunk_000000.npz") as z:
        assert np.allclose(z["actual"], chunk["actual"], atol=1e-6)


@pytest.fixture(scope="module")
def tracks(workspace):
    import yaml
    from enhancer_pleiotropy_model.config import load_config
    from enhancer_pleiotropy_model.data.prepare import prepare
    config = load_config(workspace / "data.yaml")
    config["tracks"] = str(workspace / "tracks")
    prepare(config, only="tracks")
    return workspace / "tracks"


def test_shifted_windows_match_the_bigwigs(workspace, tracks):
    """Shifted sequence and targets equal the reference and bigWig bin means at the shifted position."""
    import pyBigWig
    from enhancer_pleiotropy_model.constants import H3K27AC_OUTPUT_POOL_SIZE
    from enhancer_pleiotropy_model.data.profiles import binned_means, bigwig_path
    from enhancer_pleiotropy_model.data.regression import (ProfileDataset, ShiftedProfileDataset, load_profiles,
                                                           pool_adjacent, read_windows)
    from enhancer_pleiotropy_model.data.tracks import Tracks
    from enhancer_pleiotropy_model.data.windows import split_regions
    from enhancer_pleiotropy_model.io import read_fasta, read_json
    data = workspace / "data/regression"
    windows = read_windows(data / "windows.tsv.gz")
    counts = {s: len(v) for s, v in windows.items()}
    atac, _ = load_profiles(data / "profiles/atac", data / "windows.tsv.gz", counts)
    h3, _ = load_profiles(data / "profiles/h3k27ac", data / "windows.tsv.gz", counts)
    t = Tracks(tracks, CONTEXTS)
    intervals = split_regions({c: range(n) for c, n in t.lengths.items()},
                              read_json(data / "prepared.json")["config"]["splits"])
    pool = H3K27AC_OUTPUT_POOL_SIZE
    shifted = ShiftedProfileDataset(windows["train"], atac["train"], h3["train"], pool, tracks=t,
                                    split_intervals=intervals, max_shift=64, rc_probability=0, seed=1)
    plain = ProfileDataset(windows["train"], atac["train"], h3["train"], pool, training=True, rc_probability=0, seed=1)
    genome, _ = read_fasta(workspace / "inputs/dm6.fa")
    offsets = [shifted.shift(i) for i in range(len(shifted))]
    assert len(set(offsets)) > 20 and max(map(abs, offsets)) <= 64
    checked = 0
    for index in range(0, len(shifted), max(1, len(shifted) // 40)):
        w, s = windows["train"][index], offsets[index]
        sequence, a, h = shifted[index]
        if s == 0:
            p = plain[index]
            assert sequence == p[0] and torch_equal(a, p[1]) and torch_equal(h, p[2])
            continue
        assert sequence == genome[w.chrom][w.start + s:w.end + s]
        centre = (w.start + w.end) // 2 + s
        for assay, values, bp in (("atac", a.numpy(), 512), ("h3k27ac", h.numpy(), 1536)):
            for k, context in enumerate(CONTEXTS):
                with pyBigWig.open(str(bigwig_path(workspace / "inputs/tracks", context, assay))) as bw:
                    expected = binned_means(bw, w.chrom, np.array([centre - bp // 2]), bp, 16)[0]
                if assay == "h3k27ac":
                    expected = pool_adjacent(expected[:, None], pool)[:, 0]
                np.testing.assert_allclose(values[:, k], expected, rtol=2e-3, atol=1e-3)
        checked += 1
    assert checked >= 10


def torch_equal(a, b):
    import torch
    return torch.equal(a, b)


def test_train_regressor_with_shifts(workspace, tracks):
    main(["train-regressor", "--config", str(ROOT / "configs/regressor.yaml"), "--architecture", "cnn",
          *overrides(repository_config("regression", workspace, output=str(workspace / "runs/regressors_shift"),
                                       tracks=str(tracks))
                     + TINY_REGRESSOR + ["training.max_shift_bp=64", "training.fast_path=true"])])
    assert (workspace / "runs/regressors_shift/cnn/best_model.pt").is_file()


def test_train_classifier_v2_options(workspace):
    """Classifier fine-tuning from the v2 regressor with the strand penalty and the fast path."""
    if not (workspace / "runs/regressors_v2/cnn/best_model.pt").is_file():
        test_train_regressor_v2_options(workspace)
    main(["train-classifier", "--config", str(ROOT / "configs/classifier.yaml"), "--architecture", "cnn",
          "--init", "pretrained", "--seed", "5",
          *overrides(repository_config("classification", workspace, regressors=str(workspace / "runs/regressors_v2"),
                                       output=str(workspace / "runs/classifiers_v2"))
                     + TINY_CLASSIFIER + ["training.rc_consistency_weight=0.05", "training.fast_path=true"])])
    assert (workspace / "runs/classifiers_v2/cnn_pretrained_5/best_model.pt").is_file()


def test_predict_averages_over_shifts(workspace):
    run = workspace / "runs/classifiers_v2/cnn_pretrained_5"
    if not (run / "best_model.pt").is_file():
        test_train_classifier_v2_options(workspace)
    bed = workspace / "regions_shift.bed"
    bed.write_text("chrB\t20000\t20300\tregion_1\nchrC\t50000\t50500\tregion_2\n")
    common = [str(run / "best_model.pt"), "--bed", str(bed), "--genome", str(workspace / "inputs/dm6.fa"), "--device", "cpu"]
    main(["predict", *common, "--output", str(run / "p0.tsv")])
    main(["predict", *common, "--shifts", "0", "--output", str(run / "p_zero.tsv")])
    main(["predict", *common, "--shifts=-16,-8,0,8,16", "--output", str(run / "p_shift.tsv")])
    p0, zero, shifted = (pd.read_csv(run / f, sep="\t") for f in ("p0.tsv", "p_zero.tsv", "p_shift.tsv"))
    columns = [f"p_{c}" for c in CONTEXTS]
    np.testing.assert_allclose(zero[columns], p0[columns])
    assert (zero.shift_sd_max == 0).all() and (shifted.shift_sd_max > 0).all()
    assert not np.allclose(shifted[columns], p0[columns])


def test_v2_configs_run(workspace, tracks):
    """configs/regressor_v2.yaml trains ConditionedCNNRegressor end to end and round-trips checkpoints."""
    import importlib.util
    from enhancer_pleiotropy_model.models import load_regressor

    out = workspace / "runs_v2_configs"
    args = ["train-regressor", "--config", str(ROOT / "configs/regressor_v2.yaml"),
            *overrides(repository_config("regression", workspace, output=str(out / "regressors"), tracks=str(tracks))
                       + TINY_REGRESSOR + ["training.compile=false", "training.num_workers=0",
                                           "training.snapshot_every_epochs=1"])]
    main(args)
    checkpoint = out / "regressors/conditioned_cnn/best_model.pt"
    assert checkpoint.is_file()
    for epoch_idx in (1, 2):
        snap = checkpoint.parent / "checkpoints" / f"epoch_{epoch_idx:03d}.pt"
        assert snap.is_file()
        snap_model, _ = load_regressor(snap)
        assert snap_model.assay_interaction == "h3_to_atac"
    model, meta = load_regressor(checkpoint)
    assert meta["architecture_name"] == "conditioned_cnn"
    assert model.convolution_filters == (144, 192, 240, 288)
    assert model.assay_interaction == "h3_to_atac"
    assert len(json.loads((checkpoint.parent / "history.json").read_text())) == 2
    main(args + ["--resume"])
    assert len(json.loads((checkpoint.parent / "history.json").read_text())) == 2

    spec = importlib.util.spec_from_file_location("eval_fold_regressor", ROOT / "scripts/eval_fold_regressor.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    eval_out = out / "eval_fold.json"
    evaluator.main([
        "--checkpoint", str(checkpoint), "--data", str(workspace / "data/regression"),
        "--output", str(eval_out), "--tracks", str(tracks), "--device", "cpu",
        "--precision", "none", "--stability-windows", "4",
    ])
    eval_report = json.loads(eval_out.read_text())
    assert np.isfinite(eval_report["test_score"])
    assert set(eval_report["by_context"]["atac"]["groups"]) == {"discs", "neural", "embryo", "ovary"}
    assert set(eval_report["by_context"]["atac"]["contexts"]) == set(CONTEXTS)
    assert "rc_gap" in eval_report["stability"]

    if not (workspace / "runs/regressors/cnn/best_model.pt").is_file():
        test_train_regressor(workspace, "cnn")
    main(["train-classifier", "--config", str(ROOT / "configs/classifier_v2.yaml"), "--seed", "7",
          *overrides(repository_config("classification", workspace, regressors=str(workspace / "runs/regressors"),
                                       output=str(out / "classifiers")) + TINY_CLASSIFIER)])
    assert (out / "classifiers/cnn_pretrained_7/best_model.pt").is_file()


def test_shifted_loader_workers_match(workspace, tracks):
    import pickle
    import torch
    from enhancer_pleiotropy_model.constants import H3K27AC_OUTPUT_POOL_SIZE
    from enhancer_pleiotropy_model.data.regression import (ShiftedProfileDataset, load_profiles, make_loader,
                                                           read_windows)
    from enhancer_pleiotropy_model.data.tracks import Tracks
    from enhancer_pleiotropy_model.data.windows import split_regions
    from enhancer_pleiotropy_model.io import read_json

    data = workspace / "data/regression"
    windows = read_windows(data / "windows.tsv.gz")
    counts = {s: len(v) for s, v in windows.items()}
    atac, _ = load_profiles(data / "profiles/atac", data / "windows.tsv.gz", counts)
    h3, _ = load_profiles(data / "profiles/h3k27ac", data / "windows.tsv.gz", counts)
    t = Tracks(tracks, CONTEXTS)
    first_chrom = windows["train"][0].chrom
    _ = t.sequence(first_chrom, 0, 16)
    _ = t.binned("atac", first_chrom, 0, 32, 16)
    assert t._arrays
    assert t.__getstate__()["_arrays"] == {}
    t_reloaded = pickle.loads(pickle.dumps(t))
    assert t_reloaded._arrays == {}
    assert t_reloaded.sequence(first_chrom, 0, 16) == t.sequence(first_chrom, 0, 16)
    np.testing.assert_array_equal(t_reloaded.binned("atac", first_chrom, 0, 32, 16),
                                  t.binned("atac", first_chrom, 0, 32, 16))

    intervals = split_regions({c: range(n) for c, n in t.lengths.items()},
                              read_json(data / "prepared.json")["config"]["splits"])
    ds = ShiftedProfileDataset(windows["train"], atac["train"], h3["train"], H3K27AC_OUTPUT_POOL_SIZE,
                               tracks=t, split_intervals=intervals, max_shift=64, rc_probability=0.5, seed=9)
    ds_reloaded = ShiftedProfileDataset(windows["train"], atac["train"], h3["train"], H3K27AC_OUTPUT_POOL_SIZE,
                                        tracks=t_reloaded, split_intervals=intervals, max_shift=64,
                                        rc_probability=0.5, seed=9)
    loader0 = make_loader(ds, batch_size=8, epoch=1, seed=9, training=True, num_workers=0)
    loader0_reloaded = make_loader(ds_reloaded, batch_size=8, epoch=1, seed=9, training=True, num_workers=0)
    loader2 = make_loader(ds, batch_size=8, epoch=1, seed=9, training=True, num_workers=2)
    assert loader0.num_workers == 0
    assert loader2.num_workers == 2 and loader2.prefetch_factor == 2
    b0 = list(loader0)
    b0_r = list(loader0_reloaded)
    assert len(b0) == len(b0_r) and len(b0) > 0
    for left, right in zip(b0, b0_r, strict=True):
        for key in left:
            assert torch.equal(left[key], right[key])


def test_all_genome_mode_trains_end_to_end(workspace, tracks):
    import yaml
    from enhancer_pleiotropy_model.config import load_config
    from enhancer_pleiotropy_model.data.prepare import prepare
    from enhancer_pleiotropy_model.data.regression import read_windows
    from enhancer_pleiotropy_model.models import load_regressor

    data_cfg = yaml.safe_load((workspace / "data.yaml").read_text())
    all_dir = workspace / "data_all_genome"
    data_cfg["output"] = str(all_dir)
    data_cfg["allow_empty_eval"] = True
    data_cfg["splits"] = {
        "train": {"chromosomes": ["chrA", "chrB", "chrC"], "regions": []},
        "validation": {"chromosomes": [], "regions": []},
        "test": {"chromosomes": [], "regions": []},
    }
    cfg_path = workspace / "data_all_genome.yaml"
    cfg_path.write_text(yaml.safe_dump(data_cfg))
    prepare(load_config(cfg_path), only="regression")

    windows = read_windows(all_dir / "regression/windows.tsv.gz", allow_empty_eval=True)
    assert len(windows["train"]) > 0 and len(windows["validation"]) == 0 and len(windows["test"]) == 0

    out = workspace / "runs_all_genome"
    args = [
        "train-regressor", "--config", str(ROOT / "configs/regressor_v2.yaml"),
        *overrides([
            f"data={all_dir / 'regression'}", f"tracks={tracks}", f"output={out}", "device=cpu",
            "training.all_folds=true", "training.post_warmup_decay_epochs=1",
            "training.num_workers=0", "training.snapshot_every_epochs=1", "training.compile=false",
            *TINY_REGRESSOR,
        ]),
    ]
    main(args)
    run = out / "conditioned_cnn"
    best = run / "best_model.pt"
    assert best.is_file()
    for ep in (1, 2):
        assert (run / "checkpoints" / f"epoch_{ep:03d}.pt").is_file()
    model, meta = load_regressor(best)
    assert meta["epoch"] == 2 and model.assay_interaction == "h3_to_atac"
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["best_epoch"] == 2 and metrics["best_validation_score"] is None
    main(args + ["--resume"])
    assert len(json.loads((run / "history.json").read_text())) == 2
