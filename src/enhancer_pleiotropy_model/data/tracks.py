"""Genome-wide base-resolution sequence and signal tracks, for training with random shifts.

The prepared regression profiles are 16-bp bin means over a fixed window, so a window can
only move in whole bins. Random 1-bp shifts of input and targets need the sequence and the
signal at base resolution around every window. ``build_tracks`` writes, once for all folds:

* ``sequence/<chrom>.npy``: uint8 ASCII codes of the upper-case reference;
* ``<assay>/<chrom>.npy``: float16 ``[length, contexts]`` normalized signal (bigWig values);
* ``tracks.json``: chromosome lengths, contexts and input checksums.

About 4.5 GB for dm6 (two assays x eight contexts). Arrays are memory-mapped when read.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from ..constants import ASSAYS
from ..io import read_fasta, read_json, sha256_file, write_json
from .profiles import bigwig_path

FLOAT16_MAX = float(np.finfo(np.float16).max)
CHUNK_BP = 4_000_000


def _save_atomic(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".npy", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.save(temporary, array)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def build_tracks(*, reference_fasta: Path, bigwig_dir: Path, output_dir: Path, contexts: tuple[str, ...]) -> dict:
    import pyBigWig

    output_dir = Path(output_dir)
    genome, order = read_fasta(reference_fasta)
    paths = {assay: {c: bigwig_path(bigwig_dir, c, assay) for c in contexts} for assay in ASSAYS}
    missing = [str(p) for by_context in paths.values() for p in by_context.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing bigWigs: " + ", ".join(missing))
    for chrom in order:
        codes = np.frombuffer(genome[chrom].encode("ascii"), dtype=np.uint8)
        _save_atomic(output_dir / "sequence" / f"{chrom}.npy", codes)
    for assay in ASSAYS:
        handles = {c: pyBigWig.open(str(p)) for c, p in paths[assay].items()}
        try:
            for chrom in order:
                length = len(genome[chrom])
                track = np.zeros((length, len(contexts)), dtype=np.float16)
                for index, context in enumerate(contexts):
                    size = handles[context].chroms(chrom)
                    if size is None:
                        continue  # contig without signal: zeros
                    if size != length:
                        raise ValueError(f"{chrom}: bigWig length {size} differs from the reference ({length})")
                    for lo in range(0, length, CHUNK_BP):
                        hi = min(length, lo + CHUNK_BP)
                        values = np.nan_to_num(np.asarray(handles[context].values(chrom, lo, hi, numpy=True),
                                                          dtype=np.float64), nan=0.0, posinf=np.inf, neginf=-np.inf)
                        if not np.all(np.isfinite(values)) or values.min() < 0 or values.max() > FLOAT16_MAX:
                            raise ValueError(f"{chrom}:{lo}-{hi}: {assay} {context} signal not storable as float16")
                        track[lo:hi, index] = values
                _save_atomic(output_dir / assay / f"{chrom}.npy", track)
        finally:
            for handle in handles.values():
                handle.close()
    metadata = {
        "definition": "base-resolution reference codes (uint8) and normalized signal (float16, [length, contexts])",
        "contexts": list(contexts), "assays": list(ASSAYS),
        "chromosomes": {chrom: len(genome[chrom]) for chrom in order},
        "reference": {"path": str(reference_fasta), "sha256": sha256_file(reference_fasta)},
        "bigwigs": {assay: {c: {"path": str(p), "sha256": sha256_file(p)} for c, p in by_context.items()}
                    for assay, by_context in paths.items()},
    }
    write_json(output_dir / "tracks.json", metadata)
    return metadata


class Tracks:
    """Memory-mapped base-resolution tracks written by :func:`build_tracks`."""

    def __init__(self, directory: Path, contexts: tuple[str, ...]) -> None:
        self.directory = Path(directory)
        self.metadata = read_json(self.directory / "tracks.json")
        if tuple(self.metadata["contexts"]) != tuple(contexts):
            raise ValueError(f"{directory}: tracks have contexts {self.metadata['contexts']}, expected {contexts}")
        self.lengths = {c: int(n) for c, n in self.metadata["chromosomes"].items()}
        self._arrays: dict[tuple[str, str], np.ndarray] = {}

    def __getstate__(self) -> dict:
        return {"directory": self.directory, "metadata": self.metadata, "lengths": self.lengths, "_arrays": {}}

    def array(self, kind: str, chrom: str) -> np.ndarray:
        key = (kind, chrom)
        if key not in self._arrays:
            self._arrays[key] = np.load(self.directory / kind / f"{chrom}.npy", mmap_mode="r")
        return self._arrays[key]

    def sequence(self, chrom: str, start: int, end: int) -> str:
        return self.array("sequence", chrom)[start:end].tobytes().decode("ascii")

    def binned(self, assay: str, chrom: str, start: int, length: int, bin_bp: int) -> np.ndarray:
        values = np.asarray(self.array(assay, chrom)[start:start + length], dtype=np.float32)
        if len(values) != length:
            raise ValueError(f"{chrom}:{start}-{start + length} runs past the chromosome end")
        return values.reshape(length // bin_bp, bin_bp, values.shape[1]).mean(axis=1, dtype=np.float32)
