"""Declarative processing pipeline with JSON-serialisable settings.

A :class:`PipelineConfig` captures every tunable parameter, so the same
settings drive the CLI, the GUI and scripts, and are saved alongside results
for reproducibility.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import io as nio
from .alignment import align
from .baseline import correct_baseline
from .binning import bin_spectra
from .dataset import DEFAULT_EXCLUSIONS, Dataset
from .normalization import normalize
from .processing import (apodize, autophase, fourier_transform, phase, reference,
                         reference_topspin, suppress_solvent, to_real, zero_fill)
from .spectrum import Spectrum1D

log = logging.getLogger("nmrmetab")


@dataclass
class ProcessingConfig:
    use_processed: bool = False          # read TopSpin pdata instead of FID
    solvent_filter: bool = False         # time-domain water suppression (non-WS spectra)
    solvent_ppm: float = 4.7
    solvent_width_hz: float = 40.0
    apodization: str = "exponential"
    lb_hz: float = 0.3
    gb: float = 0.1
    zero_fill_factor: int = 2
    phase_mode: str = "topspin"          # topspin (PHC0/PHC1 from pdata, else auto) | auto | manual | none | magnitude
    autophase_method: str = "peaks"
    p0: float = 0.0
    p1: float = 0.0
    phase_exclude: list = field(default_factory=lambda: [[4.4, 5.2]])
    p1_max: float = 90.0
    baseline_method: str = "arpls"
    baseline_lam: float = 1e6
    baseline_order: int = 5
    reference_compound: str | None = "DSS"
    reference_target_ppm: float | None = None
    reference_window: float | None = None


@dataclass
class DatasetConfig:
    ppm_min: float = -0.5
    ppm_max: float = 10.0
    npoints: int | None = None
    exclusions: dict = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_EXCLUSIONS.items()})
    align_method: str = "icoshift"
    align_target: str = "median"
    align_max_shift_ppm: float = 0.02
    align_segment_width_ppm: float = 0.08
    normalization: str = "pqn"
    norm_reference_region: list | None = None
    binning: str = "uniform"
    bin_width: float = 0.01
    bin_slack: float = 0.5


@dataclass
class PipelineConfig:
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)

    def to_json(self, path=None) -> str:
        txt = json.dumps(asdict(self), indent=2)
        if path:
            Path(path).write_text(txt)
        return txt

    @classmethod
    def from_json(cls, src) -> "PipelineConfig":
        p = Path(str(src))
        d = json.loads(p.read_text()) if p.suffix == ".json" and p.exists() else json.loads(src)
        return cls(ProcessingConfig(**d.get("processing", {})), DatasetConfig(**d.get("dataset", {})))


def topspin_phases(path, procno: int = 1):
    """(PHC0, PHC1) stored by TopSpin in pdata/<procno>/procs, or None."""
    if not path:
        return None
    f = Path(path) / "pdata" / str(procno) / "procs"
    if not f.exists():
        return None
    try:
        import nmrglue as ng
        d = ng.bruker.read_jcamp(str(f))
        return float(d["PHC0"]), float(d["PHC1"])
    except Exception:
        return None


def process_spectrum(s: Spectrum1D, cfg: ProcessingConfig) -> Spectrum1D:
    x = s
    if x.domain == "time":
        if cfg.solvent_filter:
            x = suppress_solvent(x, cfg.solvent_ppm, cfg.solvent_width_hz)
        if cfg.apodization != "none":
            x = apodize(x, cfg.apodization, lb=cfg.lb_hz, **({"gb": cfg.gb} if cfg.apodization == "gaussian" else {}))
        x = zero_fill(x, factor=cfg.zero_fill_factor)
        x = fourier_transform(x)
        mode = cfg.phase_mode
        if mode == "topspin":
            ph = topspin_phases(s.params.get("path"))
            if ph is not None:
                x = phase(x, *ph)
                x.history[-1] = ("phase", {"source": "topspin procs", "p0": ph[0], "p1": ph[1]})
            else:
                mode = "auto"
        if mode == "auto":
            x = autophase(x, cfg.autophase_method, exclude=[tuple(r) for r in cfg.phase_exclude],
                          p1_max=cfg.p1_max)
        elif mode == "manual":
            x = phase(x, cfg.p0, cfg.p1)
        elif mode == "magnitude":
            from .processing import magnitude
            x = magnitude(x)
    elif cfg.phase_mode == "manual" and np.iscomplexobj(x.data) and (cfg.p0 or cfg.p1):
        x = phase(x, cfg.p0, cfg.p1)
    x = to_real(x)
    if cfg.baseline_method and cfg.baseline_method != "none":
        kw = {}
        if cfg.baseline_method in ("als", "arpls", "airpls", "whittaker"):
            kw["lam"] = cfg.baseline_lam
        elif cfg.baseline_method == "polynomial":
            kw["order"] = cfg.baseline_order
        x = correct_baseline(x, cfg.baseline_method, **kw)
    if cfg.reference_compound == "topspin":
        try:
            x = reference_topspin(x)
        except Exception as exc:
            x.log("reference_failed", error=str(exc))
    elif cfg.reference_compound or cfg.reference_target_ppm is not None:
        try:
            x = reference(x, cfg.reference_compound if cfg.reference_target_ppm is None else None,
                          target_ppm=cfg.reference_target_ppm, window=cfg.reference_window)
        except Exception as exc:  # fall back to TopSpin's own referencing if available
            x.log("reference_failed", error=str(exc))
            if x.params.get("format") == "bruker-fid":
                try:
                    x = reference_topspin(x)
                except Exception:
                    pass
    return x


def load_and_process(paths: list[str], cfg: ProcessingConfig,
                     progress: Callable[[int, int, str], None] | None = None,
                     sample_ids: list[str] | None = None) -> list[Spectrum1D]:
    out = []
    for i, p in enumerate(paths):
        sid = sample_ids[i] if sample_ids else None
        if progress:
            progress(i, len(paths), str(p))
        s = nio.read(p, processed=cfg.use_processed, sample_id=sid)
        out.append(process_spectrum(s, cfg))
    if progress:
        progress(len(paths), len(paths), "done")
    return out


def build_dataset(spectra: list[Spectrum1D], cfg: DatasetConfig,
                  meta: pd.DataFrame | None = None) -> Dataset:
    ds = Dataset.from_spectra(spectra, ppm_range=(cfg.ppm_min, cfg.ppm_max),
                              npoints=cfg.npoints, meta=meta)
    if cfg.align_method and cfg.align_method != "none" and ds.n_samples > 1:
        ds = align(ds, cfg.align_method, cfg.align_target, cfg.align_max_shift_ppm,
                   segment_width_ppm=cfg.align_segment_width_ppm)
    if cfg.exclusions:
        ds = ds.exclude(cfg.exclusions)
    if cfg.normalization and cfg.normalization != "none":
        Xn, f = normalize(ds.X, cfg.normalization, ppm=ds.ppm,
                          reference_region=tuple(cfg.norm_reference_region) if cfg.norm_reference_region else None,
                          return_factors=True)
        ds.X = Xn
        ds.meta["norm_factor"] = f
        ds.log("normalize", method=cfg.normalization)
    return ds


def run(paths: list[str], cfg: PipelineConfig, meta: pd.DataFrame | None = None,
        progress=None) -> tuple[Dataset, pd.DataFrame, pd.DataFrame]:
    spectra = load_and_process(paths, cfg.processing, progress)
    ds = build_dataset(spectra, cfg.dataset, meta)
    table, bins = bin_spectra(ds, cfg.dataset.binning, width=cfg.dataset.bin_width,
                              slack=cfg.dataset.bin_slack)
    return ds, table, bins
