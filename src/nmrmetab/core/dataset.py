"""A collection of processed 1D spectra on a common ppm axis + sample metadata."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .spectrum import Spectrum1D


DEFAULT_EXCLUSIONS = {
    "DSS/TSP": (-0.5, 0.5),
    "water": (4.65, 4.95),
    "urea": (5.5, 6.0),
    "high-field edge": (-5.0, -0.5),
    "low-field edge": (10.0, 20.0),
}


@dataclass
class Dataset:
    """Spectra matrix ``X`` (samples x points), ``ppm`` axis and ``meta`` table.

    ``meta`` is indexed by sample_id and may hold any columns (``group``,
    ``time``, ``dose``, ``batch`` ...).
    """

    X: np.ndarray
    ppm: np.ndarray
    meta: pd.DataFrame
    spectra: list[Spectrum1D] = field(default_factory=list, repr=False)
    history: list[tuple[str, dict]] = field(default_factory=list)

    # ---------------------------------------------------------------- builders
    @classmethod
    def from_spectra(cls, spectra: list[Spectrum1D], ppm: np.ndarray | None = None,
                     ppm_range: tuple[float, float] | None = None, npoints: int | None = None,
                     meta: pd.DataFrame | None = None) -> "Dataset":
        """Interpolate all spectra onto one common descending ppm axis."""
        if not spectra:
            raise ValueError("no spectra")
        for s in spectra:
            if s.domain != "freq" or s.ppm is None:
                raise ValueError(f"{s.sample_id}: process to the frequency domain first")
        if ppm is None:
            lo = max(float(s.ppm.min()) for s in spectra)
            hi = min(float(s.ppm.max()) for s in spectra)
            if ppm_range:
                lo, hi = max(lo, min(ppm_range)), min(hi, max(ppm_range))
            if npoints is None:
                dens = max(s.size / (s.ppm.max() - s.ppm.min()) for s in spectra)
                npoints = int((hi - lo) * dens)
            ppm = np.linspace(hi, lo, npoints)
        X = np.vstack([np.interp(ppm[::-1], s.ppm[::-1], np.real(s.data)[::-1])[::-1]
                       for s in spectra])
        ids = [s.sample_id for s in spectra]
        if meta is None:
            meta = pd.DataFrame(index=pd.Index(ids, name="sample_id"))
        else:
            meta = meta.reindex(ids)
        meta.index.name = "sample_id"
        return cls(X, ppm, meta, list(spectra))

    # --------------------------------------------------------------- accessors
    @property
    def sample_ids(self) -> list[str]:
        return list(self.meta.index)

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    def groups(self, col: str = "group") -> pd.Series:
        if col not in self.meta:
            return pd.Series(["all"] * self.n_samples, index=self.meta.index, name=col)
        return self.meta[col].astype(str)

    def copy(self) -> "Dataset":
        return Dataset(self.X.copy(), self.ppm.copy(), self.meta.copy(), list(self.spectra),
                       list(self.history))

    def log(self, step: str, **kw):
        self.history.append((step, kw))

    def subset(self, samples: list[str] | np.ndarray) -> "Dataset":
        idx = [self.sample_ids.index(s) for s in samples] if len(samples) and isinstance(
            samples[0], str) else list(samples)
        sp = [self.spectra[i] for i in idx] if self.spectra else []
        return Dataset(self.X[idx], self.ppm.copy(), self.meta.iloc[idx].copy(), sp,
                       list(self.history))

    def region_mask(self, lo: float, hi: float) -> np.ndarray:
        return (self.ppm >= min(lo, hi)) & (self.ppm <= max(lo, hi))

    def exclude(self, regions: dict | list | None = None, mode: str = "zero") -> "Dataset":
        """Remove (``mode='drop'``) or zero (``'zero'``) excluded ppm regions."""
        if regions is None:
            regions = DEFAULT_EXCLUSIONS
        items = regions.values() if isinstance(regions, dict) else regions
        mask = np.zeros(self.ppm.size, bool)
        for lo, hi in items:
            mask |= self.region_mask(lo, hi)
        out = self.copy()
        if mode == "drop":
            out.X, out.ppm = out.X[:, ~mask], out.ppm[~mask]
        else:
            out.X[:, mask] = 0.0
        out.log("exclude", regions=[tuple(r) for r in items], mode=mode)
        return out

    def set_meta_from_table(self, table: pd.DataFrame, id_col: str = "sample_id"):
        t = table.set_index(id_col) if id_col in table.columns else table
        for c in t.columns:
            self.meta[c] = t[c].reindex(self.meta.index)

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.X, index=self.meta.index,
                          columns=[f"{p:.5f}" for p in self.ppm])
        return df
