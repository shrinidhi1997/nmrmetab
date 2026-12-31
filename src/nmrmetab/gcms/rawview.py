"""Fast, unsmoothed raw-data access for the spectrum viewer (no GUI code).

``RunArrays`` keeps one run as flat float32 buffers and gives vectorised
TIC / BPC / XIC traces and single-scan or averaged spectra, so a 20,000-scan
run can be browsed interactively. ``chromatogram_labels`` picks the peak tops
Xcalibur-style (largest local maxima in the visible window)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import Chromatogram


@dataclass
class RunArrays:
    sample_id: str
    path: str
    rt: np.ndarray            # seconds
    mz: np.ndarray            # float32, all scans concatenated
    inten: np.ndarray         # float32
    starts: np.ndarray        # first index of every scan
    counts: np.ndarray        # points per scan
    profile: bool = False     # profile (continuum) data -> drawn as a line

    @classmethod
    def from_chromatogram(cls, c: Chromatogram, path: str = "") -> "RunArrays":
        counts = np.array([len(m) for m in c.mz], np.int64)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64) if counts.size else counts
        if counts.sum():
            mz = np.concatenate([np.asarray(m, np.float32) for m in c.mz])
            it = np.concatenate([np.asarray(y, np.float32) for y in c.intensity])
        else:
            mz = it = np.zeros(0, np.float32)
        prof = False
        busy = np.argsort(counts)[-5:] if counts.size else []
        diffs = [np.median(np.diff(np.asarray(c.mz[i], float))) for i in busy if counts[i] > 10]
        if diffs and float(np.median(diffs)) < 0.25:
            prof = True
        return cls(c.sample_id, path or str(c.params.get("path", "")), np.asarray(c.rt, float), mz, it,
                   starts, counts, prof)

    # ---------------------------------------------------------------- basics
    @property
    def n_scans(self) -> int:
        return int(self.rt.size)

    @property
    def rt_min(self) -> np.ndarray:
        return self.rt / 60.0

    def scan_at(self, rt_min: float) -> int:
        return int(np.clip(np.searchsorted(self.rt_min, rt_min), 0, max(self.n_scans - 1, 0)))

    def _sum(self, w) -> np.ndarray:
        """Per-scan sum of point weights ``w`` (float64 accumulation)."""
        out = np.zeros(self.n_scans)
        ne = self.counts > 0
        if ne.any():
            out[ne] = np.add.reduceat(np.asarray(w, np.float64), self.starts[ne])
        return out

    # ---------------------------------------------------------------- traces
    def tic(self, lo: float | None = None, hi: float | None = None) -> np.ndarray:
        if lo is None and hi is None:
            return self._sum(self.inten)
        k = np.ones(self.mz.size, bool)
        if lo is not None:
            k &= self.mz >= lo
        if hi is not None:
            k &= self.mz <= hi
        return self._sum(np.where(k, self.inten, 0))

    def bpc(self) -> np.ndarray:
        out = np.zeros(self.n_scans)
        ne = self.counts > 0
        if ne.any():
            out[ne] = np.maximum.reduceat(self.inten, self.starts[ne])
        return out

    def xic(self, mzs, tol: float = 0.5) -> np.ndarray:
        k = np.zeros(self.mz.size, bool)
        for m in np.atleast_1d(np.asarray(mzs, float)):
            k |= np.abs(self.mz - m) <= tol
        return self._sum(np.where(k, self.inten, 0))

    # ---------------------------------------------------------------- spectra
    def spectrum(self, scan: int):
        scan = int(np.clip(scan, 0, self.n_scans - 1))
        a, n = int(self.starts[scan]), int(self.counts[scan])
        return self.mz[a:a + n].astype(float), self.inten[a:a + n].astype(float)

    def average(self, i0: int, i1: int, background: tuple | None = None, decimals: int | None = None):
        """Average spectrum of scans i0..i1; optional background range (j0, j1) subtracted
        (Xcalibur 'average' and 'subtract'). m/z merged at ``decimals`` (default 1 for
        centroid unit-resolution data, 3 for profile data)."""
        decimals = (3 if self.profile else 1) if decimals is None else decimals

        def avg(a, b):
            a, b = sorted((int(np.clip(a, 0, self.n_scans - 1)), int(np.clip(b, 0, self.n_scans - 1))))
            s0 = int(self.starts[a]); s1 = int(self.starts[b] + self.counts[b])
            if s1 <= s0:
                return np.zeros(0), np.zeros(0)
            m = np.round(self.mz[s0:s1].astype(float), decimals)
            u, inv = np.unique(m, return_inverse=True)
            y = np.bincount(inv, weights=self.inten[s0:s1], minlength=u.size) / (b - a + 1)
            return u, y
        m, y = avg(i0, i1)
        if background is not None and m.size:
            bm, by = avg(*background)
            if bm.size:
                idx = np.searchsorted(bm, m)
                idx = np.clip(idx, 0, bm.size - 1)
                hit = np.isclose(bm[idx], m)
                y = y - np.where(hit, by[idx], 0.0)
        keep = y > 0
        return m[keep], y[keep]


def chromatogram_labels(x: np.ndarray, y: np.ndarray, x0: float, x1: float, n: int = 12,
                        min_rel: float = 0.02):
    """Indices of the largest local maxima with x0 <= x <= x1 (peak-top labels).
    Peaks below ``min_rel`` x the visible maximum and peaks within 1 % of the
    window width of a larger one are dropped."""
    from scipy.signal import find_peaks
    k = np.where((x >= x0) & (x <= x1))[0]
    if k.size < 3:
        return np.zeros(0, int)
    yy = y[k]
    top = float(yy.max())
    if top <= 0:
        return np.zeros(0, int)
    span = top - float(yy.min())
    if span <= 0:
        return np.zeros(0, int)
    # prominence relative to the visible span: baseline noise is not labelled
    pk, prop = find_peaks(yy, height=top * min_rel, prominence=max(span * 0.04, top * min_rel / 2))
    if pk.size == 0:
        return np.zeros(0, int)
    order = pk[np.argsort(prop["peak_heights"])[::-1]]
    width = max((x1 - x0) * 0.025, 1e-9)
    chosen = []
    for i in order:
        if all(abs(x[k[i]] - x[k[j]]) > width for j in chosen):
            chosen.append(i)
        if len(chosen) >= n:
            break
    return k[np.array(chosen, int)]


def spectrum_labels(mz: np.ndarray, y: np.ndarray, x0: float, x1: float, n: int = 10, min_rel: float = 0.03):
    """Indices of the most intense m/z values in the visible window, at least
    0.7 % of the window apart (so labels do not collide)."""
    k = np.where((mz >= x0) & (mz <= x1))[0]
    if k.size == 0:
        return np.zeros(0, int)
    top = float(y[k].max())
    order = k[np.argsort(y[k])[::-1]]
    width = max((x1 - x0) * 0.007, 0.3)
    chosen = []
    for i in order:
        if y[i] < top * min_rel:
            break
        if all(abs(mz[i] - mz[j]) > width for j in chosen):
            chosen.append(i)
        if len(chosen) >= n:
            break
    return np.array(chosen, int)
