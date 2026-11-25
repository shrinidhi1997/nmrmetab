"""Spectral alignment across samples.

* ``global``    whole-spectrum shift maximising cross-correlation
* ``icoshift``  interval correlation shifting (Savorani et al. 2010): segment
  boundaries either equal-width, user-supplied, or placed automatically at
  minima of the mean spectrum; each segment shifted rigidly
* ``peak``      shift so one reference signal (e.g. DSS/alanine) coincides
"""
from __future__ import annotations

import numpy as np

from .dataset import Dataset

ALIGN_METHODS = ("icoshift", "global", "peak", "none")


def _xcorr_shift(seg: np.ndarray, ref: np.ndarray, max_shift: int) -> int:
    n = seg.size
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    a = np.fft.rfft(ref - ref.mean(), nfft)
    b = np.fft.rfft(seg - seg.mean(), nfft)
    cc = np.fft.irfft(a * np.conj(b), nfft)
    cc = np.concatenate([cc[-max_shift:], cc[:max_shift + 1]]) if max_shift > 0 else cc[:1]
    lags = np.arange(-max_shift, max_shift + 1) if max_shift > 0 else np.array([0])
    return int(lags[int(np.argmax(cc))])


def _shift(seg: np.ndarray, k: int) -> np.ndarray:
    if k == 0:
        return seg.copy()
    out = np.empty_like(seg)
    if k > 0:
        out[k:] = seg[:-k]
        out[:k] = seg[0]
    else:
        out[:k] = seg[-k:]
        out[k:] = seg[-1]
    return out


def make_target(X: np.ndarray, target: str | int = "median") -> np.ndarray:
    if isinstance(target, (int, np.integer)):
        return X[int(target)]
    if target == "mean":
        return X.mean(axis=0)
    if target == "median":
        return np.median(X, axis=0)
    if target == "max_corr":
        c = np.corrcoef(X)
        return X[int(np.argmax(c.mean(axis=1)))]
    raise ValueError(f"unknown target {target!r}")


def auto_segments(ref: np.ndarray, ppm: np.ndarray, approx_width_ppm: float = 0.08) -> list[tuple[int, int]]:
    """Segment boundaries at local minima of the reference near a nominal width."""
    from scipy.signal import argrelmin
    from scipy.ndimage import uniform_filter1d

    step = abs(ppm[1] - ppm[0])
    w = max(int(approx_width_ppm / step), 8)
    sm = uniform_filter1d(ref, 5)
    mins = argrelmin(sm, order=max(w // 4, 2))[0]
    bounds = [0]
    for m in mins:
        if m - bounds[-1] >= w // 2:
            bounds.append(int(m))
    if ref.size - bounds[-1] < w // 2 and len(bounds) > 1:
        bounds[-1] = ref.size
    else:
        bounds.append(ref.size)
    return list(zip(bounds[:-1], bounds[1:]))


def align(ds: Dataset, method: str = "icoshift", target: str | int = "median",
          max_shift_ppm: float = 0.02, segments: int | list | str = "auto",
          segment_width_ppm: float = 0.08, reference_region: tuple[float, float] | None = None
          ) -> Dataset:
    out = ds.copy()
    X = out.X
    step = abs(ds.ppm[1] - ds.ppm[0])
    max_shift = max(int(round(max_shift_ppm / step)), 1)
    method = method.lower()
    shifts_report = []
    if method == "none":
        return out
    ref = make_target(X, target)
    if method == "global":
        for i in range(X.shape[0]):
            k = _xcorr_shift(X[i], ref, max_shift)
            X[i] = _shift(X[i], k)
            shifts_report.append(k)
    elif method == "peak":
        if reference_region is None:
            raise ValueError("peak alignment needs reference_region=(lo, hi)")
        m = np.where(ds.region_mask(*reference_region))[0]
        tgt = m[np.argmax(ref[m])]
        for i in range(X.shape[0]):
            k = int(tgt - m[np.argmax(X[i, m])])
            X[i] = _shift(X[i], k)
            shifts_report.append(k)
    elif method == "icoshift":
        if segments == "auto":
            segs = auto_segments(ref, ds.ppm, segment_width_ppm)
        elif isinstance(segments, int):
            b = np.linspace(0, X.shape[1], segments + 1).astype(int)
            segs = list(zip(b[:-1], b[1:]))
        else:  # list of ppm (lo, hi) tuples
            segs = []
            for lo, hi in segments:
                idx = np.where(ds.region_mask(lo, hi))[0]
                if idx.size:
                    segs.append((int(idx[0]), int(idx[-1]) + 1))
        for i in range(X.shape[0]):
            row = []
            for a, b in segs:
                if b - a < 4:
                    continue
                ms = min(max_shift, (b - a) // 2)
                k = _xcorr_shift(X[i, a:b], ref[a:b], ms)
                X[i, a:b] = _shift(X[i, a:b], k)
                row.append(k)
            shifts_report.append(row)
    else:
        raise ValueError(f"unknown alignment {method!r}")
    out.X = X
    out.log("align", method=method, target=str(target), max_shift_ppm=max_shift_ppm)
    out.meta = out.meta.copy()
    if method in ("global", "peak"):
        out.meta["align_shift_ppm"] = np.array(shifts_report) * step
    return out
