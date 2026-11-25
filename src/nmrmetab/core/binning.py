"""Spectral binning (bucketing).

* ``uniform``      fixed-width buckets (e.g. 0.01 / 0.04 ppm)
* ``intelligent``  adaptive intelligent binning (De Meyer et al. 2008):
  recursively split buckets at the lowest point of the max spectrum while
  the resulting buckets still contain a peak
* ``optimized``    optimized bucketing (Sousa et al. 2013): uniform starting
  grid whose boundaries slide to the nearest local minimum of the mean
  spectrum within a slack window
* ``peaks``        one bucket per detected peak of the mean spectrum
* ``custom``       user-supplied (lo, hi, label) ppm regions

Buckets integrate the spectrum (sum x ppm step), so bucket values scale with
signal area, not height.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import Dataset

BIN_METHODS = ("uniform", "intelligent", "optimized", "peaks", "custom")


def _edges_uniform(ppm: np.ndarray, width: float) -> np.ndarray:
    hi, lo = ppm.max(), ppm.min()
    return np.arange(hi, lo - width, -width)


def _idx_edges_from_ppm(ppm: np.ndarray, edges_ppm) -> list[tuple[int, int]]:
    out = []
    for a, b in zip(edges_ppm[:-1], edges_ppm[1:]):
        m = np.where((ppm <= max(a, b)) & (ppm > min(a, b)))[0]
        if m.size:
            out.append((int(m[0]), int(m[-1]) + 1))
    return out


def _intelligent(ref: np.ndarray, resolution: int, slack: float) -> list[tuple[int, int]]:
    """De Meyer 2008 adaptive binning on index space."""
    bins = [(0, ref.size)]
    final = []
    while bins:
        a, b = bins.pop()
        seg = ref[a:b]
        if b - a <= 2 * resolution:
            final.append((a, b))
            continue
        inner = seg[resolution:-resolution]
        if inner.size == 0:
            final.append((a, b))
            continue
        k = a + resolution + int(np.argmin(inner))
        left, right = ref[a:k], ref[k:b]
        # split is worthwhile only if both sides contain a feature above the split point
        thr = ref[k] + slack * (seg.max() - ref[k])
        if left.size and right.size and left.max() > thr and right.max() > thr:
            bins.extend([(a, k), (k, b)])
        else:
            final.append((a, b))
    return sorted(final)


def _optimized(ref: np.ndarray, start: list[tuple[int, int]], slack_pts: int) -> list[tuple[int, int]]:
    edges = [start[0][0]] + [b for _, b in start]
    new = [edges[0]]
    for e in edges[1:-1]:
        lo, hi = max(e - slack_pts, new[-1] + 1), min(e + slack_pts, ref.size - 1)
        if hi <= lo:
            continue
        new.append(lo + int(np.argmin(ref[lo:hi + 1])))
    new.append(edges[-1])
    new = sorted(set(new))
    return list(zip(new[:-1], new[1:]))


def bin_spectra(ds: Dataset, method: str = "uniform", width: float = 0.01,
                regions: list | None = None, resolution_ppm: float = 0.005,
                slack: float = 0.5, min_width_ppm: float = 0.0,
                peak_kw: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(table, bins)``.

    ``table`` is samples x buckets (column names = bucket centre ppm, or the
    custom label). ``bins`` lists each bucket's lo/hi/centre ppm.
    """
    ppm = ds.ppm
    step = abs(ppm[1] - ppm[0])
    method = method.lower()
    ref_max = ds.X.max(axis=0)
    ref_mean = ds.X.mean(axis=0)
    labels = None
    if method == "uniform":
        idx = _idx_edges_from_ppm(ppm, _edges_uniform(ppm, width))
    elif method == "intelligent":
        idx = _intelligent(ref_max, max(int(resolution_ppm / step), 2), slack)
    elif method == "optimized":
        start = _idx_edges_from_ppm(ppm, _edges_uniform(ppm, width))
        idx = _optimized(ref_mean, start, max(int(slack * width / step), 1))
    elif method == "peaks":
        from scipy.signal import find_peaks
        kw = {"prominence": np.max(ref_mean) * 0.002}
        kw.update(peak_kw or {})
        pk, props = find_peaks(ref_mean, **kw)
        lb, rb = props.get("left_bases"), props.get("right_bases")
        if lb is None:
            from scipy.signal import peak_prominences
            _, lb, rb = peak_prominences(ref_mean, pk)
        mids = [0] + [int((a + b) // 2) for a, b in zip(pk[:-1], pk[1:])] + [ppm.size]
        idx = list(zip(mids[:-1], mids[1:]))
    elif method == "custom":
        if not regions:
            raise ValueError("custom binning needs regions=[(lo, hi[, label]), ...]")
        idx, labels = [], []
        for r in regions:
            lo, hi = r[0], r[1]
            m = np.where(ds.region_mask(lo, hi))[0]
            if m.size:
                idx.append((int(m[0]), int(m[-1]) + 1))
                labels.append(r[2] if len(r) > 2 else f"{(lo + hi) / 2:.4f}")
    else:
        raise ValueError(f"unknown binning method {method!r}")
    if min_width_ppm > 0:
        idx = [(a, b) for a, b in idx if (b - a) * step >= min_width_ppm]
    vals = np.column_stack([ds.X[:, a:b].sum(axis=1) * step for a, b in idx]) if idx else \
        np.zeros((ds.n_samples, 0))
    lo = [float(min(ppm[a], ppm[b - 1])) for a, b in idx]
    hi = [float(max(ppm[a], ppm[b - 1])) for a, b in idx]
    centre = [(x + y) / 2 for x, y in zip(lo, hi)]
    if labels is None:
        labels = [f"{c:.4f}" for c in centre]
    # guarantee unique labels
    seen: dict[str, int] = {}
    uniq = []
    for lab in labels:
        if lab in seen:
            seen[lab] += 1
            uniq.append(f"{lab}_{seen[lab]}")
        else:
            seen[lab] = 0
            uniq.append(lab)
    bins = pd.DataFrame({"label": uniq, "lo_ppm": lo, "hi_ppm": hi, "centre_ppm": centre,
                         "width_ppm": np.array(hi) - np.array(lo)})
    table = pd.DataFrame(vals, index=ds.meta.index, columns=uniq)
    # drop all-zero buckets (excluded regions)
    keep = (table.abs().sum(axis=0) > 0).values
    return table.loc[:, keep], bins[keep].reset_index(drop=True)
