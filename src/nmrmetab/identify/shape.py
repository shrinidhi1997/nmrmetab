"""Spectral-shape correlation identification (peak-picking independent).

For every candidate compound and each of its multiplets, the simulated
multiplet (library line pattern, measured line width) is slid across the real
spectrum within the multiplet's shift tolerance. Evidence per compound:

* ``shape``        proton-weighted mean of the best Pearson correlation between
                   simulated and observed multiplet shape (fine structure!)
* ``coverage``     fraction of protons whose multiplet correlates >= ``r_min``
* ``consistency``  agreement of the per-proton amplitudes of the multiplets
                   (all multiplets of one molecule must scale together)
* ``confidence``   (0.5 shape + 0.25 coverage + 0.25 consistency) x
                   (1 - b^information)

Because it compares whole line shapes it distinguishes compounds whose
multiplets sit at similar shifts but differ in splitting (e.g. leucine vs
isoleucine methyls), and it does not depend on peak-picking thresholds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..core.processing import estimate_noise
from ..core.spectrum import Spectrum1D
from .peak_matching import information_content


def _lor(x, c, fw):
    g = fw / 2
    return (g / np.pi) / ((x - c) ** 2 + g ** 2)


def cluster_shape_fit(ppm, y, cl, field, fw_ppm, tol, step):
    """Best (r, shift_ppm, amplitude_per_H, height) of one multiplet."""
    lines = np.array(cl.lines, float)
    pos = cl.ppm + lines[:, 0] / field
    span = 4 * fw_ppm + 0.002
    lo, hi = pos.min() - span, pos.max() + span
    S = max(int(np.ceil(tol / step)), 1)
    i0 = int(np.searchsorted(-ppm, -hi))
    i1 = int(np.searchsorted(-ppm, -lo))
    a, b = i0 - S, i1 + S
    if a < 0 or b > ppm.size or i1 - i0 < 3:
        return 0.0, 0.0, 0.0, 0.0
    x = ppm[i0:i1]
    t = np.zeros(x.size)
    for p, w in zip(pos, lines[:, 1]):
        t += w * _lor(x, p, fw_ppm)
    t *= cl.nH
    seg = y[a:b]
    W = sliding_window_view(seg, t.size)            # (2S+1, L)
    Wc = W - W.mean(axis=1, keepdims=True)
    tc = t - t.mean()
    den = np.sqrt((Wc ** 2).sum(axis=1) * (tc ** 2).sum()) + 1e-30
    r = (Wc @ tc) / den
    lags = np.arange(W.shape[0]) - S
    r = r * (1 - 0.2 * (lags / S) ** 2)              # mild preference for small shifts
    k = int(np.argmax(r))
    amp = float(max(W[k] @ t, 0.0) / (t @ t))
    # shift sign: positive lag = window moved to higher index = lower ppm
    return float(r[k]), float(-lags[k] * step), amp, float(W[k].max())


def shape_scores(s: Spectrum1D, library, linewidth_hz: float | None = None, tol_scale: float = 1.0,
                 r_min: float = 0.6, info_base: float = 0.7, ppm_range=(0.5, 9.5),
                 exclude=((4.4, 5.2),), min_snr: float = 3.0) -> pd.DataFrame:
    if linewidth_hz is None:
        from .profiling import estimate_linewidth
        linewidth_hz = estimate_linewidth(s)
    field = s.sf
    fw = linewidth_hz / field
    ppm = s.ppm
    y = np.real(s.data).astype(float)
    step = abs(ppm[1] - ppm[0])
    noise = estimate_noise(s)
    rows = []
    for comp in library:
        vis = [cl for cl in comp.visible_clusters(ppm_range=ppm_range)
               if not any(min(a, b) <= cl.ppm <= max(a, b) for a, b in (exclude or []))]
        if not vis:
            continue
        res = [cluster_shape_fit(ppm, y, cl, field, fw, cl.tol * tol_scale, step) for cl in vis]
        nh = np.array([cl.nH for cl in vis])
        r = np.array([max(x[0], 0.0) for x in res])
        h = np.array([x[3] for x in res])
        visible = h > min_snr * noise
        r = np.where(visible, r, 0.0)
        good = (r >= r_min)
        shape = float(np.sum(r * nh) / nh.sum())
        coverage = float(nh[good].sum() / nh.sum())
        amps = np.array([x[2] for x in res])[good]
        if amps.size >= 2 and np.all(amps > 0):
            consistency = float(np.exp(-np.std(np.log(amps))))
        else:
            consistency = 0.5 if amps.size == 1 else 0.0
        info = information_content([cl for cl, g in zip(vis, good) if g])
        conf = (0.5 * shape + 0.25 * coverage + 0.25 * consistency) * (1 - info_base ** info)
        rows.append({"compound_id": comp.id, "compound": comp.name, "ecoli": comp.ecoli,
                     "n_clusters": len(vis), "n_correlated": int(good.sum()),
                     "shape": round(shape, 4), "coverage": round(coverage, 4),
                     "consistency": round(consistency, 4), "information": round(info, 2),
                     "confidence": round(float(conf), 4)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("confidence", ascending=False).reset_index(drop=True)
