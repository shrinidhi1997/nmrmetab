"""Peak picking, lineshape models and multiplet grouping for 1D spectra."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal

from .processing import estimate_noise
from .spectrum import Spectrum1D

PICK_METHODS = ("threshold", "derivative")
THRESHOLD_MODES = ("snr", "absolute", "relative")


# ------------------------------------------------------------------ lineshapes
def lorentzian(x, x0, fwhm, area=1.0):
    g = fwhm / 2.0
    return area * (g / np.pi) / ((x - x0) ** 2 + g ** 2)


def gaussian(x, x0, fwhm, area=1.0):
    s = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return area * np.exp(-0.5 * ((x - x0) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def pseudo_voigt(x, x0, fwhm, area=1.0, eta=0.5):
    return eta * lorentzian(x, x0, fwhm, area) + (1 - eta) * gaussian(x, x0, fwhm, area)


# ---------------------------------------------------------------- peak picking
def pick_peaks(s: Spectrum1D, method: str = "threshold", threshold_mode: str = "snr",
               threshold: float = 5.0, min_distance_hz: float = 0.5,
               prominence_snr: float | None = 3.0, region: tuple[float, float] | None = None,
               exclude: list[tuple[float, float]] | None = None,
               smooth_points: int = 0, noise_region: tuple[float, float] | None = None
               ) -> pd.DataFrame:
    """Pick peaks.

    ``threshold_mode``:
      * ``snr``       height > threshold x noise SD (default 5)
      * ``absolute``  height > threshold (intensity units)
      * ``relative``  height > threshold x max (e.g. 0.01 = 1 %)

    ``method='derivative'`` additionally finds shoulders as minima of the
    smoothed second derivative.

    Returns a DataFrame: ppm, height, snr, fwhm_hz, area, index.
    """
    y = np.real(s.data).astype(float)
    if smooth_points and smooth_points > 2:
        y_s = signal.savgol_filter(y, int(smooth_points) | 1, 2)
    else:
        y_s = y
    noise = estimate_noise(s, noise_region)
    if threshold_mode == "snr":
        h = threshold * noise
    elif threshold_mode == "absolute":
        h = threshold
    elif threshold_mode == "relative":
        valid = np.ones(y.size, bool)
        for lo, hi in (exclude or []):
            valid &= ~s.region_mask(lo, hi)
        h = threshold * np.max(y[valid])
    else:
        raise ValueError(f"unknown threshold mode {threshold_mode!r}")
    dist = max(int(min_distance_hz / s.hz_per_point), 1)
    kw = {"height": h, "distance": dist}
    if prominence_snr:
        kw["prominence"] = prominence_snr * noise
    idx, props = signal.find_peaks(y_s, **kw)
    if method == "derivative":
        d2 = signal.savgol_filter(y, max(int(smooth_points) | 1, 11), 3, deriv=2)
        sh, _ = signal.find_peaks(-d2, height=np.std(d2) * threshold)
        sh = sh[y_s[sh] > h]
        idx = np.unique(np.concatenate([idx, sh]))
    keep = np.ones(idx.size, bool)
    if region is not None:
        keep &= (s.ppm[idx] >= min(region)) & (s.ppm[idx] <= max(region))
    for lo, hi in (exclude or []):
        keep &= ~((s.ppm[idx] >= min(lo, hi)) & (s.ppm[idx] <= max(lo, hi)))
    idx = idx[keep]
    if idx.size == 0:
        return pd.DataFrame(columns=["ppm", "height", "snr", "fwhm_hz", "area", "index"])
    widths, _, lips, rips = signal.peak_widths(y_s, idx, rel_height=0.5)
    # sub-point position
    pos = []
    for i in idx:
        if 0 < i < y.size - 1:
            a, b, c = y_s[i - 1], y_s[i], y_s[i + 1]
            den = a - 2 * b + c
            d = 0.5 * (a - c) / den if den != 0 else 0.0
        else:
            d = 0.0
        pos.append(s.ppm[i] + d * (s.ppm[1] - s.ppm[0]))
    fwhm_hz = widths * s.hz_per_point
    area = y[idx] * fwhm_hz / s.sf * np.pi / 2  # Lorentzian area ~ h * pi * fwhm / 2 (ppm units)
    df = pd.DataFrame({"ppm": pos, "height": y[idx], "snr": y[idx] / (noise + 1e-30),
                       "fwhm_hz": fwhm_hz, "area": area, "index": idx})
    df.attrs["noise_sd"] = noise
    df.attrs["threshold"] = h
    return df.sort_values("ppm", ascending=False).reset_index(drop=True)


def group_multiplets(peaks: pd.DataFrame, max_j_hz: float = 20.0, sf: float = 600.0) -> pd.DataFrame:
    """Cluster neighbouring peaks into multiplets (gap < ``max_j_hz``)."""
    if peaks.empty:
        return peaks.assign(multiplet=[])
    p = peaks.sort_values("ppm", ascending=False).reset_index(drop=True)
    gaps = -np.diff(p["ppm"].values) * sf
    cid = np.concatenate([[0], np.cumsum(gaps > max_j_hz)])
    p["multiplet"] = cid
    return p


def multiplet_table(peaks: pd.DataFrame, max_j_hz: float = 20.0, sf: float = 600.0) -> pd.DataFrame:
    g = group_multiplets(peaks, max_j_hz, sf)
    rows = []
    for k, sub in g.groupby("multiplet"):
        w = sub["height"].clip(lower=0).values
        centre = float(np.average(sub["ppm"], weights=w)) if w.sum() > 0 else float(sub["ppm"].mean())
        n = len(sub)
        name = {1: "s", 2: "d", 3: "t", 4: "q"}.get(n, "m")
        if n == 4:
            # distinguish dd from q by line intensity pattern
            h = sub["height"].values
            name = "q" if (h[1] + h[2]) > 2.2 * (h[0] + h[3]) else "dd"
        span = (sub["ppm"].max() - sub["ppm"].min()) * sf
        rows.append({"multiplet": k, "centre_ppm": centre, "n_lines": n, "pattern": name,
                     "span_hz": span, "height": float(sub["height"].max()),
                     "area": float(sub["area"].sum())})
    return pd.DataFrame(rows)
