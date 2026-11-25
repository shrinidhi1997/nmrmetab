"""Baseline estimation and correction.

Methods (all return the *baseline*; :func:`correct_baseline` subtracts it):

* ``polynomial``  iterative polynomial fit to automatically detected
  signal-free points (Dietrich/Golotvin-style derivative classification)
* ``als``         asymmetric least squares (Eilers & Boelens 2005)
* ``arpls``       asymmetrically reweighted penalized LS (Baek et al. 2015)
* ``airpls``      adaptive iteratively reweighted penalized LS (Zhang 2010)
* ``snip``        statistics-sensitive non-linear iterative peak clipping
* ``median``      rolling median of the spectrum minima
* ``whittaker``   Whittaker smoother through auto-detected noise points
* ``none``

Whittaker-type methods use a banded solver, so they run in milliseconds on
64k-point spectra.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg, ndimage

from .spectrum import Spectrum1D

BASELINE_METHODS = ("arpls", "als", "airpls", "polynomial", "snip", "median", "whittaker", "none")


def _whittaker(y: np.ndarray, w: np.ndarray, lam: float, d: int = 2) -> np.ndarray:
    """Solve (W + lam D'D) z = W y with a banded Cholesky solver."""
    n = y.size
    if d == 2:
        # D'D for second differences: diagonals [1,-4,6,-4,1] with edge fixes
        main = np.full(n, 6.0)
        main[[0, -1]] = 1.0
        main[[1, -2]] = 5.0
        off1 = np.full(n - 1, -4.0)
        off1[[0, -1]] = -2.0
        off2 = np.ones(n - 2)
        ab = np.zeros((3, n))
        ab[0, 2:] = lam * off2
        ab[1, 1:] = lam * off1
        ab[2, :] = lam * main + w
    else:  # first differences
        main = np.full(n, 2.0)
        main[[0, -1]] = 1.0
        ab = np.zeros((2, n))
        ab[0, 1:] = -lam * np.ones(n - 1)
        ab[1, :] = lam * main + w
    return linalg.solveh_banded(ab, w * y, check_finite=False)


def _scale_lam(lam: float, n: int) -> float:
    # lambda values are quoted for ~32k points; keep behaviour similar for other sizes
    return lam * (n / 32768.0) ** 4 if n > 0 else lam


def als(y, lam=1e7, p=0.001, niter=15, scale_lam=True):
    lam = _scale_lam(lam, y.size) if scale_lam else lam
    w = np.ones_like(y)
    z = y
    for _ in range(niter):
        z = _whittaker(y, w, lam)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def arpls(y, lam=1e6, ratio=1e-6, niter=50, scale_lam=True):
    lam = _scale_lam(lam, y.size) if scale_lam else lam
    w = np.ones_like(y)
    z = y
    for _ in range(niter):
        z = _whittaker(y, w, lam)
        d = y - z
        dn = d[d < 0]
        if dn.size < 2:
            break
        m, s = dn.mean(), dn.std() + 1e-30
        wt = 1.0 / (1.0 + np.exp(np.clip(2.0 * (d - (2 * s - m)) / s, -50, 50)))
        if np.linalg.norm(w - wt) / (np.linalg.norm(w) + 1e-30) < ratio:
            w = wt
            break
        w = wt
    return z


def airpls(y, lam=1e6, niter=20, scale_lam=True):
    lam = _scale_lam(lam, y.size) if scale_lam else lam
    w = np.ones_like(y)
    z = y
    absy = np.abs(y).sum() + 1e-30
    for i in range(1, niter + 1):
        z = _whittaker(y, w, lam)
        d = y - z
        dssn = np.abs(d[d < 0].sum())
        if dssn < 0.001 * absy:
            break
        w = np.where(d >= 0, 0.0, np.exp(np.clip(i * np.abs(d) / (dssn + 1e-30), -50, 50)))
        w[0] = w[-1] = np.exp(min(i * (d[d < 0].max() if (d < 0).any() else 0) / (dssn + 1e-30), 50))
    return z


def snip(y, max_half_window=100, smooth=False):
    """SNIP with LLS operator (handles large dynamic range)."""
    v = np.log(np.log(np.sqrt(np.clip(y - y.min(), 0, None) + 1) + 1) + 1)
    n = y.size
    for k in range(1, int(max_half_window) + 1):
        a = v[k:n - k]
        b = 0.5 * (v[:n - 2 * k] + v[2 * k:])
        v[k:n - k] = np.minimum(a, b)
    base = (np.exp(np.exp(v) - 1) - 1) ** 2 - 1 + y.min()
    if smooth:
        base = ndimage.uniform_filter1d(base, 9)
    return base


def noise_points(y: np.ndarray, window: int = 31, k: float = 3.0) -> np.ndarray:
    """Boolean mask of baseline (signal-free) points via derivative thresholding."""
    d = np.abs(np.gradient(ndimage.uniform_filter1d(y, 5)))
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-30
    sig = d > k * sigma
    sig = ndimage.binary_dilation(sig, iterations=max(window // 2, 1))
    return ~sig


def polynomial(y, order=5, niter=30, auto_points=True):
    x = np.linspace(-1, 1, y.size)
    mask = noise_points(y) if auto_points else np.ones(y.size, bool)
    if mask.sum() < order + 2:
        mask = np.ones(y.size, bool)
    xs, ys = x[mask], y[mask]
    for _ in range(niter):
        c = np.polynomial.chebyshev.chebfit(xs, ys, order)
        fit = np.polynomial.chebyshev.chebval(xs, c)
        resid = ys - fit
        thr = 2.0 * np.std(resid)
        keep = resid < thr
        if keep.all() or keep.sum() < order + 2:
            break
        xs, ys = xs[keep], ys[keep]
    return np.polynomial.chebyshev.chebval(x, c)


def median_baseline(y, window=501):
    window = int(window) | 1
    mn = ndimage.minimum_filter1d(y, window)
    return ndimage.uniform_filter1d(ndimage.median_filter(mn, window), window)


def whittaker_noise(y, lam=1e5):
    w = noise_points(y).astype(float)
    if w.sum() < 10:
        w[:] = 1.0
    return _whittaker(y, w, _scale_lam(lam, y.size))


def estimate_baseline(y: np.ndarray, method: str = "arpls", **kw) -> np.ndarray:
    y = np.asarray(np.real(y), dtype=float)
    method = method.lower()
    if method == "none":
        return np.zeros_like(y)
    fn = {"als": als, "arpls": arpls, "airpls": airpls, "snip": snip, "polynomial": polynomial,
          "median": median_baseline, "whittaker": whittaker_noise}.get(method)
    if fn is None:
        raise ValueError(f"unknown baseline method {method!r}; choose from {BASELINE_METHODS}")
    return fn(y, **kw)


def correct_baseline(s: Spectrum1D, method: str = "arpls", **kw) -> Spectrum1D:
    if s.domain != "freq":
        raise ValueError("baseline correction needs a frequency-domain spectrum")
    out = s.copy()
    base = estimate_baseline(np.real(s.data), method, **kw)
    if np.iscomplexobj(s.data):
        out.data = s.data - base
    else:
        out.data = np.asarray(s.data, float) - base
    out.log("baseline", method=method, **kw)
    return out
