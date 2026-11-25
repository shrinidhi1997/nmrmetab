"""Row normalisation (sample-to-sample dilution correction), column scaling
and variance-stabilising transforms.

Normalisation (rows):  none, total, pqn, reference, vector, max, median,
quantile, weight (by a meta column such as dry weight / OD600).

Transforms: none, log, log2, log10, glog, sqrt, cbrt.

Scaling (columns): none, mean (centre), auto (UV), pareto, range, vast, level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NORM_METHODS = ("none", "total", "pqn", "reference", "vector", "max", "median", "quantile", "weight")
SCALE_METHODS = ("none", "mean", "auto", "pareto", "range", "vast", "level")
TRANSFORMS = ("none", "log", "log2", "log10", "glog", "sqrt", "cbrt")


def normalize(X, method: str = "pqn", ppm: np.ndarray | None = None,
              reference_region: tuple[float, float] | None = None,
              weights: np.ndarray | None = None, pqn_reference: str = "median",
              return_factors: bool = False):
    """Normalise rows of ``X`` (array or DataFrame). Returns same type.

    ``reference`` divides by the integral of ``reference_region`` (needs
    ``ppm`` for full spectra, or column labels for binned tables that are
    numeric ppm values).
    """
    is_df = isinstance(X, pd.DataFrame)
    A = X.values.astype(float) if is_df else np.asarray(X, dtype=float)
    method = method.lower()
    f = np.ones(A.shape[0])
    if method == "none":
        pass
    elif method == "total":
        tot = np.abs(A).sum(axis=1)
        f = tot / np.median(tot)
    elif method == "pqn":
        tot = np.abs(A).sum(axis=1)
        T = A / (tot[:, None] / np.median(tot))
        ref = np.median(T, axis=0) if pqn_reference == "median" else T.mean(axis=0)
        mask = (ref > np.percentile(ref[ref > 0], 25)) if (ref > 0).any() else ref != 0
        q = T[:, mask] / ref[mask]
        f = (tot / np.median(tot)) * np.median(q, axis=1)
    elif method == "reference":
        if reference_region is None:
            raise ValueError("reference normalisation needs reference_region")
        lo, hi = min(reference_region), max(reference_region)
        if ppm is None and is_df:
            ppm = np.array([float(str(c).split("_")[0]) for c in X.columns])
        m = (ppm >= lo) & (ppm <= hi)
        if not m.any():
            raise ValueError("reference region outside data")
        r = A[:, m].sum(axis=1)
        f = r / np.median(r)
    elif method == "vector":
        f = np.linalg.norm(A, axis=1)
        f = f / np.median(f)
    elif method == "max":
        f = A.max(axis=1)
        f = f / np.median(f)
    elif method == "median":
        f = np.median(np.where(A > 0, A, np.nan), axis=1)
        f = np.nan_to_num(f, nan=1.0)
        f = f / np.median(f)
    elif method == "quantile":
        ranks = np.argsort(np.argsort(A, axis=1), axis=1)
        mean_sorted = np.sort(A, axis=1).mean(axis=0)
        out = mean_sorted[ranks]
        res = pd.DataFrame(out, index=X.index, columns=X.columns) if is_df else out
        return (res, f) if return_factors else res
    elif method == "weight":
        if weights is None:
            raise ValueError("weight normalisation needs weights (e.g. dry mass)")
        f = np.asarray(weights, dtype=float)
        f = f / np.median(f)
    else:
        raise ValueError(f"unknown normalisation {method!r}")
    f = np.where(f == 0, 1.0, f)
    out = A / f[:, None]
    res = pd.DataFrame(out, index=X.index, columns=X.columns) if is_df else out
    return (res, f) if return_factors else res


def transform(X, method: str = "none", offset: float | None = None):
    is_df = isinstance(X, pd.DataFrame)
    A = X.values.astype(float) if is_df else np.asarray(X, dtype=float)
    method = method.lower()
    if method != "none":
        pos = A[A > 0]
        off = offset if offset is not None else (pos.min() / 2 if pos.size else 1.0)
        if method == "log":
            A = np.log(np.clip(A, 0, None) + off)
        elif method == "log2":
            A = np.log2(np.clip(A, 0, None) + off)
        elif method == "log10":
            A = np.log10(np.clip(A, 0, None) + off)
        elif method == "glog":
            lam = off ** 2
            A = np.log2((A + np.sqrt(A ** 2 + lam)) / 2)
        elif method == "sqrt":
            A = np.sqrt(np.clip(A, 0, None))
        elif method == "cbrt":
            A = np.cbrt(A)
        else:
            raise ValueError(f"unknown transform {method!r}")
    return pd.DataFrame(A, index=X.index, columns=X.columns) if is_df else A


def scale(X, method: str = "pareto"):
    is_df = isinstance(X, pd.DataFrame)
    A = X.values.astype(float) if is_df else np.asarray(X, dtype=float)
    method = method.lower()
    mu = A.mean(axis=0)
    sd = A.std(axis=0, ddof=1) if A.shape[0] > 1 else np.ones(A.shape[1])
    sd = np.where(sd == 0, 1.0, sd)
    if method == "none":
        out = A
    elif method == "mean":
        out = A - mu
    elif method == "auto":
        out = (A - mu) / sd
    elif method == "pareto":
        out = (A - mu) / np.sqrt(sd)
    elif method == "range":
        rng = A.max(axis=0) - A.min(axis=0)
        out = (A - mu) / np.where(rng == 0, 1, rng)
    elif method == "vast":
        out = (A - mu) / sd * (mu / sd)
    elif method == "level":
        out = (A - mu) / np.where(mu == 0, 1, mu)
    else:
        raise ValueError(f"unknown scaling {method!r}")
    return pd.DataFrame(out, index=X.index, columns=X.columns) if is_df else out
