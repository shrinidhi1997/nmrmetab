"""Data pre-treatment before statistics (as in MetaboAnalyst / statTarget /
MS-DIAL): missing-value imputation, feature filtering (missing fraction, QC
RSD, low variance) and QC-based signal-drift and batch correction
(QC-RLSC: LOWESS of the pooled-QC intensities against injection order)."""
from __future__ import annotations

import numpy as np
import pandas as pd

IMPUTE_METHODS = ["none", "half-min", "min", "median", "mean", "knn", "zero"]
BATCH_METHODS = ["none", "median", "mean"]


def _as_missing(X: pd.DataFrame, zero_as_missing: bool) -> pd.DataFrame:
    X = X.astype(float)
    if zero_as_missing:
        X = X.mask(X == 0)
    return X


def missing_fraction(X: pd.DataFrame, zero_as_missing: bool = True) -> pd.Series:
    return _as_missing(X, zero_as_missing).isna().mean()


def impute(X: pd.DataFrame, method: str = "half-min", zero_as_missing: bool = True, k: int = 5) -> pd.DataFrame:
    """Fill missing values.

    half-min: half of the feature's smallest detected value (detection limit
    surrogate, MetaboAnalyst default); min; median; mean; zero; knn: mean of the
    ``k`` most similar samples (Euclidean on the features both samples have)."""
    method = (method or "none").lower()
    if method == "none":
        return X
    X = _as_missing(X, zero_as_missing)
    if method == "zero":
        return X.fillna(0.0)
    if method in ("half-min", "min"):
        mins = X.min()
        overall = np.nanmin(X.to_numpy()) if np.isfinite(X.to_numpy()).any() else 0.0
        mins = mins.fillna(overall)
        return X.fillna(mins / 2 if method == "half-min" else mins)
    if method == "median":
        return X.fillna(X.median()).fillna(0.0)
    if method == "mean":
        return X.fillna(X.mean()).fillna(0.0)
    if method == "knn":
        A = X.to_numpy()
        out = A.copy()
        miss = np.isnan(A)
        # standardise for the distance only
        mu, sd = np.nanmean(A, 0), np.nanstd(A, 0)
        sd[~np.isfinite(sd) | (sd == 0)] = 1.0
        Z = (A - mu) / sd
        for i in np.nonzero(miss.any(axis=1))[0]:
            both = ~np.isnan(Z) & ~np.isnan(Z[i])
            d = np.where(both.sum(1) > 0, np.sqrt(np.nansum((Z - Z[i]) ** 2 * both, 1) / np.maximum(both.sum(1), 1)),
                         np.inf)
            d[i] = np.inf
            for j in np.nonzero(miss[i])[0]:
                cand = np.nonzero(~np.isnan(A[:, j]) & np.isfinite(d))[0]
                if cand.size == 0:
                    continue
                nn = cand[np.argsort(d[cand])[:k]]
                out[i, j] = A[nn, j].mean()
        res = pd.DataFrame(out, index=X.index, columns=X.columns)
        return impute(res, "half-min", zero_as_missing=False)   # features with no neighbours
    raise ValueError(f"unknown imputation method {method!r}; choose from {IMPUTE_METHODS}")


def rsd(X: pd.DataFrame) -> pd.Series:
    """Relative standard deviation (%) per feature."""
    m = X.mean()
    return (X.std(ddof=1) / m.where(m != 0) * 100).abs()


def filter_features(X: pd.DataFrame, max_missing: float = 0.5, qc_mask=None, max_qc_rsd: float = 30.0,
                    low_variance_pct: float = 0.0, zero_as_missing: bool = True):
    """Drop features that are missing in more than ``max_missing`` of the samples,
    whose RSD in the pooled-QC samples exceeds ``max_qc_rsd`` % (needs
    ``qc_mask``), and the ``low_variance_pct`` % with the smallest IQR among the
    study samples. Returns (filtered table, report with the reason per feature)."""
    rep = pd.DataFrame(index=X.columns)
    rep["missing_fraction"] = missing_fraction(X, zero_as_missing)
    reason = pd.Series("", index=X.columns, dtype=object)
    reason[rep["missing_fraction"] > max_missing] = "missing"
    qc = None if qc_mask is None else pd.Series(qc_mask, index=X.index).astype(bool)
    if qc is not None and qc.sum() >= 2:
        rep["qc_rsd"] = rsd(_as_missing(X.loc[qc], zero_as_missing))
        reason[(reason == "") & (rep["qc_rsd"] > max_qc_rsd)] = "QC RSD"
    if low_variance_pct > 0:
        study = X.loc[~qc] if qc is not None else X
        iqr = study.quantile(0.75) - study.quantile(0.25)
        rep["iqr"] = iqr
        cut = np.nanpercentile(iqr, low_variance_pct)
        reason[(reason == "") & (iqr <= cut)] = "low variance"
    rep["removed"] = reason
    keep = reason == ""
    return X.loc[:, keep.to_numpy()], rep


def _lowess(x, y, frac):
    from statsmodels.nonparametric.smoothers_lowess import lowess
    return lowess(y, x, frac=frac, it=1, return_sorted=False)


def drift_correct(X: pd.DataFrame, order, qc_mask, batch=None, frac: float = 0.75, min_qc: int = 6,
                  zero_as_missing: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """QC-based robust LOESS signal correction (QC-RLSC, Dunn et al. 2011).

    For every feature (and batch) a LOWESS curve is fitted to the pooled-QC
    intensities against injection ``order``; every sample is divided by the
    curve at its position and multiplied by the median QC intensity of the
    whole run (which also removes batch offsets). With fewer
    than ``min_qc`` QCs in a batch a straight line is fitted instead (2-5 QCs)
    or the batch is left as it is (1 QC). The QC RSD after correction is
    optimistic (the QCs were used for the fit). Returns (corrected, QC RSD
    before/after)."""
    order = pd.Series(order, index=X.index).astype(float)
    qc = pd.Series(qc_mask, index=X.index).astype(bool)
    batch = pd.Series("1" if batch is None else batch, index=X.index).astype(str)
    Xm = _as_missing(X, zero_as_missing)
    out = Xm.copy()
    # every batch is brought onto the median QC level of the whole run, so the
    # correction also removes batch offsets
    targets = Xm.loc[qc].where(Xm.loc[qc] > 0).median()
    for b in batch.unique():
        rows = batch == b
        q = rows & qc
        if q.sum() < 2:
            continue
        xo = order[q].to_numpy()
        for col in X.columns:
            y = Xm.loc[q, col].to_numpy(float)
            ok = np.isfinite(y) & (y > 0)
            if ok.sum() < 2:
                continue
            xq, yq = xo[ok], y[ok]
            if ok.sum() >= min_qc:
                fit = _lowess(xq, yq, frac)
            else:
                fit = np.polyval(np.polyfit(xq, yq, 1), xq)
            o = np.argsort(xq)
            curve = np.interp(order[rows].to_numpy(), xq[o], fit[o])   # flat beyond the first/last QC
            curve = np.where(curve > 0, curve, np.nan)
            target = targets[col] if np.isfinite(targets[col]) else np.median(yq)
            out.loc[rows, col] = Xm.loc[rows, col].to_numpy(float) / curve * target
    rep = pd.DataFrame({"qc_rsd_before": rsd(Xm.loc[qc]), "qc_rsd_after": rsd(out.loc[qc])})
    if not zero_as_missing:
        out = out.fillna(X)
    return out, rep


def batch_correct(X: pd.DataFrame, batch, method: str = "median", reference_mask=None,
                  log: bool = True) -> pd.DataFrame:
    """Remove batch offsets: each feature's batch median (or mean) is moved onto
    the overall one - on the log scale (multiplicative effects, ``log=True``).
    ``reference_mask`` (e.g. the QC samples) computes the offsets from those
    samples only."""
    if method == "none":
        return X
    batch = pd.Series(batch, index=X.index).astype(str)
    ref = pd.Series(True if reference_mask is None else reference_mask, index=X.index).astype(bool)
    A = X.astype(float)
    pos = A.where(A > 0)
    L = np.log(pos) if log else A
    agg = (lambda d: d.median()) if method == "median" else (lambda d: d.mean())
    overall = agg(L[ref])
    out = L.copy()
    for b in batch.unique():
        rows = batch == b
        r = rows & ref
        if r.sum() == 0:
            r = rows
        shift = (agg(L[r]) - overall).fillna(0.0)
        out.loc[rows] = L.loc[rows] - shift
    res = np.exp(out) if log else out
    return res.where(res.notna(), X)


def qc_summary(X: pd.DataFrame, qc_mask, zero_as_missing: bool = True) -> pd.DataFrame:
    """Per-feature QC RSD, study-sample RSD and the D-ratio (QC spread relative to
    the biological spread; < 50 % is acceptable, Broadhurst et al. 2018)."""
    qc = pd.Series(qc_mask, index=X.index).astype(bool)
    Xm = _as_missing(X, zero_as_missing)
    out = pd.DataFrame({"qc_rsd": rsd(Xm.loc[qc]), "sample_rsd": rsd(Xm.loc[~qc])})
    out["d_ratio"] = (Xm.loc[qc].std(ddof=1) / Xm.loc[~qc].std(ddof=1).replace(0, np.nan) * 100)
    return out.sort_values("qc_rsd")
