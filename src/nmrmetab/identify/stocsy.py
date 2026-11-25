"""STOCSY (statistical total correlation spectroscopy, Cloarec et al. 2005)
and STOCSY-assisted identification: peaks that co-vary across samples with a
driver peak most likely belong to the same molecule; the correlated peak set
is then matched to the library."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ..core.dataset import Dataset
from ..library.model import Library


def stocsy(ds: Dataset, driver_ppm: float, method: str = "pearson") -> tuple[np.ndarray, np.ndarray]:
    """Return (correlation, covariance) of every point with the driver point."""
    X = ds.X
    j = int(np.argmin(np.abs(ds.ppm - driver_ppm)))
    if method == "spearman":
        from scipy.stats import rankdata
        X = np.apply_along_axis(rankdata, 0, X)
    Xc = X - X.mean(axis=0)
    d = Xc[:, j]
    cov = Xc.T @ d / max(X.shape[0] - 1, 1)
    sd = Xc.std(axis=0, ddof=1) * d.std(ddof=1)
    r = np.divide(cov * 1.0, sd, out=np.zeros_like(cov), where=sd > 0)
    return r, cov


def correlated_peaks(ds: Dataset, driver_ppm: float, r_min: float = 0.8,
                     method: str = "pearson") -> pd.DataFrame:
    r, cov = stocsy(ds, driver_ppm, method)
    mean = ds.X.mean(axis=0)
    idx, _ = find_peaks(mean, prominence=np.max(mean) * 0.002)
    idx = idx[r[idx] >= r_min]
    return pd.DataFrame({"ppm": ds.ppm[idx], "r": r[idx], "covariance": cov[idx],
                         "height": mean[idx]}).sort_values("ppm", ascending=False)


def stocsy_identify(ds: Dataset, driver_ppm: float, library: Library, field_mhz: float = 600.0,
                    r_min: float = 0.8, method: str = "pearson") -> pd.DataFrame:
    """Rank library compounds by how well their clusters coincide with the
    set of peaks correlated to ``driver_ppm`` (the driver must be explained)."""
    from .peak_matching import match_peaks

    cp = correlated_peaks(ds, driver_ppm, r_min, method)
    if cp.empty:
        return pd.DataFrame()
    mm = match_peaks(cp.rename(columns={"height": "height"}), library, field_mhz,
                     min_coverage=0.3, line_tol=0.006, min_line_fraction=0.3)
    if mm.empty:
        return mm
    has_driver = mm["matched_ppm"].apply(
        lambda s: any(abs(float(x) - driver_ppm) < 0.03 for x in str(s).split(";") if x))
    mm = mm[has_driver].copy()
    mm["n_correlated_peaks"] = len(cp)
    return mm.reset_index(drop=True)
