"""GC-MS processing: smoothing, baseline, peak detection, spectral
deconvolution (AMDIS-like model-ion approach), retention indices, peak areas."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage, signal

from .io import Chromatogram


@dataclass
class GCMSConfig:
    smooth_points: int = 5                 # Savitzky-Golay window on the TIC / ion traces (0 = off)
    baseline: str = "tophat"               # tophat | median | none
    baseline_window_s: float = 30.0        # structuring element width for the baseline
    min_snr: float = 10.0                  # peak height / noise on the TIC
    min_width_s: float = 0.6
    min_distance_s: float = 1.0
    deconvolve: bool = True                # per-ion apex coincidence + shape correlation
    apex_tolerance_scans: int = 1
    min_shape_corr: float = 0.80
    min_ions: int = 5
    rel_intensity_cut: float = 0.005       # drop ions < 0.5 % of the base peak
    mz_min: int | None = None
    mz_max: int | None = None
    exclude_mz: list = field(default_factory=lambda: [])   # e.g. column bleed 207, 281 or carrier 28, 32
    rt_window: list | None = None          # [start_s, end_s]


@dataclass
class GCPeak:
    index: int
    rt: float                    # s
    scan: int
    left: int
    right: int
    height: float
    area: float
    snr: float
    mz: np.ndarray
    intensity: np.ndarray
    model_ion: int | None = None
    n_ions: int = 0
    ri: float | None = None
    purity: float = 1.0

    def as_dict(self):
        o = np.argsort(-self.intensity)[:5]
        return {"peak": self.index, "rt_s": round(self.rt, 3), "rt_min": round(self.rt / 60, 4),
                "ri": None if self.ri is None else round(self.ri, 1), "height": self.height, "area": self.area,
                "snr": round(self.snr, 1), "model_ion": self.model_ion, "n_ions": self.n_ions,
                "purity": round(self.purity, 3),
                "top_ions": " ".join(str(int(round(self.mz[i]))) for i in o)}


def _smooth(y, n):
    if n and n >= 3 and y.size > n:
        n = n if n % 2 else n + 1
        return signal.savgol_filter(y, n, 2 if n > 3 else 1, axis=0)
    return y


def _baseline(y, cfg: GCMSConfig, dt: float):
    if cfg.baseline == "none":
        return np.zeros_like(y)
    w = max(3, int(round(cfg.baseline_window_s / max(dt, 1e-6))))
    if cfg.baseline == "median":
        return ndimage.median_filter(y, size=(w, 1) if y.ndim > 1 else w, mode="nearest")
    # morphological opening (top-hat baseline), then smoothed
    size = (w, 1) if y.ndim > 1 else w
    b = ndimage.grey_opening(y, size=size, mode="nearest")
    return ndimage.uniform_filter1d(b, max(3, w // 3), axis=0, mode="nearest")


def noise_level(y: np.ndarray) -> float:
    d = np.diff(y)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)) + 1e-12


def detect_peaks(c: Chromatogram, cfg: GCMSConfig | None = None) -> list[GCPeak]:
    """Find chromatographic peaks on the TIC and extract a clean spectrum for each."""
    cfg = cfg or GCMSConfig()
    masses, M = c.nominal_matrix(cfg.mz_min, cfg.mz_max)
    if cfg.exclude_mz:
        keep = ~np.isin(masses, np.asarray(cfg.exclude_mz, int))
        masses, M = masses[keep], M[:, keep]
    rt = np.asarray(c.rt, float)
    dt = float(np.median(np.diff(rt))) if rt.size > 1 else 1.0
    Ms = _smooth(M, cfg.smooth_points)
    Mb = np.clip(Ms - _baseline(Ms, cfg, dt), 0, None)
    tic = Mb.sum(axis=1)
    noise = noise_level(_smooth(M.sum(axis=1), 0) - _baseline(M.sum(axis=1), cfg, dt))
    mask = np.ones(rt.size, bool)
    if cfg.rt_window:
        mask = (rt >= cfg.rt_window[0]) & (rt <= cfg.rt_window[1])
    y = np.where(mask, tic, 0)
    pk, props = signal.find_peaks(y, height=cfg.min_snr * noise, prominence=cfg.min_snr * noise * 0.5,
                                  distance=max(1, int(cfg.min_distance_s / dt)),
                                  width=max(1, cfg.min_width_s / dt / 2))
    if not pk.size:
        return []
    _, _, lft, rgt = signal.peak_widths(y, pk, rel_height=0.95)
    peaks = []
    for n, (i, l, r) in enumerate(zip(pk, lft.astype(int), np.ceil(rgt).astype(int))):
        l, r = max(l, 0), min(r, rt.size - 1)
        spec = Mb[i].copy()
        model_ion, purity = None, 1.0
        if cfg.deconvolve and r - l >= 3:
            spec, model_ion, purity = _deconvolve(Mb, masses, i, l, r, cfg)
        if spec.max() <= 0:
            continue
        keep = spec >= cfg.rel_intensity_cut * spec.max()
        if keep.sum() < 1:
            continue
        area = float(np.trapezoid(tic[l:r + 1], rt[l:r + 1])) if r > l else float(tic[i])
        # sub-scan apex by parabolic interpolation
        rti = rt[i]
        if 0 < i < rt.size - 1:
            a, b, cc = y[i - 1], y[i], y[i + 1]
            den = a - 2 * b + cc
            if den != 0:
                rti = rt[i] + 0.5 * (a - cc) / den * dt
        peaks.append(GCPeak(index=len(peaks) + 1, rt=float(rti), scan=int(i), left=int(l), right=int(r),
                            height=float(tic[i]), area=area, snr=float(tic[i] / noise),
                            mz=masses[keep].astype(float), intensity=spec[keep], model_ion=model_ion,
                            n_ions=int(keep.sum()), purity=purity))
    c.history.append(("detect_peaks", {"n": len(peaks), "noise": noise}))
    return peaks


def _deconvolve(Mb, masses, i, l, r, cfg: GCMSConfig):
    """Keep ions whose own apex coincides with the peak apex and whose elution
    profile correlates with the model ion (the sharpest abundant ion)."""
    seg = Mb[l:r + 1]
    k = i - l
    apex = np.argmax(seg, axis=0)
    height = seg[k]
    cand = (np.abs(apex - k) <= cfg.apex_tolerance_scans) & (height > 0)
    if cand.sum() < 1:
        return Mb[i].copy(), None, 0.0
    # model ion: abundant + sharp (high peak/edge ratio)
    edge = 0.5 * (seg[0] + seg[-1]) + 1e-12
    sharp = height / edge
    score = np.where(cand, np.sqrt(height) * np.log1p(sharp), -np.inf)
    j = int(np.argmax(score))
    model = seg[:, j]
    mz_ = model - model.mean()
    S = seg - seg.mean(axis=0)
    corr = (S * mz_[:, None]).sum(axis=0) / (np.sqrt((S ** 2).sum(axis=0) * (mz_ ** 2).sum()) + 1e-12)
    good = cand & (corr >= cfg.min_shape_corr)
    if good.sum() < cfg.min_ions:  # too few - relax to apex coincidence only
        good = cand
    spec = np.where(good, height, 0.0)
    purity = float(spec.sum() / (height.sum() + 1e-12))
    return spec, int(masses[j]), purity


def peak_table(peaks: list[GCPeak]) -> pd.DataFrame:
    return pd.DataFrame([p.as_dict() for p in peaks])


# --------------------------------------------------------------------- retention index
def retention_index(rt, alkanes: pd.DataFrame | dict, isothermal: bool = False):
    """Kovats / van den Dool-Kratz retention index from an n-alkane ladder.

    ``alkanes``: {carbon_number: rt_s} or a DataFrame with columns carbon, rt_s
    (or rt_min). Values outside the ladder are linearly extrapolated."""
    if isinstance(alkanes, pd.DataFrame):
        cols = {c.lower(): c for c in alkanes.columns}
        cn = alkanes[cols.get("carbon", cols.get("c", list(alkanes.columns)[0]))].to_numpy(float)
        if "rt_s" in cols:
            t = alkanes[cols["rt_s"]].to_numpy(float)
        elif "rt_min" in cols:
            t = alkanes[cols["rt_min"]].to_numpy(float) * 60
        else:
            t = alkanes[list(alkanes.columns)[1]].to_numpy(float)
    else:
        cn = np.array(list(alkanes.keys()), float)
        t = np.array(list(alkanes.values()), float)
    o = np.argsort(t)
    cn, t = cn[o], t[o]
    x = np.log(t) if isothermal else t
    xr = np.log(np.asarray(rt, float)) if isothermal else np.asarray(rt, float)
    ri = 100 * np.interp(xr, x, cn, left=np.nan, right=np.nan)
    # linear extrapolation beyond the ladder
    lo, hi = xr < x[0], xr > x[-1]
    if lo.any() and len(x) > 1:
        ri = np.where(lo, 100 * (cn[0] + (xr - x[0]) * (cn[1] - cn[0]) / (x[1] - x[0])), ri)
    if hi.any() and len(x) > 1:
        ri = np.where(hi, 100 * (cn[-1] + (xr - x[-1]) * (cn[-1] - cn[-2]) / (x[-1] - x[-2])), ri)
    return ri


def assign_ri(peaks: list[GCPeak], alkanes) -> list[GCPeak]:
    if alkanes is None or len(alkanes) < 2:
        return peaks
    ri = retention_index([p.rt for p in peaks], alkanes)
    for p, v in zip(peaks, np.atleast_1d(ri)):
        p.ri = float(v) if np.isfinite(v) else None
    return peaks


def find_alkanes(c: Chromatogram, peaks: list[GCPeak], first_carbon: int | None = None) -> pd.DataFrame:
    """Guess an n-alkane ladder from peaks whose spectra are alkane-like
    (m/z 57 > 71 > 85 series, 57 or 43 base peak). Returns carbon, rt_s."""
    rows = []
    for p in peaks:
        d = dict(zip(np.round(p.mz).astype(int), p.intensity))
        b = max(d.values()) if d else 0
        if b and d.get(57, 0) >= 0.6 * b and d.get(71, 0) > d.get(85, 0) > 0 and d.get(43, 0) > 0.3 * b:
            rows.append(p.rt)
    if not rows:
        return pd.DataFrame(columns=["carbon", "rt_s"])
    start = first_carbon or 10
    return pd.DataFrame({"carbon": np.arange(start, start + len(rows)), "rt_s": sorted(rows)})
