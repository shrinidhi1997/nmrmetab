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
    ion_snr: float = 3.0                   # an ion must rise this many x its own local noise (0 = off)
    noise_window_s: float = 60.0           # block for local noise / column bleed; 0 = one global value
    min_peak_ions: int = 3                 # a peak needs this many ions above their noise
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
    rt_aligned: float | None = None        # s, after alignment to retention standards
    recovered: bool = False                # found under a subtracted contaminant peak
    marker: str = ""                       # retention marker (e.g. "FAME C16", "C20 alkane")

    def as_dict(self):
        o = np.argsort(-self.intensity)[:5]
        return {"peak": self.index, "rt_s": round(self.rt, 3), "rt_min": round(self.rt / 60, 4),
                "rt_aligned_min": None if self.rt_aligned is None else round(self.rt_aligned / 60, 4),
                "ri": None if self.ri is None else round(self.ri, 1), "height": self.height, "area": self.area,
                "snr": round(self.snr, 1), "model_ion": self.model_ion, "n_ions": self.n_ions,
                "purity": round(self.purity, 3), "recovered": self.recovered, "marker": self.marker,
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


def local_background(y: np.ndarray, dt: float, window_s: float, floor: float):
    """(background, noise) of a trace along the run. In blocks of ``window_s`` the
    background is the median and the noise the spread BELOW it (median - 16th
    percentile), which peaks do not inflate. Summing hundreds of baseline-clipped
    ion traces leaves a positive offset that grows with column bleed; without
    this correction every bleed fluctuation late in the run counts as a peak."""
    n = y.size
    w = max(20, int(round(window_s / max(dt, 1e-6))))
    if window_s <= 0 or n < 3 * w:
        return np.zeros(n), np.full(n, floor)
    step = max(1, w // 2)
    mid = np.arange(0, n, step)
    med, low = np.empty(mid.size), np.empty(mid.size)
    for j, m in enumerate(mid):
        med[j], low[j] = np.percentile(y[max(0, m - w // 2):m + w // 2 + 1], [50, 16])
    # a crowded region must not raise its own background: compare with the neighbours
    med = ndimage.minimum_filter1d(med, 3, mode="nearest")
    x = np.arange(n)
    noise = np.maximum(med - np.minimum(low, med), 0)
    return np.interp(x, mid, med), np.maximum(np.interp(x, mid, noise), floor)


def gate_ions(Mb: np.ndarray, dt: float, window_s: float, k: float, persist: int = 0) -> np.ndarray:
    """Ion matrix minus each ion's own local noise level (soft threshold).

    Per ion and block of ``window_s``: level = median + k x (84th percentile -
    median), at least k x the typical size of an isolated noise reading. What is
    left is signal that stands out of that ion's bleed and noise, so summing
    hundreds of ions no longer sums hundreds of noise floors.
    ``persist``: an ion must stay up for this many consecutive scans; a single
    random reading smoothed over 5 points is only 3 scans long."""
    n, m = Mb.shape
    w = max(40, int(round(window_s / max(dt, 1e-6))))
    if k <= 0 or window_s <= 0 or n < 3 * w:
        return Mb
    edges = np.arange(0, n, w)
    if n - edges[-1] < w // 2 and edges.size > 1:
        edges = edges[:-1]
    ends = np.append(edges[1:], n)
    pos = Mb[::7][Mb[::7] > 0]
    floor = float(np.percentile(pos, 50)) if pos.size else 0.0
    lev = np.empty((edges.size, m), np.float32)
    for j, (a, b) in enumerate(zip(edges, ends)):
        seg = Mb[a:b]
        i50, i84 = int(0.50 * (b - a)), int(0.84 * (b - a))
        q = np.partition(seg, (i50, i84), axis=0)
        lev[j] = q[i50] + k * np.maximum(q[i84] - q[i50], floor)
    # a peak wider than the block must not gate itself: use the lower neighbour
    lev = ndimage.minimum_filter1d(lev, 3, axis=0, mode="nearest")
    out = np.empty_like(Mb)
    mid = (edges + ends) / 2.0
    for j, (a, b) in enumerate(zip(edges, ends)):
        x = np.arange(a, b)
        i = np.clip(np.searchsorted(mid, x) - 1, 0, max(mid.size - 2, 0))
        f = np.clip((x - mid[i]) / (mid[i + 1] - mid[i]), 0, 1).astype(np.float32)[:, None]
        out[a:b] = np.clip(Mb[a:b] - (lev[i] * (1 - f) + lev[i + 1] * f), 0, None)
    if persist > 1:
        up = (out > 0).astype(np.uint8)
        up = ndimage.minimum_filter1d(up, persist, axis=0, mode="constant")
        up = ndimage.maximum_filter1d(up, persist, axis=0, mode="constant",
                                      origin=-1 if persist % 2 == 0 else 0)
        out *= up
    return out


def prepare_matrix(c: Chromatogram, cfg: GCMSConfig | None = None):
    """(masses, baseline-corrected ion matrix, rt, dt, TIC noise) as used by peak detection."""
    cfg = cfg or GCMSConfig()
    key = repr(cfg)
    if getattr(c, "_prep", None) is not None and c._prep[0] == key:
        return c._prep[1]
    masses, M = c.nominal_matrix(cfg.mz_min, cfg.mz_max)
    if cfg.exclude_mz:
        keep = ~np.isin(masses, np.asarray(cfg.exclude_mz, int))
        masses, M = masses[keep], M[:, keep]
    rt = np.asarray(c.rt, float)
    dt = float(np.median(np.diff(rt))) if rt.size > 1 else 1.0
    Ms = _smooth(M, cfg.smooth_points)
    Mb = np.clip(Ms - _baseline(Ms, cfg, dt), 0, None)
    noise = noise_level(_smooth(M.sum(axis=1), 0) - _baseline(M.sum(axis=1), cfg, dt))
    c._matrix = None                       # the raw matrix is no longer needed: keep memory low
    c._prep = (key, (masses, Mb, rt, dt, noise))
    return c._prep[1]


def detect_peaks(c: Chromatogram, cfg: GCMSConfig | None = None) -> list[GCPeak]:
    """Find chromatographic peaks on the TIC and extract a clean spectrum for each."""
    cfg = cfg or GCMSConfig()
    masses, Mb, rt, dt, noise = prepare_matrix(c, cfg)
    mask = np.ones(rt.size, bool)
    if cfg.rt_window:
        mask = (rt >= cfg.rt_window[0]) & (rt <= cfg.rt_window[1])
    peaks = _peaks_from_matrix(Mb, masses, rt, dt, noise, cfg, mask, cfg.min_snr)
    c.history.append(("detect_peaks", {"n": len(peaks), "noise": noise}))
    return peaks


def _peaks_from_matrix(Mb, masses, rt, dt, noise, cfg: GCMSConfig, mask, min_snr) -> list[GCPeak]:
    persist = (cfg.smooth_points if cfg.smooth_points >= 5 else 3) if cfg.min_width_s / max(dt, 1e-6) >= 2.5 else 0
    G = gate_ions(Mb, dt, cfg.noise_window_s, cfg.ion_snr, min(persist, 5))
    tic = G.sum(axis=1)
    if G is not Mb:
        tic = ndimage.uniform_filter1d(tic, max(1, int(round(0.6 / max(dt, 1e-6)))))
        # Gating removes nearly all noise, so the leftover noise alone would make random
        # coincidences look significant. Floor: 1/5 of the raw TIC noise, i.e. the default
        # S/N of 10 asks for twice the raw TIC noise (random events stay below 1.6 x).
        noise = max(noise_level(tic), noise / 5.0, 1e-9)
    bg, nl = local_background(tic, dt, cfg.noise_window_s if G is not Mb else 0, noise)
    y = np.where(mask, np.clip(tic - bg, 0, None), 0)
    # a one-scan electronic burst smoothed over n points is ~0.7 n points wide
    min_w = max(1, cfg.min_width_s / dt / 2, 0.72 * cfg.smooth_points if G is not Mb else 0)
    pk, props = signal.find_peaks(y, height=min_snr * nl, prominence=min_snr * nl * 0.5,
                                  distance=max(1, int(cfg.min_distance_s / dt)), width=min_w)
    if not pk.size:
        return []
    _, _, lft, rgt = signal.peak_widths(y, pk, rel_height=0.95)
    peaks = []
    for n, (i, l, r) in enumerate(zip(pk, lft.astype(int), np.ceil(rgt).astype(int))):
        l, r = max(l, 0), min(r, rt.size - 1)
        spec = G[i].copy()
        model_ion, purity = None, 1.0
        if cfg.deconvolve and r - l >= 3:
            spec, model_ion, purity = _deconvolve(G, masses, i, l, r, cfg)
        if spec.max() <= 0:
            continue
        keep = spec >= cfg.rel_intensity_cut * spec.max()
        if keep.sum() < (cfg.min_peak_ions if G is not Mb else 1):
            continue
        area = float(np.trapezoid(y[l:r + 1], rt[l:r + 1])) if r > l else float(y[i])
        # sub-scan apex by parabolic interpolation
        rti = rt[i]
        if 0 < i < rt.size - 1:
            a, b, cc = y[i - 1], y[i], y[i + 1]
            den = a - 2 * b + cc
            if den != 0:
                rti = rt[i] + 0.5 * (a - cc) / den * dt
        peaks.append(GCPeak(index=len(peaks) + 1, rt=float(rti), scan=int(i), left=int(l), right=int(r),
                            height=float(y[i]), area=area, snr=float(y[i] / nl[i]),
                            mz=masses[keep].astype(float), intensity=spec[keep], model_ion=model_ion,
                            n_ions=int(keep.sum()), purity=purity))
    return peaks


def _spec_cos(a_mz, a_i, b_mz, b_i) -> float:
    va, vb = np.zeros(1001), np.zeros(1001)
    for v, m, i in ((va, a_mz, a_i), (vb, b_mz, b_i)):
        k = np.clip(np.round(np.asarray(m, float)).astype(int), 0, 1000)
        np.maximum.at(v, k, np.sqrt(np.clip(np.asarray(i, float), 0, None)))
    n = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(va @ vb / n) if n else 0.0


def recover_hidden_peaks(c: Chromatogram, peaks: list[GCPeak], contaminant_idx, cfg: GCMSConfig | None = None,
                         min_snr: float = 5.0, window_widths: float = 1.5, max_half_window_s: float = 15.0
                         ) -> list[GCPeak]:
    """Small peaks masked by large contaminant peaks.

    Each contaminant peak (indices into ``peaks``) is removed from the ion
    matrix (its spectrum x a robust elution profile, see
    :func:`contaminants.subtract_component`); peaks are then searched again on
    the residual, inside the contaminant windows only, with the lower
    ``min_snr``. Returns the new peaks (``recovered`` = True), not yet merged."""
    from .contaminants import subtract_component
    cfg = cfg or GCMSConfig()
    idx = [i for i in contaminant_idx if 0 <= i < len(peaks)]
    if not idx:
        return []
    masses, Mb, rt, dt, noise = prepare_matrix(c, cfg)
    R = Mb
    mask = np.zeros(rt.size, bool)
    col = {int(m): j for j, m in enumerate(masses)}
    for i in idx:
        p = peaks[i]
        spec = np.zeros(masses.size)
        for m, v in zip(np.round(p.mz).astype(int), p.intensity):
            if m in col:
                spec[col[m]] = v
        w = max(2, int(round((p.right - p.left) * window_widths / 2)))
        cap = max(2, int(round(max_half_window_s / dt)))          # broad tails (solvent front) stay local
        l = max(p.left - w, p.scan - cap, 0)
        r = min(p.right + w, p.scan + cap, rt.size - 1)
        R = subtract_component(R, l, r, p.scan, spec)
        mask[l:r + 1] = True
    if cfg.rt_window:
        mask &= (rt >= cfg.rt_window[0]) & (rt <= cfg.rt_window[1])
    if not mask.any():
        return []
    found = _peaks_from_matrix(R, masses, rt, dt, noise, cfg, mask, min_snr)
    out = []
    for q in found:
        dup = False
        for p in peaks:
            if abs(p.rt - q.rt) <= max(cfg.min_distance_s, dt * 2) and \
                    _spec_cos(p.mz, p.intensity, q.mz, q.intensity) >= 0.85:
                dup = True
                break
        if not dup:
            q.recovered = True
            out.append(q)
    c.history.append(("recover_hidden_peaks", {"contaminants": len(idx), "recovered": len(out)}))
    return out


def _deconvolve(Mb, masses, i, l, r, cfg: GCMSConfig):
    """Clean spectrum of one component: ions that peak together with the component
    and follow its elution profile.

    The apex of an ion is the centroid of the top of its profile, not its highest
    scan: on a flat-topped peak at 5 scans/s noise moves the highest scan by 2-4
    scans, which used to discard M+ and [M-31]+ at random. The profile is the mean
    of the best model ions, and intensities are least-squares amplitudes of that
    profile, so they average over the peak instead of trusting a single scan."""
    seg = np.asarray(Mb[l:r + 1], float)
    n, k = seg.shape[0], i - l
    top = seg.max(axis=0)
    has = top > 0
    if not has.any():
        return np.asarray(Mb[i]).copy(), None, 0.0
    # search the ion apex near the component only, so a neighbour inside l..r cannot win
    tot = seg.sum(axis=1)
    half = tot >= 0.5 * tot[k]
    lo = hi = k
    while lo > 0 and half[lo - 1]:
        lo -= 1
    while hi < n - 1 and half[hi + 1]:
        hi += 1
    fwhm = hi - lo + 1
    tol = max(float(cfg.apex_tolerance_scans), 0.2 * fwhm)
    x = np.arange(n, dtype=float)[:, None]
    w = np.where(seg >= 0.6 * np.where(has, top, 1.0), seg, 0.0)
    am = np.argmax(seg, axis=0)
    w *= np.abs(x - am) <= fwhm                       # one maximum only
    apex = (w * x).sum(axis=0) / np.maximum(w.sum(axis=0), 1e-12)
    height = seg[k]
    cand = has & (np.abs(apex - k) <= tol) & (seg[max(0, k - 1):k + 2].max(axis=0) > 0)
    if cand.sum() < 1:
        return np.asarray(Mb[i]).copy(), None, 0.0
    edge = 0.5 * (seg[0] + seg[-1]) + 0.01 * top + 1e-12
    score = np.where(cand, np.sqrt(height) * np.log1p(height / edge), -np.inf)
    j = int(np.argmax(score))

    def corr_with(model):
        m0 = model - model.mean()
        S = seg - seg.mean(axis=0)
        return (S * m0[:, None]).sum(axis=0) / (np.sqrt((S ** 2).sum(axis=0) * (m0 ** 2).sum()) + 1e-12)

    c1 = np.where(cand, corr_with(seg[:, j]), -1)
    best = [q for q in np.argsort(-score)[:12] if np.isfinite(score[q]) and c1[q] >= 0.9][:6] or [j]
    model = (seg[:, best] / top[best]).mean(axis=1)
    good = cand & (corr_with(model) >= cfg.min_shape_corr)
    if good.sum() < cfg.min_ions:  # too few - relax to apex coincidence only
        good = cand
    a, b = max(0, k - max(1, fwhm // 2)), min(n, k + max(1, fwhm // 2) + 1)
    mc = model[a:b]
    amp = (seg[a:b] * mc[:, None]).sum(axis=0) / max(float((mc ** 2).sum()), 1e-12) * model[k]
    spec = np.where(good, amp, 0.0)
    purity = float(min(1.0, spec.sum() / (height.sum() + 1e-12)))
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
        if "ri" in cols:          # markers with explicit RI values (e.g. Fiehn FAME RI)
            cn = alkanes[cols["ri"]].to_numpy(float) / 100.0
        else:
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


# --------------------------------------------------------------------- FAME markers (Fiehn RI)
# Fiehn retention indices of the saturated FAME markers (BinBase / FiehnLib, RTX-5Sil MS)
FIEHN_FAME_RI = {8: 262320, 9: 323120, 10: 381020, 12: 487220, 14: 582620, 16: 668720, 18: 747420,
                 20: 819620, 22: 886620, 24: 948820, 26: 1006900, 28: 1061700, 30: 1113100}


def fame_mw(carbons: int) -> int:
    """Nominal molecular weight of the methyl ester of the saturated C<n> fatty acid."""
    return 14 * carbons + 46


def find_fames(peaks: list[GCPeak], carbons=None, mark: bool = True) -> pd.DataFrame:
    """Saturated FAME markers among detected peaks: base peak m/z 74 (McLafferty),
    m/z 87 >= 20 %, and the molecular ion (14n + 46) present to assign the chain
    length. Returns carbon, rt_s, ri (Fiehn RI) - usable as an RI ladder."""
    carbons = list(carbons or FIEHN_FAME_RI)
    want = {fame_mw(n): n for n in carbons}
    best = {}
    for p in peaks:
        d = dict(zip(np.round(p.mz).astype(int), p.intensity))
        b = max(d.values()) if d else 0
        if not b or d.get(74, 0) < 0.6 * b or d.get(87, 0) < 0.2 * b:
            continue
        for mw, n in sorted(want.items(), reverse=True):   # heaviest consistent chain
            if d.get(mw, 0) >= 0.005 * b or d.get(mw - 31, 0) >= 0.02 * b:   # M+ or [M-OCH3]+
                if n not in best or p.height > best[n].height:
                    best[n] = p
                break
    rows = sorted(((n, p) for n, p in best.items()), key=lambda t: t[1].rt)
    # keep a monotonic ladder (carbon number must increase with RT)
    out, last = [], -1
    for n, p in rows:
        if n > last:
            out.append((n, p))
            last = n
    if mark:
        for n, p in out:
            p.marker = f"FAME C{n}"
    return pd.DataFrame({"carbon": [n for n, _ in out], "rt_s": [p.rt for _, p in out],
                         "ri": [FIEHN_FAME_RI.get(n, np.nan) for n, _ in out]})


def find_markers(c: Chromatogram, peaks: list[GCPeak], kind: str = "alkanes", first_carbon: int | None = None):
    """Retention markers in one run: ``alkanes`` (Kovats) or ``fames`` (Fiehn RI)."""
    if kind == "fames":
        return find_fames(peaks)
    lad = find_alkanes(c, peaks, first_carbon)
    rts = set(lad["rt_s"])
    for p in peaks:
        if p.rt in rts:
            p.marker = f"C{int(lad.loc[lad['rt_s'] == p.rt, 'carbon'].iloc[0])} alkane"
    return lad


# --------------------------------------------------------------------- RT alignment to standards
def align_retention_times(anchors: dict, reference: str | None = None) -> dict:
    """Piecewise-linear retention-time warps from anchor peaks.

    ``anchors``: sample -> {anchor name: rt_s} (FAME/alkane markers spiked into
    every run, or internal standards such as ribitol). Each run is mapped onto
    the reference run (default: the run with most anchors) through the anchors
    both share; outside the first/last anchor the end segments are extended
    linearly. Returns sample -> callable(rt_s) -> aligned rt_s."""
    if not anchors:
        return {}
    reference = reference or max(anchors, key=lambda s: len(anchors[s]))
    ref = anchors[reference]
    warps = {}
    for sid, a in anchors.items():
        common = sorted(set(a) & set(ref), key=lambda k: a[k])
        x = np.array([a[k] for k in common], float)
        y = np.array([ref[k] for k in common], float)
        if x.size == 0:
            warps[sid] = lambda t: np.asarray(t, float)
        elif x.size == 1:
            d = y[0] - x[0]
            warps[sid] = lambda t, d=d: np.asarray(t, float) + d
        else:
            o = np.argsort(x)
            x, y = x[o], y[o]
            keep = np.concatenate([[True], np.diff(x) > 0])
            x, y = x[keep], y[keep]

            def f(t, x=x, y=y):
                t = np.asarray(t, float)
                out = np.interp(t, x, y)
                lo, hi = t < x[0], t > x[-1]
                out = np.where(lo, y[0] + (t - x[0]) * (y[1] - y[0]) / (x[1] - x[0]), out)
                return np.where(hi, y[-1] + (t - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2]), out)
            warps[sid] = f
    return warps


def apply_rt_alignment(peaks_by_sample: dict, warps: dict) -> None:
    for sid, plist in peaks_by_sample.items():
        w = warps.get(sid)
        if w is None:
            continue
        for p in plist:
            p.rt_aligned = float(w(p.rt))
