"""Targeted profiling / full-spectrum deconvolution (Chenomx/ASICS-style).

Algorithm (shift-adaptive non-negative least squares):

1. Every candidate compound is simulated from its library clusters at the
   spectrometer field and the measured line width.
2. Each cluster may move independently within its tolerance (pH and
   concentration shifts); the shift maximising its correlation with the
   current residual (+ its own contribution) is chosen.
3. Amplitudes of all compounds plus a smooth baseline are solved jointly by
   bounded least squares (compound amplitudes >= 0).
4. Steps 2-3 iterate; then compounds that are not supported by the data
   (predicted signal exceeding the observed spectrum, too few supported
   clusters) are eliminated and the model is refitted ("backward
   elimination" -- reduces false positives from greedy fitting).

Amplitudes are in *area per proton*, so with an internal standard of known
concentration (DSS/TSP: 9 H) they convert directly to mM.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import lsq_linear

from ..core.processing import estimate_noise, line_width_hz
from ..core.spectrum import Spectrum1D
from ..library.model import Compound, Library
from .peak_matching import information_content


@dataclass
class ProfilingResult:
    table: pd.DataFrame
    ppm: np.ndarray
    data: np.ndarray
    model: np.ndarray
    baseline: np.ndarray
    components: dict = field(default_factory=dict)  # compound id -> fitted curve
    shifts: dict = field(default_factory=dict)      # compound id -> {cluster: shift}
    params: dict = field(default_factory=dict)

    @property
    def residual(self) -> np.ndarray:
        return self.data - self.model


def _lorentz(x, c, fw):
    g = fw / 2.0
    return (g / np.pi) / ((x - c) ** 2 + g ** 2)


class _ClusterBasis:
    """Precomputes a cluster's lineshape on a local window for fast shifting."""

    def __init__(self, cl, ppm, field, fw_ppm, step):
        self.cl = cl
        lines = np.array(cl.lines, float)
        self.pos = cl.ppm + lines[:, 0] / field
        self.w = lines[:, 1] * cl.nH
        self.max_shift = int(np.ceil(cl.tol / step))
        span = 25 * fw_ppm + 0.004
        lo, hi = self.pos.min() - span, self.pos.max() + span
        # ppm axis is descending
        i0 = int(np.searchsorted(-ppm, -hi))
        i1 = int(np.searchsorted(-ppm, -lo))
        self.i0, self.i1 = max(i0, 0), min(i1, ppm.size)
        x = ppm[self.i0:self.i1]
        self.shape = np.zeros(x.size)
        for p, wi in zip(self.pos, self.w):
            self.shape += wi * _lorentz(x, p, fw_ppm)
        self.shift_pts = 0

    def best_shift(self, target: np.ndarray, penalty: float = 0.3) -> int:
        S = self.max_shift
        a, b = self.i0 - S, self.i1 + S
        pad_l, pad_r = max(0, -a), max(0, b - target.size)
        seg = target[max(a, 0):min(b, target.size)]
        if pad_l or pad_r:
            seg = np.concatenate([np.zeros(pad_l), seg, np.zeros(pad_r)])
        if self.shape.size == 0 or seg.size < self.shape.size:
            return 0
        cc = np.correlate(np.clip(seg, 0, None), self.shape, mode="valid")  # length 2S+1
        lags = np.arange(-S, S + 1)[: cc.size]
        cc = cc * (1 - penalty * (lags / max(S, 1)) ** 2)
        self.shift_pts = int(lags[int(np.argmax(cc))])
        return self.shift_pts

    def column(self, n: int):
        idx = np.arange(self.i0, self.i1) + self.shift_pts
        ok = (idx >= 0) & (idx < n)
        return idx[ok], self.shape[ok]


def estimate_linewidth(s: Spectrum1D, default: float = 1.2) -> float:
    """Line width (Hz): DSS/TSP FWHM if present, otherwise the median FWHM
    of the strongest well-defined peaks."""
    if s.region_mask(-0.05, 0.05).any():
        noise = estimate_noise(s)
        m = s.region_mask(-0.05, 0.05)
        if np.max(np.real(s.data[m])) > 20 * noise:
            lw = line_width_hz(s, 0.0, 0.05)
            if np.isfinite(lw) and 0.3 < lw < 5:
                return float(lw)
    from ..core.peaks import pick_peaks
    pk = pick_peaks(s, threshold=20, exclude=[(4.4, 5.2), (-0.3, 0.3)])
    pk = pk[(pk.fwhm_hz > 0.3) & (pk.fwhm_hz < 5)]
    if len(pk) >= 3:
        return float(np.median(pk.nlargest(20, "height").fwhm_hz))
    return default


def _candidate_gain(cbs, r, sigma, shift_penalty, min_visible):
    """Shift a candidate onto residual ``r`` and return (gain, amplitude, vector)."""
    n = r.size
    for cb in cbs:
        cb.best_shift(r, shift_penalty)
    v = np.zeros(n)
    ratios, vmaxes = [], []
    for cb in cbs:
        rr, vv = cb.column(n)
        if rr.size == 0:
            continue
        v[rr] += vv
        vmax = vv.max()
        core = vv > 0.1 * vmax
        # area-based bound over the multiplet core (robust to small line-position errors)
        avail = np.sum(np.clip(r[rr][core], 0, None)) + 2 * sigma * np.sqrt(core.sum())
        ratios.append(avail / max(np.sum(vv[core]), 1e-30))
        vmaxes.append(vmax)
    if not ratios:
        return 0.0, 0.0, None
    ratios = sorted(ratios)
    a_up = ratios[1] if len(ratios) >= 4 else ratios[0]
    vv = float(v @ v)
    if vv <= 0:
        return 0.0, 0.0, None
    a = min(max(float(v @ r) / vv, 0.0), a_up * 1.05)
    if a <= 0:
        return 0.0, 0.0, None
    visible = sum(1 for vm in vmaxes if a * vm > 5 * sigma)
    if visible < min(min_visible, len(vmaxes)):
        return 0.0, 0.0, None
    gain = 2 * a * float(v @ r) - a * a * vv
    if gain <= 25 * sigma ** 2 * len(vmaxes):
        return 0.0, 0.0, None
    return gain, a, v


def _stepwise_select(bases, order, ys, wmask, sigma, shift_penalty, min_visible=2,
                     greedy: bool = True, prior: dict | None = None, prior_power: float = 2.0):
    """Constrained forward selection ("matching pursuit" with physical bounds).

    Every candidate is shifted onto the current residual and given the largest
    amplitude its multiplets allow without overshooting the residual (all
    multiplets must be present; with >= 4 clusters one overlapped cluster is
    tolerated). With ``greedy=True`` the candidate that explains the most
    remaining signal is added first, so compounds with many well-resolved
    multiplets claim their signals before partial look-alikes can; otherwise
    candidates are taken in the given (prior) order.
    """
    r = np.where(wmask, ys, 0.0).copy()
    chosen = []
    remaining = [ci for ci in order if bases[ci]]
    if not greedy:
        for ci in remaining:
            g, a, v = _candidate_gain(bases[ci], r, sigma, shift_penalty, min_visible)
            if g > 0:
                r -= a * v
                chosen.append(ci)
        return chosen
    gains = {}
    while remaining:
        for ci in remaining:
            if ci not in gains:
                gains[ci] = _candidate_gain(bases[ci], r, sigma, shift_penalty, min_visible)
        best = max(remaining, key=lambda c: gains[c][0] * (prior.get(c, 1.0) ** prior_power if prior else 1.0))
        g, a, v = gains[best]
        if g <= 0:
            break
        r -= a * v
        chosen.append(best)
        remaining.remove(best)
        # only candidates overlapping the region just changed need re-evaluation
        touched = np.nonzero(v)[0]
        lo, hi = touched.min(), touched.max()
        for ci in list(gains):
            if ci in remaining and any(cb.i1 + cb.max_shift >= lo and cb.i0 - cb.max_shift <= hi
                                       for cb in bases[ci]):
                del gains[ci]
    return chosen


def _baseline_basis(n: int, n_knots: int) -> np.ndarray:
    if n_knots <= 0:
        return np.zeros((n, 0))
    x = np.linspace(0, 1, n)
    centers = np.linspace(0, 1, n_knots)
    width = 1.0 / max(n_knots - 1, 1)
    B = np.maximum(0, 1 - np.abs(x[:, None] - centers[None, :]) / width)  # hat functions
    return B


def profile(s: Spectrum1D, library: Library | list[Compound], linewidth_hz: float | None = None,
            ppm_range: tuple[float, float] = (0.5, 9.5),
            exclude: list[tuple[float, float]] | None = ((4.65, 4.95),),
            n_iter: int = 3, tol_scale: float = 1.0, baseline_knots: int = 40,
            eliminate: bool = True, min_support: float = 0.5, min_unique: float = 0.2,
            reference: dict | None = None, shift_penalty: float = 0.3,
            max_candidates: int = 400, mode: str = "stepwise",
            min_visible_clusters: int = 2, prior: dict | None = None) -> ProfilingResult:
    """Fit library compounds to a processed, referenced 1D spectrum.

    ``reference`` e.g. ``{"ppm": 0.0, "nH": 9, "conc_mM": 0.5, "window": 0.05}``
    (DSS / TSP) converts amplitudes into mM. ``prior`` maps compound id ->
    prior evidence in [0, 1] (e.g. peak-matching confidence); the greedy
    selection ranks candidates by explained signal x prior^2.
    """
    comps = list(library)[:max_candidates]
    if s.domain != "freq":
        raise ValueError("profile a processed (frequency-domain) spectrum")
    field_mhz = s.sf
    if linewidth_hz is None:
        linewidth_hz = estimate_linewidth(s)
    fw_ppm = linewidth_hz / field_mhz
    m = s.region_mask(*ppm_range)
    for lo, hi in (exclude or []):
        m &= ~s.region_mask(lo, hi)
    full_ppm = s.ppm
    y_full = np.real(s.data).astype(float)
    # operate on the contiguous span; masked points get zero weight
    idx = np.where(m)[0]
    a0, a1 = idx[0], idx[-1] + 1
    ppm = full_ppm[a0:a1]
    y = y_full[a0:a1]
    wmask = m[a0:a1]
    n = y.size
    step = abs(ppm[1] - ppm[0])
    noise = estimate_noise(s)
    # scale for numerical stability
    scale = np.max(np.abs(y[wmask])) or 1.0
    ys = y / scale

    bases: list[list[_ClusterBasis]] = []
    for c in comps:
        cbs = []
        for cl in c.visible_clusters(ppm_range=ppm_range):
            if exclude and any(min(a, b) <= cl.ppm <= max(a, b) for a, b in exclude):
                continue
            cb = _ClusterBasis(cl, ppm, field_mhz, fw_ppm, step)
            cb.max_shift = int(np.ceil(cl.tol * tol_scale / step))
            if cb.i1 > cb.i0:
                cbs.append(cb)
        bases.append(cbs)
    B = _baseline_basis(n, baseline_knots)
    active = [i for i, cb in enumerate(bases) if cb]
    amps = np.zeros(len(comps))
    bcoef = np.zeros(B.shape[1])

    def build(cols_idx):
        rows, cols, vals = [], [], []
        for j, ci in enumerate(cols_idx):
            for cb in bases[ci]:
                r, v = cb.column(n)
                rows.append(r)
                cols.append(np.full(r.size, j))
                vals.append(v)
        if rows:
            A = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(n, len(cols_idx)))
        else:
            A = sparse.csc_matrix((n, 0))
        return A

    def solve(cols_idx):
        A = build(cols_idx)
        W = sparse.diags(wmask.astype(float))
        M = sparse.hstack([A, sparse.csc_matrix(B)]).tocsc()
        lb = np.concatenate([np.zeros(A.shape[1]), np.full(B.shape[1], -np.inf)])
        ub = np.full(M.shape[1], np.inf)
        res = lsq_linear(W @ M, wmask * ys, bounds=(lb, ub), method="trf", lsmr_tol="auto",
                         max_iter=200)
        coef = res.x
        return A, coef[: A.shape[1]], coef[A.shape[1]:]

    def residual_for(A, a, b):
        return ys - A @ a - B @ b

    # initial shifts against the raw spectrum
    for ci in active:
        for cb in bases[ci]:
            cb.best_shift(ys, shift_penalty)
    cols = list(active)
    if mode == "stepwise":
        pri = None
        if prior:
            pri = {i: float(prior.get(c.id, prior.get(c.name, 0.3))) for i, c in enumerate(comps)}
        cols = _stepwise_select(bases, active, ys, wmask, noise / scale, shift_penalty,
                                min_visible=min_visible_clusters, prior=pri)
    for it in range(max(n_iter, 1)):
        A, a, b = solve(cols)
        r = residual_for(A, a, b)
        for j, ci in enumerate(cols):
            for cb in bases[ci]:
                rr, vv = cb.column(n)
                own = np.zeros(n)
                own[rr] = vv * a[j]
                cb.best_shift(r + own, shift_penalty)
    A, a, b = solve(cols)

    def metrics(A, a, b, cols):
        base = B @ b
        model_c = A @ a
        model = model_c + base
        out = {}
        yb = ys - base
        for j, ci in enumerate(cols):
            if a[j] <= 0:
                continue
            col = A[:, j].toarray().ravel() * a[j]
            thr = 0.05 * col.max()
            R = (col > thr) & wmask
            if not R.any():
                continue
            explained = float(np.sum(np.minimum(col[R], np.clip(yb[R], 0, None))) / np.sum(col[R]))
            ss_res = np.sum((yb[R] - model_c[R]) ** 2)
            ss_tot = np.sum(yb[R] ** 2) + 1e-30
            r2 = float(max(-1.0, 1 - ss_res / ss_tot))
            # cluster support: predicted cluster maximum must be backed by data
            sup, n_cl = 0, 0
            shifts = {}
            for k, cb in enumerate(bases[ci]):
                rr, vv = cb.column(n)
                if rr.size == 0:
                    continue
                n_cl += 1
                pk = rr[np.argmax(vv)]
                pred = vv.max() * a[j]
                if yb[pk] >= 0.6 * pred - 3 * noise / scale:
                    sup += 1
                shifts[k] = cb.shift_pts * -step  # +pts = towards lower ppm
            support = sup / n_cl if n_cl else 0.0
            # unique evidence: clusters where this compound dominates the model
            nh_u, nh_t, n_u = 0.0, 0.0, 0
            for cb in bases[ci]:
                rr, vv = cb.column(n)
                if rr.size == 0:
                    continue
                pk = rr[np.argmax(vv)]
                nh_t += cb.cl.nH
                if vv.max() * a[j] >= 0.5 * max(model_c[pk], 1e-30):
                    nh_u += cb.cl.nH
                    n_u += 1
            unique = nh_u / nh_t if nh_t else 0.0
            share = float(min(1.0, np.sum(col[R]) / (np.sum(np.clip(model_c[R], 1e-30, None)))))
            snr_c = float(col.max() * scale / (noise + 1e-30))
            shift_frac = np.mean([abs(v) / max(bases[ci][k].cl.tol * tol_scale, 1e-9)
                                  for k, v in shifts.items()]) if shifts else 1.0
            out[ci] = dict(explained=explained, local_r2=r2, cluster_support=support,
                           unique=unique, n_unique=n_u,
                           n_clusters=n_cl, share=share, snr=snr_c,
                           shift_score=float(np.exp(-2 * shift_frac ** 2)), curve=col, shifts=shifts)
        return out, model

    met, model = metrics(A, a, b, cols)
    if eliminate:
        for _ in range(3):
            keep = [ci for j, ci in enumerate(cols) if a[j] > 0 and ci in met
                    and met[ci]["cluster_support"] >= min_support and met[ci]["explained"] >= 0.5
                    and met[ci]["n_unique"] >= 1 and met[ci]["unique"] >= min_unique]
            if len(keep) == len([j for j in range(len(cols)) if a[j] > 0]):
                break
            cols = keep
            if not cols:
                break
            A, a, b = solve(cols)
            met, model = metrics(A, a, b, cols)
    # reference / concentration
    ref_area_per_h = None
    if reference:
        rp, rw = reference.get("ppm", 0.0), reference.get("window", 0.05)
        rm = s.region_mask(rp - rw, rp + rw)
        if rm.any():
            yr = y_full[rm]
            # local linear baseline under the reference peak
            edge = np.r_[yr[:5], yr[-5:]].mean()
            if (yr.max() - edge) > 10 * noise:
                ref_area = float(np.sum(yr - edge) * abs(s.ppm[1] - s.ppm[0]))
                ref_area_per_h = ref_area / reference.get("nH", 9)
    rows = []
    comps_curves, shifts_out = {}, {}
    for j, ci in enumerate(cols):
        if a[j] <= 0 or ci not in met:
            continue
        c = comps[ci]
        mt = met[ci]
        amp = a[j] * scale  # area per proton (intensity x ppm)
        conf = (0.35 * mt["cluster_support"] + 0.25 * mt["explained"]
                + 0.15 * min(1.0, mt["snr"] / 20.0) + 0.15 * mt["shift_score"]
                + 0.10 * max(0.0, mt["local_r2"]))
        info = information_content([cb.cl for cb in bases[ci]])
        conf *= (1.0 - 0.55 ** info) * (0.4 + 0.6 * mt["unique"])
        row = {"compound_id": c.id, "compound": c.name, "ecoli": c.ecoli,
               "amplitude_per_H": amp, "snr": round(mt["snr"], 2),
               "cluster_support": round(mt["cluster_support"], 3), "n_clusters": mt["n_clusters"],
               "explained": round(mt["explained"], 3), "local_r2": round(mt["local_r2"], 3),
               "signal_share": round(mt["share"], 3), "shift_score": round(mt["shift_score"], 3),
               "information": round(info, 2), "unique_evidence": round(mt["unique"], 3),
               "confidence": round(float(conf), 4)}
        if ref_area_per_h:
            row["conc_mM"] = amp / ref_area_per_h * reference.get("conc_mM", 1.0)
        rows.append(row)
        comps_curves[c.id] = mt["curve"] * scale
        shifts_out[c.id] = mt["shifts"]
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("confidence", ascending=False).reset_index(drop=True)
    return ProfilingResult(table=table, ppm=ppm, data=y, model=model * scale, baseline=(B @ b) * scale,
                           components=comps_curves, shifts=shifts_out,
                           params={"linewidth_hz": linewidth_hz, "field_mhz": field_mhz,
                                   "noise_sd": noise, "n_candidates": len(active),
                                   "reference_area_per_H": ref_area_per_h})


def select_candidates(peaks: pd.DataFrame, library: Library, field_mhz: float,
                      min_coverage: float = 0.5, top: int = 150, ecoli_only: bool = False,
                      always: list[str] | None = None) -> Library:
    """Pre-select candidates by peak matching (fast) before full profiling."""
    from .peak_matching import match_peaks

    lib = library.filter(ecoli_only=ecoli_only)
    mm = match_peaks(peaks, lib, field_mhz, min_coverage=min_coverage)
    ids = list(mm["compound_id"].head(top)) if not mm.empty else []
    for a in always or []:
        for c in library.search(a)[:1]:
            if c.id not in ids:
                ids.append(c.id)
    return Library([library[i] for i in ids], library.meta)
