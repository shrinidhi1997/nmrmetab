"""Quantification.

* :func:`integrate_regions`  integrals of ppm regions (sum / Simpson, optional
  local linear baseline) for every spectrum of a dataset
* :func:`fit_region`         lineshape deconvolution (Lorentz / Gauss / pseudo-Voigt)
* :func:`concentration_internal_standard`  qNMR with DSS/TSP/maleate ...
* :func:`pulcon_factor` / :func:`concentration_pulcon`  external calibration (PULCON / ERETIC-like)
* :func:`calibration_curve`  linear calibration, R2, LOD/LOQ, back-calculation
* :func:`profile_dataset`    targeted profiling of every sample -> concentration table
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats

from ..core.dataset import Dataset
from ..core.peaks import gaussian, lorentzian, pseudo_voigt
from ..core.spectrum import Spectrum1D


# ----------------------------------------------------------------- integration
def integrate_spectrum(s: Spectrum1D, lo: float, hi: float, method: str = "sum",
                       local_baseline: bool = True) -> float:
    m = s.region_mask(lo, hi)
    y = np.real(s.data[m]).astype(float)
    x = s.ppm[m]
    if y.size < 2:
        return 0.0
    if local_baseline:
        k = max(1, min(5, y.size // 10))
        y = y - np.linspace(y[:k].mean(), y[-k:].mean(), y.size)
    if method == "simpson":
        return float(abs(integrate.simpson(y, x=x)))
    return float(np.sum(y) * abs(x[1] - x[0]))


def integrate_regions(ds_or_spectra, regions: list[tuple], method: str = "sum",
                      local_baseline: bool = True) -> pd.DataFrame:
    """``regions``: list of ``(lo, hi[, label])``. Returns samples x regions."""
    labels = [r[2] if len(r) > 2 else f"{r[0]:.3f}-{r[1]:.3f}" for r in regions]
    if isinstance(ds_or_spectra, Dataset):
        ds = ds_or_spectra
        step = abs(ds.ppm[1] - ds.ppm[0])
        vals = []
        for r in regions:
            m = ds.region_mask(r[0], r[1])
            Y = ds.X[:, m]
            if local_baseline and Y.shape[1] > 2:
                k = max(1, min(5, Y.shape[1] // 10))
                base = np.linspace(Y[:, :k].mean(axis=1), Y[:, -k:].mean(axis=1), Y.shape[1]).T
                Y = Y - base
            vals.append(Y.sum(axis=1) * step)
        return pd.DataFrame(np.column_stack(vals), index=ds.meta.index, columns=labels)
    rows = {s.sample_id: [integrate_spectrum(s, r[0], r[1], method, local_baseline) for r in regions]
            for s in ds_or_spectra}
    return pd.DataFrame.from_dict(rows, orient="index", columns=labels)


# ----------------------------------------------------------------- deconvolution
@dataclass
class FitResult:
    params: pd.DataFrame
    x: np.ndarray
    y: np.ndarray
    model: np.ndarray
    components: list
    r2: float


def fit_region(s: Spectrum1D, lo: float, hi: float, n_peaks: int | None = None,
               shape: str = "lorentzian", positions: list[float] | None = None,
               fwhm_hz: float = 1.5, eta: float = 0.5, fit_baseline: bool = True) -> FitResult:
    """Least-squares deconvolution of a region into ``n_peaks`` lines.

    Initial positions from ``positions`` or peak picking. Returns areas
    (ppm x intensity units) per line.
    """
    m = s.region_mask(lo, hi)
    x, y = s.ppm[m], np.real(s.data[m]).astype(float)
    if positions is None:
        from ..core.peaks import pick_peaks
        pk = pick_peaks(s, threshold=5, region=(lo, hi), prominence_snr=2)
        pk = pk.nlargest(n_peaks or len(pk), "height") if not pk.empty else pk
        positions = list(pk["ppm"]) if not pk.empty else [(lo + hi) / 2]
    k = len(positions)
    fw = fwhm_hz / s.sf
    f = {"lorentzian": lorentzian, "gaussian": gaussian}.get(shape)

    def model(p, xx):
        out = np.zeros_like(xx)
        comps = []
        for i in range(k):
            c, w, a = p[3 * i: 3 * i + 3]
            if shape == "voigt":
                ci = pseudo_voigt(xx, c, w, a, eta)
            else:
                ci = f(xx, c, w, a)
            comps.append(ci)
            out += ci
        if fit_baseline:
            out += p[3 * k] + p[3 * k + 1] * (xx - xx.mean())
        return out, comps

    ymax = max(y.max(), 1e-12)
    p0, lb, ub = [], [], []
    for c in positions:
        a0 = ymax * np.pi * fw / 2
        p0 += [c, fw, a0]
        lb += [c - 3 * fw, fw * 0.2, 0]
        ub += [c + 3 * fw, fw * 10, ymax * 100 * fw]
    if fit_baseline:
        p0 += [0.0, 0.0]
        lb += [-ymax, -ymax * 100]
        ub += [ymax, ymax * 100]
    res = optimize.least_squares(lambda p: model(p, x)[0] - y, p0, bounds=(lb, ub))
    mod, comps = model(res.x, x)
    rows = [{"ppm": res.x[3 * i], "fwhm_hz": res.x[3 * i + 1] * s.sf, "area": res.x[3 * i + 2],
             "height": comps[i].max()} for i in range(k)]
    ss = np.sum((y - mod) ** 2)
    r2 = 1 - ss / (np.sum((y - y.mean()) ** 2) + 1e-30)
    return FitResult(pd.DataFrame(rows), x, y, mod, comps, float(r2))


# ----------------------------------------------------------------- qNMR
def concentration_internal_standard(integral: float, n_protons: float, std_integral: float,
                                    std_protons: float = 9.0, std_conc_mM: float = 1.0) -> float:
    """C_x = (I_x / N_x) / (I_std / N_std) * C_std."""
    return float((integral / n_protons) / (std_integral / std_protons) * std_conc_mM)


def pulcon_factor(sample: Spectrum1D, reference: Spectrum1D) -> float:
    """PULCON correction  (NS, RG, 90-degree pulse and temperature) between a
    sample and an external reference spectrum: multiply the sample-to-reference
    integral ratio by this factor."""
    def g(s, k, d=1.0):
        return float(s.params.get(k, d) or d)
    return (g(reference, "ns") / g(sample, "ns")) * (g(reference, "rg") / g(sample, "rg")) * \
        (g(sample, "p1_us") / g(reference, "p1_us")) * (g(sample, "temperature_k", 298) /
                                                        g(reference, "temperature_k", 298))


def concentration_pulcon(integral: float, n_protons: float, ref_integral: float,
                         ref_protons: float, ref_conc_mM: float, factor: float = 1.0) -> float:
    return float((integral / n_protons) / (ref_integral / ref_protons) * ref_conc_mM * factor)


@dataclass
class Calibration:
    slope: float
    intercept: float
    r2: float
    lod: float
    loq: float
    n: int
    stderr: float

    def predict(self, signal):
        return (np.asarray(signal, float) - self.intercept) / self.slope

    def as_dict(self):
        return self.__dict__.copy()


def calibration_curve(conc, signal, weighting: str = "none", through_origin: bool = False) -> Calibration:
    """Linear calibration with ICH-style LOD = 3.3 s/S, LOQ = 10 s/S."""
    x = np.asarray(conc, float)
    y = np.asarray(signal, float)
    w = {"none": np.ones_like(x), "1/x": 1 / np.where(x == 0, 1, x),
         "1/x2": 1 / np.where(x == 0, 1, x) ** 2}[weighting]
    if through_origin:
        slope = np.sum(w * x * y) / np.sum(w * x * x)
        inter = 0.0
    else:
        W = np.sqrt(w)
        A = np.column_stack([x, np.ones_like(x)]) * W[:, None]
        slope, inter = np.linalg.lstsq(A, y * W, rcond=None)[0]
    pred = slope * x + inter
    resid = y - pred
    dof = max(len(x) - (1 if through_origin else 2), 1)
    s = float(np.sqrt(np.sum(resid ** 2) / dof))
    r2 = 1 - np.sum(resid ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-30)
    return Calibration(float(slope), float(inter), float(r2), 3.3 * s / abs(slope),
                       10 * s / abs(slope), len(x), s)


# ----------------------------------------------------------------- batch profiling
def profile_dataset(spectra: list[Spectrum1D], library, reference: dict | None = None,
                    candidates_top: int = 120, ecoli_only: bool = False, progress=None,
                    **profile_kw) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Profile every spectrum; returns (concentrations samples x compounds,
    confidence samples x compounds). Concentrations are mM when ``reference``
    is given, otherwise amplitude per proton (a.u.)."""
    from ..identify import match_peaks, profile
    from ..core.peaks import pick_peaks
    from ..library.model import Library

    lib = library.filter(ecoli_only=ecoli_only, dedupe=True)
    conc, conf = {}, {}
    for i, s in enumerate(spectra):
        if progress:
            progress(i, len(spectra), s.sample_id)
        pk = pick_peaks(s, threshold=8, exclude=[(4.4, 5.2), (-0.3, 0.3)])
        mm = match_peaks(pk, lib, s.sf)
        cand = Library([lib[c] for c in mm["compound_id"].head(candidates_top)]) if not mm.empty else Library()
        res = profile(s, cand, reference=reference, **profile_kw)
        t = res.table
        col = "conc_mM" if "conc_mM" in t else "amplitude_per_H"
        conc[s.sample_id] = dict(zip(t["compound"], t[col])) if not t.empty else {}
        conf[s.sample_id] = dict(zip(t["compound"], t["confidence"])) if not t.empty else {}
    if progress:
        progress(len(spectra), len(spectra), "done")
    return (pd.DataFrame.from_dict(conc, orient="index").fillna(0.0),
            pd.DataFrame.from_dict(conf, orient="index").fillna(0.0))


def lod_from_noise(noise_sd: float, n_protons: float, std_area_per_h: float, std_conc: float,
                   linewidth_ppm: float, k: float = 3.0) -> float:
    """Approximate limit of detection (mM) from spectral noise: a multiplet
    whose height is k x noise."""
    area_min = k * noise_sd * np.pi * linewidth_ppm / 2
    return float(area_min / n_protons / std_area_per_h * std_conc)
