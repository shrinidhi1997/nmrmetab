"""Simulate reference spectra from library compounds on any ppm axis/field."""
from __future__ import annotations

import numpy as np

from .model import Cluster, Compound


def lorentz_ppm(ppm: np.ndarray, centre: float, fwhm_ppm: float) -> np.ndarray:
    g = fwhm_ppm / 2.0
    return (g / np.pi) / ((ppm - centre) ** 2 + g ** 2)


def cluster_spectrum(ppm: np.ndarray, cl: Cluster, field_mhz: float, linewidth_hz: float = 1.0,
                     shift: float = 0.0, gauss_frac: float = 0.0) -> np.ndarray:
    """Area-normalised multiplet (area = nH in ppm units)."""
    fw = linewidth_hz / field_mhz
    y = np.zeros_like(ppm, dtype=float)
    span = 40 * fw + 0.05
    for off_hz, rel in cl.lines:
        c = cl.ppm + shift + off_hz / field_mhz
        m = np.abs(ppm - c) < span
        if not m.any():
            continue
        if gauss_frac > 0:
            s = fw / 2.3548
            g = np.exp(-0.5 * ((ppm[m] - c) / s) ** 2) / (s * np.sqrt(2 * np.pi))
            y[m] += rel * ((1 - gauss_frac) * lorentz_ppm(ppm[m], c, fw) + gauss_frac * g)
        else:
            y[m] += rel * lorentz_ppm(ppm[m], c, fw)
    return y * cl.nH


def compound_spectrum(ppm: np.ndarray, comp: Compound, field_mhz: float = 600.0,
                      linewidth_hz: float = 1.0, concentration: float = 1.0,
                      shifts: dict[int, float] | None = None, include_exchangeable: bool = False,
                      gauss_frac: float = 0.0) -> np.ndarray:
    """Sum of cluster multiplets; with ``concentration=1`` each proton has area 1."""
    y = np.zeros_like(ppm, dtype=float)
    for i, cl in enumerate(comp.clusters):
        if cl.exch and not include_exchangeable:
            continue
        y += cluster_spectrum(ppm, cl, field_mhz, linewidth_hz, (shifts or {}).get(i, 0.0), gauss_frac)
    return y * concentration


def mixture_spectrum(ppm, compounds: list[Compound], concentrations: list[float],
                     field_mhz: float = 600.0, linewidth_hz: float = 1.0, noise_sd: float = 0.0,
                     reference_conc: float | None = None, seed: int | None = 0) -> np.ndarray:
    """Synthetic mixture (useful for testing and method validation).

    ``reference_conc`` adds a DSS singlet (9 protons) at 0 ppm.
    """
    y = np.zeros_like(ppm, dtype=float)
    for c, conc in zip(compounds, concentrations):
        y += compound_spectrum(ppm, c, field_mhz, linewidth_hz, conc)
    if reference_conc:
        dss = Cluster(ppm=0.0, nH=9.0)
        y += reference_conc * cluster_spectrum(ppm, dss, field_mhz, linewidth_hz)
    if noise_sd:
        rng = np.random.default_rng(seed)
        y += rng.normal(0, noise_sd, y.shape)
    return y
