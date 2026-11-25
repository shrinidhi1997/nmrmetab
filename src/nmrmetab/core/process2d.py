"""2D processing (HSQC, HMBC, COSY, TOCSY, NOESY, JRES) and 2D peak picking.

The F1 acquisition mode is taken from Bruker ``FnMODE`` (acqu2s):
1 QF (magnitude), 2 QSEQ, 3 TPPI, 4 States, 5 States-TPPI, 6 Echo-Antiecho.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from .processing import apodization_window, _phase_array
from .spectrum import Spectrum2D

FNMODES = {0: "undefined", 1: "QF", 2: "QSEQ", 3: "TPPI", 4: "States", 5: "States-TPPI",
           6: "Echo-Antiecho"}


def _next_pow2(n: int) -> int:
    return int(2 ** np.ceil(np.log2(max(n, 1))))


def _ft_rows(data: np.ndarray, sw: float, apod: str, size: int, apod_kw: dict,
             reverse: bool = True) -> np.ndarray:
    n = data.shape[-1]
    w = apodization_window(n, sw, apod, **apod_kw)
    d = data * w
    d = np.concatenate([d, np.zeros(d.shape[:-1] + (size - n,), dtype=d.dtype)], axis=-1)
    d[..., 0] *= 0.5
    spec = np.fft.fftshift(np.fft.fft(d, axis=-1), axes=-1)
    return spec[..., ::-1] if reverse else spec


def process_2d(s: Spectrum2D, apod_f2: str = "sine_squared", apod_f1: str = "sine_squared",
               off_f2: float = 0.5, off_f1: float = 0.5, size_f2: int | None = None,
               size_f1: int | None = None, p0_f2: float = 0.0, p1_f2: float = 0.0,
               p0_f1: float = 0.0, p1_f1: float = 0.0, fnmode: int | None = None,
               magnitude: bool | None = None, auto_phase_f2: bool = True,
               reverse_f1: bool = True) -> Spectrum2D:
    """Full 2D processing from a Bruker ``ser`` into a real frequency spectrum."""
    if s.domain != "time":
        raise ValueError("already processed")
    f1p, f2p = s.params["f1"], s.params["f2"]
    fn = int(fnmode if fnmode is not None else f1p.get("fnmode", 0))
    exp = s.experiment_type
    if magnitude is None:
        magnitude = fn == 1 or exp in ("COSY", "HMBC") and fn in (0, 1)
    data = np.asarray(s.data, dtype=complex)
    n2 = data.shape[1]
    size_f2 = size_f2 or _next_pow2(n2) * 1
    kw2 = {"off": off_f2} if "sine" in apod_f2 else {"lb": 1.0}
    spec = _ft_rows(data, f2p["sw_hz"], apod_f2, size_f2, kw2)
    if not magnitude:
        if auto_phase_f2 and (p0_f2 == 0 and p1_f2 == 0):
            p0_f2, p1_f2 = _auto_phase_2d_f2(spec, fn)
        spec = _phase_array(spec, p0_f2, p1_f2)
    # build F1 interferogram
    if fn in (4, 5, 6, 2):  # hypercomplex pairs
        a, b = spec[0::2], spec[1::2]
        m = min(len(a), len(b))
        a, b = a[:m], b[:m]
        if fn == 6:  # echo-antiecho -> States
            re_, im_ = a + b, 1j * (a - b)
            f1 = np.real(re_) + 1j * np.real(im_)
        else:
            f1 = np.real(a) + 1j * np.real(b)
        if fn == 5:  # States-TPPI: alternate sign of complex points
            f1 = f1 * ((-1.0) ** np.arange(f1.shape[0]))[:, None]
    elif fn == 3:  # TPPI: real FT along F1
        f1 = np.real(spec).astype(complex)
    else:  # QF / undefined: complex F1
        f1 = spec
    f1 = f1.T  # (f2, t1)
    n1 = f1.shape[1]
    size_f1 = size_f1 or _next_pow2(n1) * 2
    kw1 = {"off": off_f1} if "sine" in apod_f1 else {"lb": 1.0}
    f1_spec = _ft_rows(f1, f1p["sw_hz"], apod_f1, size_f1, kw1, reverse=reverse_f1)
    if fn == 3:
        f1_spec = f1_spec[:, : size_f1 // 2]
    if magnitude:
        out_data = np.abs(f1_spec).T
    else:
        f1_spec = _phase_array(f1_spec, p0_f1, p1_f1)
        out_data = np.real(f1_spec).T
    out = Spectrum2D(out_data, dict(s.params), "freq", history=list(s.history))
    out.params["f1"] = dict(f1p)
    out.params["f2"] = dict(f2p)
    out.make_axes()
    out.log("process_2d", fnmode=FNMODES.get(fn, fn), apod_f2=apod_f2, apod_f1=apod_f1,
            p0_f2=p0_f2, p1_f2=p1_f2, p0_f1=p0_f1, p1_f1=p1_f1, magnitude=magnitude)
    return out


def _auto_phase_2d_f2(spec: np.ndarray, fn: int) -> tuple[float, float]:
    """F2 phase from the first (strongest) increment using the 1D ACME routine."""
    from .processing import _acme_score
    from scipy import optimize

    row = spec[0].copy()
    if row.size > 8192:
        st = row.size // 8192
        row = row[: (row.size // st) * st].reshape(-1, st).sum(axis=1)
    grid = np.arange(-180, 180, 15.0)
    sc = [_acme_score((g, 0.0), row) for g in grid]
    x0 = [grid[int(np.argmin(sc))], 0.0]
    res = optimize.minimize(_acme_score, x0, args=(row,), method="Nelder-Mead")
    p0, p1 = res.x
    if np.sum(np.real(_phase_array(row, p0, p1))) < 0:
        p0 += 180
    return float(p0), float(p1)


def reference_2d(s: Spectrum2D, delta_f2: float = 0.0, delta_f1: float = 0.0) -> Spectrum2D:
    out = s.copy()
    out.ppm_f2 = s.ppm_f2 + delta_f2
    out.ppm_f1 = s.ppm_f1 + delta_f1
    out.log("reference_2d", delta_f2=delta_f2, delta_f1=delta_f1)
    return out


def noise_2d(data: np.ndarray) -> float:
    """Robust noise SD (MAD of the whole matrix, dominated by noise)."""
    d = np.asarray(data, float).ravel()
    if d.size > 2_000_000:
        d = d[:: d.size // 2_000_000 + 1]
    return float(1.4826 * np.median(np.abs(d - np.median(d))))


def pick_peaks_2d(s: Spectrum2D, threshold_snr: float = 8.0, threshold_abs: float | None = None,
                  neighborhood: tuple[int, int] = (5, 5), include_negative: bool = True,
                  region_f2: tuple[float, float] | None = None,
                  region_f1: tuple[float, float] | None = None,
                  max_peaks: int = 5000, mode: str = "real") -> pd.DataFrame:
    """Local-maximum 2D peak picking. Returns f2_ppm, f1_ppm, height, snr, sign.

    ``mode="magnitude"`` picks on the phase-insensitive envelope (Hilbert
    transform along F2), which places peaks at the true centre even when the
    processed spectrum is partly dispersive (+/- lobes); the sign is taken
    from the real part integrated around the peak.
    """
    z = np.asarray(s.real, float)
    noise = noise_2d(z)
    if mode == "magnitude":
        from scipy.signal import hilbert
        env = np.abs(hilbert(z, axis=1))
        env = ndimage.gaussian_filter(env, 0.7)
        nenv = noise_2d(env - np.median(env))
        thr = threshold_abs if threshold_abs is not None else threshold_snr * max(nenv, 1e-30) + np.median(env)
        mx = ndimage.maximum_filter(env, size=neighborhood, mode="nearest")
        pk = np.argwhere((env == mx) & (env > thr))
        local = ndimage.uniform_filter(z, size=(3, 7))
        rows = [(s.ppm_f2[j], s.ppm_f1[i], env[i, j], env[i, j] / (nenv + 1e-30),
                 1 if local[i, j] >= 0 else -1, int(i), int(j)) for i, j in pk]
        df = pd.DataFrame(rows, columns=["f2_ppm", "f1_ppm", "height", "snr", "sign", "i1", "i2"])
        if region_f2:
            df = df[(df.f2_ppm >= min(region_f2)) & (df.f2_ppm <= max(region_f2))]
        if region_f1:
            df = df[(df.f1_ppm >= min(region_f1)) & (df.f1_ppm <= max(region_f1))]
        df = df.sort_values("snr", ascending=False).head(max_peaks).reset_index(drop=True)
        df.attrs["noise_sd"] = nenv
        return df
    thr = threshold_abs if threshold_abs is not None else threshold_snr * noise
    rows = []
    for sign in ((1, -1) if include_negative else (1,)):
        zz = z * sign
        mx = ndimage.maximum_filter(zz, size=neighborhood, mode="nearest")
        pk = np.argwhere((zz == mx) & (zz > thr))
        for i, j in pk:
            rows.append((s.ppm_f2[j], s.ppm_f1[i], z[i, j], abs(z[i, j]) / (noise + 1e-30), sign,
                         int(i), int(j)))
    df = pd.DataFrame(rows, columns=["f2_ppm", "f1_ppm", "height", "snr", "sign", "i1", "i2"])
    if region_f2:
        df = df[(df.f2_ppm >= min(region_f2)) & (df.f2_ppm <= max(region_f2))]
    if region_f1:
        df = df[(df.f1_ppm >= min(region_f1)) & (df.f1_ppm <= max(region_f1))]
    df = df.sort_values("snr", ascending=False).head(max_peaks).reset_index(drop=True)
    df.attrs["noise_sd"] = noise
    return df


def projection(s: Spectrum2D, axis: str = "f2", mode: str = "skyline") -> np.ndarray:
    z = np.asarray(s.real, float)
    ax = 0 if axis == "f2" else 1
    return z.max(axis=ax) if mode == "skyline" else z.sum(axis=ax)


def contour_levels(data: np.ndarray, n: int = 12, start_snr: float = 6.0, factor: float = 1.4,
                   noise: float | None = None) -> np.ndarray:
    noise = noise if noise is not None else noise_2d(data)
    return start_snr * noise * factor ** np.arange(n)
