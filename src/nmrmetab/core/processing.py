"""1D processing: apodization, zero-filling, Fourier transform, phasing,
referencing, region utilities and noise/SNR estimation.

All functions take a :class:`Spectrum1D` and return a new one (inputs are
never modified), logging the step to ``history``.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

from .spectrum import Spectrum1D

APODIZATIONS = ("none", "exponential", "gaussian", "sine", "sine_squared", "traf", "cosine")
AUTOPHASE_METHODS = ("peaks", "peaks_acme", "acme", "entropy_minneg", "max_real", "peak_minima")


# ----------------------------------------------------------------------- apodization
def apodization_window(n: int, sw_hz: float, method: str = "exponential", lb: float = 0.3,
                       gb: float = 0.1, off: float = 0.5, end: float = 1.0,
                       power: float = 1.0) -> np.ndarray:
    """Return a time-domain window of length ``n``.

    * exponential: ``exp(-pi*lb*t)`` (line broadening ``lb`` in Hz)
    * gaussian: Lorentz-to-Gauss (Bruker GM): ``lb`` < 0 narrows, ``gb`` is the
      position of the Gaussian maximum as a fraction of the acquisition time
    * sine / sine_squared / cosine: shifted sine bell (``off`` 0.5 = cosine)
    * traf: Traficante resolution/sensitivity enhancement using ``lb``
    """
    t = np.arange(n) / float(sw_hz)
    aq = n / float(sw_hz)
    method = method.lower()
    if method in ("none", ""):
        return np.ones(n)
    if method in ("exponential", "em", "lb"):
        return np.exp(-np.pi * lb * t)
    if method in ("gaussian", "gm"):
        a = np.pi * lb
        gb = max(gb, 1e-6)
        b = -a / (2.0 * gb * aq)
        return np.exp(-a * t - b * t ** 2)
    if method in ("sine", "sine_squared", "cosine", "sp", "qsine"):
        if method == "cosine":
            off, power = 0.5, 1.0
        if method in ("sine_squared", "qsine"):
            power = 2.0
        k = np.arange(n) / max(n - 1, 1)
        return np.sin(np.pi * off + np.pi * (end - off) * k) ** power
    if method == "traf":
        e = np.exp(-np.pi * abs(lb) * t)
        e2 = np.exp(-np.pi * abs(lb) * (aq - t))
        return e / (e ** 2 + e2 ** 2 + 1e-12)
    raise ValueError(f"unknown apodization {method!r}; choose from {APODIZATIONS}")


def apodize(s: Spectrum1D, method: str = "exponential", **kw) -> Spectrum1D:
    if s.domain != "time":
        raise ValueError("apodization must be applied to a time-domain FID")
    out = s.copy()
    out.data = out.data * apodization_window(s.size, s.sw_hz, method, **kw)
    out.log("apodize", method=method, **kw)
    return out


def zero_fill(s: Spectrum1D, size: int | None = None, factor: int = 2) -> Spectrum1D:
    """Zero-fill to ``size`` points, or to next power of two x ``factor``."""
    if s.domain != "time":
        raise ValueError("zero filling must be applied to a time-domain FID")
    n = s.size
    if size is None:
        size = int(2 ** np.ceil(np.log2(n))) * max(int(factor), 1)
    size = max(size, n)
    out = s.copy()
    out.data = np.concatenate([s.data, np.zeros(size - n, dtype=s.data.dtype)])
    out.log("zero_fill", size=size)
    return out


def fourier_transform(s: Spectrum1D, first_point_scale: float = 0.5,
                      reverse: bool | None = None) -> Spectrum1D:
    """Complex FT with fftshift; output ordered high ppm -> low ppm."""
    if s.domain != "time":
        raise ValueError("already in the frequency domain")
    fid = np.asarray(s.data, dtype=complex).copy()
    fid[0] *= first_point_scale
    spec = np.fft.fftshift(np.fft.fft(fid))
    if reverse is None:
        reverse = True
    if reverse:
        spec = spec[::-1]
    out = Spectrum1D(spec, dict(s.params), "freq", None, list(s.history))
    out.ppm = out.make_ppm_axis()
    out.log("fourier_transform", first_point_scale=first_point_scale, reverse=reverse)
    return out


# --------------------------------------------------------------------------- phasing
def _phase_array(data: np.ndarray, p0: float, p1: float, pivot_frac: float = 0.0) -> np.ndarray:
    n = data.shape[-1]
    frac = np.arange(n) / n - pivot_frac
    # TopSpin convention: positive PHC0/PHC1 rotate clockwise
    return data * np.exp(-1j * np.deg2rad(p0 + p1 * frac))


def phase(s: Spectrum1D, p0: float = 0.0, p1: float = 0.0, pivot_ppm: float | None = None) -> Spectrum1D:
    """Zero- and first-order phase correction (degrees).

    ``pivot_ppm`` is the position where the first-order correction is zero
    (default: left edge of the spectrum, the Bruker convention).
    """
    if s.domain != "freq":
        raise ValueError("phase correction needs a frequency-domain spectrum")
    if not np.iscomplexobj(s.data):
        raise ValueError("spectrum has no imaginary part; cannot re-phase (read the raw FID)")
    pivot_frac = 0.0 if pivot_ppm is None else s.index_of(pivot_ppm) / s.size
    out = s.copy()
    out.data = _phase_array(s.data, p0, p1, pivot_frac)
    out.params["phc0"] = float(s.params.get("phc0", 0.0)) + p0
    out.params["phc1"] = float(s.params.get("phc1", 0.0)) + p1
    out.log("phase", p0=p0, p1=p1, pivot_ppm=pivot_ppm)
    return out


def _phase_frac(data, frac, p0, p1):
    return data * np.exp(-1j * np.deg2rad(p0 + p1 * frac))


def _acme_score(x, data, frac=None, gamma=1000.0):
    if frac is None:
        frac = np.arange(data.size) / data.size
    r = np.real(_phase_frac(data, frac, x[0], x[1]))
    d = np.abs(np.diff(r))
    h = d / (d.sum() + 1e-30)
    h = h[h > 0]
    ent = -np.sum(h * np.log(h))
    neg = r[r < 0]
    pen = gamma * np.sum(neg ** 2) / (np.sum(r ** 2) + 1e-30) * 1e2
    return ent + pen


def _minneg_score(x, data, frac=None):
    if frac is None:
        frac = np.arange(data.size) / data.size
    r = np.real(_phase_frac(data, frac, x[0], x[1]))
    tot = np.sum(np.abs(r)) + 1e-30
    return -np.sum(r) / tot + 4.0 * np.sum(np.abs(r[r < 0])) / tot


def _maxreal_score(x, data, frac=None):
    if frac is None:
        frac = np.arange(data.size) / data.size
    r = np.real(_phase_frac(data, frac, x[0], x[1]))
    return -np.sum(r) / (np.sum(np.abs(data)) + 1e-30)


def _complex_background(data: np.ndarray, window: int) -> np.ndarray:
    """Slowly varying complex background (e.g. the dispersive tail of a huge
    solvent line) by a running median of real and imaginary parts."""
    from scipy.ndimage import median_filter, uniform_filter1d

    window = int(max(window, 5)) | 1
    step = max(window // 15, 1)
    re_ = median_filter(data.real[::step], size=max(window // step, 3) | 1, mode="nearest")
    im_ = median_filter(data.imag[::step], size=max(window // step, 3) | 1, mode="nearest")
    xs = np.arange(0, data.size, step)
    x = np.arange(data.size)
    bg = np.interp(x, xs, re_) + 1j * np.interp(x, xs, im_)
    return uniform_filter1d(bg.real, step) + 1j * uniform_filter1d(bg.imag, step)


def _peak_phases(data: np.ndarray, keep: np.ndarray, n_peaks: int = 40, bg_window: int | None = None):
    """Per-peak phase angles (deg), weights and positions (fraction of size).

    The phase of a Lorentzian line equals the angle of the complex spectrum at
    its centre (where the dispersion part crosses zero), so the estimate is
    insensitive to overlapping neighbours. A running-median complex
    background is removed first so that a huge solvent line (whose dispersive
    tail reaches across the whole spectrum) does not bias the line centres.
    Lines whose neighbourhood touches an excluded region are skipped.
    """
    from scipy.signal import find_peaks, peak_widths

    n = data.size
    d = data - _complex_background(data, bg_window or max(n // 200, 31))
    mag = np.abs(d)
    mag_k = np.where(keep, mag, 0.0)
    noise = 1.4826 * np.median(np.abs(np.diff(mag[keep]))) + 1e-30
    idx, props = find_peaks(mag_k, height=20 * noise, distance=4)
    if idx.size == 0:
        return np.array([]), np.array([]), np.array([])
    order = np.argsort(props["peak_heights"])[::-1][: n_peaks * 4]
    idx = idx[order]
    widths = peak_widths(mag_k, idx, rel_height=0.5)[0]
    phis, wts, fr = [], [], []
    for i, wd in zip(idx, widths):
        wd = max(wd, 1.0)
        a2 = int(20 * wd) + 2
        lo, hi = max(i - a2, 0), min(i + a2 + 1, n)
        if not keep[lo:hi].all() or i <= 0 or i >= n - 1:
            continue
        z = d[i]
        ang = np.angle(z)
        m0, m1, m2 = abs(d[i - 1]), abs(z), abs(d[i + 1])
        den = m0 - 2 * m1 + m2
        dd = float(np.clip(0.5 * (m0 - m2) / den, -0.5, 0.5)) if den != 0 else 0.0
        nb = d[i + 1] if dd > 0 else d[i - 1]
        if abs(z) > 0:
            ang = ang + abs(dd) * np.angle(nb / z)
        phis.append(np.degrees(ang))
        wts.append(abs(z))
        fr.append(i / n)
        if len(phis) >= n_peaks:
            break
    return np.array(phis), np.array(wts), np.array(fr)


def _fit_phase_line(phis, wts, fr, p1_max: float):
    """Circular weighted regression phi = p0 + p1*frac (deg)."""
    ph = np.radians(phis)
    best = (np.inf, 0.0, 0.0)
    for p1 in np.arange(-p1_max, p1_max + 0.5, 1.0):
        res = ph - np.radians(p1) * fr
        p0 = np.angle(np.sum(wts * np.exp(1j * res)))
        cost = np.sum(wts * (1 - np.cos(res - p0)))
        if cost < best[0]:
            best = (cost, float(np.degrees(p0)), float(p1))
    _, p0, p1 = best

    def f(v):
        r = ph - np.radians(v[1]) * fr - np.radians(v[0])
        # weak prior towards p1 = 0 when peaks span only a narrow range
        return np.sum(wts * (1 - np.cos(r))) / np.sum(wts) + 2e-3 * (v[1] / 90.0) ** 2

    res = optimize.minimize(f, [p0, p1], method="Powell",
                            bounds=[(p0 - 30, p0 + 30), (-p1_max - 1e-6, p1_max + 1e-6)])
    p0 = (float(res.x[0]) + 180.0) % 360.0 - 180.0
    return p0, float(res.x[1])


def autophase(s: Spectrum1D, method: str = "peaks", optimize_p1: bool = True,
              exclude: list[tuple[float, float]] | None = ((4.4, 5.2),),
              p1_max: float = 90.0, downsample: int | None = 16384,
              ppm_range: tuple[float, float] | None = (-0.5, 10.5)) -> Spectrum1D:
    """Automatic phase correction.

    Methods: ``acme`` (Chen et al. 2002 entropy minimisation with negative
    penalty), ``entropy_minneg`` (minimise negative area), ``peak_minima``
    (nmrglue), ``max_real`` (maximise real integral).

    Points inside ``exclude`` (residual water) and outside ``ppm_range`` are
    removed before scoring, and the first-order phase is bounded to
    +/- ``p1_max`` degrees (after digital-filter removal it should be small),
    which makes the result robust for spectra with a huge unsuppressed water
    signal.
    """
    if s.domain != "freq":
        raise ValueError("autophase needs a frequency-domain spectrum")
    data = np.asarray(s.data, dtype=complex)
    n = data.size
    frac = np.arange(n) / n
    keep = np.ones(n, bool)
    if s.ppm is not None:
        if ppm_range is not None:
            keep &= s.region_mask(*ppm_range)
        for lo, hi in (exclude or []):
            keep &= ~s.region_mask(lo, hi)
    if keep.sum() < 100:
        keep[:] = True
    work, wfrac = data[keep], frac[keep]
    if downsample and work.size > downsample:
        st = int(np.ceil(work.size / downsample))
        m = (work.size // st) * st
        work = work[:m].reshape(-1, st).sum(axis=1)
        wfrac = wfrac[:m].reshape(-1, st).mean(axis=1)
    method = method.lower()
    refine = method == "peaks_acme"
    if method == "peaks_acme":
        method = "peaks"
    if method == "peaks":
        phis, wts, fr = _peak_phases(data, keep)
        if phis.size >= 3:
            def robust(p1lim):
                a, b = _fit_phase_line(phis, wts, fr, p1lim)
                w2 = wts
                # robust re-weighting: down-weight lines that disagree (overlap, artefacts)
                for _ in range(3):
                    res_ = np.angle(np.exp(1j * np.radians(phis - a - b * fr)))
                    w2 = wts * np.exp(-(np.degrees(res_) / 25.0) ** 2)
                    if np.count_nonzero(w2 > 1e-3 * w2.max()) < 3:
                        break
                    a, b = _fit_phase_line(phis, w2, fr, p1lim)
                res_ = np.angle(np.exp(1j * np.radians(phis - a - b * fr)))
                cost = float(np.sum(wts * (1 - np.cos(res_))) / np.sum(wts))
                return a, b, cost

            p0, p1, c0 = robust(0.0)
            if optimize_p1:
                q0, q1, c1 = robust(p1_max)
                # accept a first-order term only if it clearly explains the line phases better
                if c1 < 0.6 * c0:
                    p0, p1 = q0, q1
        if phis.size >= 3 and refine:
            # local entropy refinement around the peak-based estimate
            res = optimize.minimize(lambda v: _acme_score((v[0], v[1]), work, wfrac), [p0, p1],
                                    method="Powell",
                                    bounds=[(p0 - 15, p0 + 15),
                                            (max(p1 - 15, -p1_max), min(p1 + 15, p1_max))])
            p0, p1 = float(res.x[0]), float(res.x[1])
        if 0 < phis.size < 3:
            p0, p1 = float(np.degrees(np.angle(np.sum(wts * np.exp(1j * np.radians(phis)))))), 0.0
        elif phis.size == 0:
            method = "acme"
    if method == "peaks":
        pass
    elif method == "peak_minima":
        import nmrglue as ng
        _, (p0, p1) = ng.proc_autophase.autops(data, "peak_minima", disp=False, return_phases=True)
        p0, p1 = -p0, -p1  # nmrglue uses the opposite sign convention
    else:
        fn = {"acme": _acme_score, "entropy_minneg": _minneg_score,
              "max_real": _maxreal_score}.get(method)
        if fn is None:
            raise ValueError(f"unknown autophase method {method!r}")
        grid = np.arange(-180, 180, 5.0)
        scores = [fn((g, 0.0), work, wfrac) for g in grid]
        p0 = float(grid[int(np.argmin(scores))])
        r0 = optimize.minimize_scalar(lambda a: fn((a, 0.0), work, wfrac),
                                      bounds=(p0 - 6, p0 + 6), method="bounded")
        p0, p1 = float(r0.x), 0.0
        if optimize_p1:
            res = optimize.minimize(lambda v: fn((v[0], v[1]), work, wfrac), [p0, 0.0],
                                    method="Powell",
                                    bounds=[(p0 - 90, p0 + 90), (-p1_max, p1_max)],
                                    options={"xtol": 1e-3, "ftol": 1e-10})
            p0, p1 = float(res.x[0]), float(res.x[1])
    out = phase(s, float(p0), float(p1))
    if method != "peaks":
        # sign check on baseline-corrected peak windows (robust to water wings)
        ph, wt, _ = _peak_phases(np.asarray(out.data), keep)
        if ph.size and np.sum(wt * np.cos(np.radians(ph))) < 0:
            out = phase(out, 180.0, 0.0)
    out.history = out.history[: len(s.history)] + [
        ("autophase", {"method": method, "p0": out.params["phc0"], "p1": out.params["phc1"]})]
    return out


def suppress_solvent(s: Spectrum1D, ppm: float = 4.7, width_hz: float = 40.0) -> Spectrum1D:
    """Time-domain solvent filter (convolution difference, Marion et al. 1989).

    The FID is frequency-shifted so the solvent sits at 0 Hz, low-pass
    filtered with a Gaussian kernel whose pass band is ~``width_hz``, and the
    filtered (solvent) component is subtracted. Signals farther than
    ~``width_hz`` from the solvent are untouched.
    """
    if s.domain != "time":
        raise ValueError("solvent filtering is applied to the FID")
    car = float(s.params.get("car_ppm", 4.7))
    off_hz = (ppm - car) * s.sf
    t = np.arange(s.size) / s.sw_hz
    rot = np.exp(-2j * np.pi * off_hz * t)
    fid = s.data * rot
    sigma_pts = max(s.sw_hz / (2 * np.pi * max(width_hz, 1.0)), 1.0)
    from scipy.ndimage import gaussian_filter1d
    low = gaussian_filter1d(fid.real, sigma_pts, mode="nearest") +         1j * gaussian_filter1d(fid.imag, sigma_pts, mode="nearest")
    out = s.copy()
    out.data = (fid - low) * np.conj(rot)
    out.log("suppress_solvent", ppm=ppm, width_hz=width_hz)
    return out


def magnitude(s: Spectrum1D) -> Spectrum1D:
    out = s.copy()
    out.data = np.abs(s.data)
    out.log("magnitude")
    return out


def to_real(s: Spectrum1D) -> Spectrum1D:
    out = s.copy()
    out.data = np.real(s.data).astype(float)
    out.log("to_real")
    return out


# ------------------------------------------------------------------------ referencing
REFERENCE_COMPOUNDS = {
    # name: (target ppm, search window half-width, pattern)
    "DSS": (0.0, 0.25, "singlet"),
    "TSP": (0.0, 0.25, "singlet"),
    "TMS": (0.0, 0.25, "singlet"),
    "alanine": (1.478, 0.08, "doublet"),
    "lactate": (1.330, 0.08, "doublet"),
    "glucose": (5.233, 0.08, "doublet"),  # alpha-anomeric H1
    "formate": (8.452, 0.08, "singlet"),
    "creatinine": (3.040, 0.06, "singlet"),
}


def find_reference_peak(s: Spectrum1D, target: float = 0.0, window: float = 0.25,
                        pattern: str = "singlet") -> float:
    """Locate a reference signal near ``target`` ppm and return its position."""
    m = s.region_mask(target - window, target + window)
    if not m.any():
        raise ValueError("reference window outside the spectral range")
    ppm, y = s.ppm[m], np.real(s.data[m])
    if pattern == "doublet":
        from scipy.signal import find_peaks
        idx, props = find_peaks(y, height=np.max(y) * 0.2)
        if len(idx) >= 2:
            top = idx[np.argsort(props["peak_heights"])[-2:]]
            return float(np.mean(ppm[top]))
    i = int(np.argmax(y))
    # parabolic interpolation for sub-point accuracy
    if 0 < i < len(y) - 1:
        a, b, c = y[i - 1], y[i], y[i + 1]
        denom = a - 2 * b + c
        delta = 0.5 * (a - c) / denom if denom != 0 else 0.0
        return float(ppm[i] + delta * (ppm[1] - ppm[0]))
    return float(ppm[i])


def reference(s: Spectrum1D, compound: str | None = "DSS", target_ppm: float | None = None,
              window: float | None = None, observed_ppm: float | None = None,
              min_snr: float | None = 10.0) -> Spectrum1D:
    """Shift the ppm axis so a reference signal sits at its nominal position.

    Either give ``compound`` (one of :data:`REFERENCE_COMPOUNDS`), or a custom
    ``target_ppm`` (+ optional ``window``), or force a shift by giving the
    ``observed_ppm`` of the reference peak directly.
    """
    if s.domain != "freq":
        raise ValueError("reference needs a frequency-domain spectrum")
    pattern = "singlet"
    if compound and target_ppm is None:
        target_ppm, w, pattern = REFERENCE_COMPOUNDS[compound]
        window = window or w
    target_ppm = 0.0 if target_ppm is None else target_ppm
    window = window or 0.2
    if observed_ppm is None:
        observed_ppm = find_reference_peak(s, target_ppm, window, pattern)
        if min_snr:
            m = s.region_mask(observed_ppm - 0.01, observed_ppm + 0.01)
            h = float(np.max(np.real(s.data[m]))) if m.any() else 0.0
            if h < min_snr * estimate_noise(s):
                raise ValueError(f"reference signal ({compound or target_ppm}) not found "
                                 f"(height < {min_snr} x noise)")
    delta = target_ppm - observed_ppm
    out = s.copy()
    out.ppm = s.ppm + delta
    out.params["car_ppm"] = float(s.params.get("car_ppm", 0.0)) + delta
    out.params["reference_shift_ppm"] = float(s.params.get("reference_shift_ppm", 0.0)) + delta
    out.params["reference_compound"] = compound or "custom"
    out.log("reference", compound=compound, target_ppm=target_ppm, observed_ppm=observed_ppm,
            delta_ppm=delta)
    return out


# ------------------------------------------------------------------------- utilities
def reference_topspin(s: Spectrum1D, procno: int = 1) -> Spectrum1D:
    """Apply the referencing stored by TopSpin (procs OFFSET) to a spectrum
    transformed here from the raw FID."""
    from pathlib import Path
    import nmrglue as ng

    f = Path(str(s.params.get("path", ""))) / "pdata" / str(procno) / "procs"
    if not f.exists():
        raise ValueError("no TopSpin procs file to take the referencing from")
    d = ng.bruker.read_jcamp(str(f))
    first_ts = float(d["OFFSET"])
    sw_ppm_ts = float(d["SW_p"]) / float(d["SF"])
    # TopSpin axis: first point = OFFSET, spacing SW_p/SF/SI; ours: ppm[0]
    delta = (first_ts - sw_ppm_ts / 2) - (s.ppm[0] - s.sw_hz / s.sf / 2)
    out = s.copy()
    out.ppm = s.ppm + delta
    out.params["car_ppm"] = float(s.params.get("car_ppm", 0.0)) + delta
    out.params["reference_compound"] = "topspin"
    out.log("reference", compound="topspin", delta_ppm=delta)
    return out


def crop(s: Spectrum1D, lo: float, hi: float) -> Spectrum1D:
    m = s.region_mask(lo, hi)
    out = s.copy()
    out.data, out.ppm = s.data[m], s.ppm[m]
    out.log("crop", lo=lo, hi=hi)
    return out


def estimate_noise(s: Spectrum1D, region: tuple[float, float] | None = None,
                   window_ppm: float = 0.5) -> float:
    """Noise standard deviation.

    If ``region`` is not given the quietest ``window_ppm`` window (lowest
    detrended std) is used -- robust for spectra with signal almost
    everywhere.
    """
    y = np.real(s.data)
    if region is not None and s.ppm is not None:
        seg = y[s.region_mask(*region)]
        if seg.size > 10:
            x = np.arange(seg.size)
            seg = seg - np.polyval(np.polyfit(x, seg, 1), x)
            return float(np.std(seg))
    n = max(int(window_ppm / max(s.ppm_per_point, 1e-9)), 32) if s.ppm is not None else 512
    n = min(n, y.size // 4 or y.size)
    best = np.inf
    for start in range(0, y.size - n, max(n // 2, 1)):
        seg = y[start:start + n]
        x = np.arange(n)
        seg = seg - np.polyval(np.polyfit(x, seg, 1), x)
        sd = float(np.std(seg))
        if 0 < sd < best:
            best = sd
    return best if np.isfinite(best) else float(np.std(y))


def snr(s: Spectrum1D, peak_region: tuple[float, float], noise_region=None) -> float:
    m = s.region_mask(*peak_region)
    return float(np.max(np.real(s.data[m])) / (estimate_noise(s, noise_region) + 1e-30))


def line_width_hz(s: Spectrum1D, center_ppm: float, window: float = 0.05) -> float:
    """Full width at half maximum (Hz) of the peak nearest ``center_ppm``."""
    m = s.region_mask(center_ppm - window, center_ppm + window)
    y = np.real(s.data[m])
    if y.size < 5:
        return float("nan")
    i = int(np.argmax(y))
    half = y[i] / 2.0
    left = i
    while left > 0 and y[left] > half:
        left -= 1
    right = i
    while right < y.size - 1 and y[right] > half:
        right += 1

    def interp(a, b):
        if y[a] == y[b]:
            return float(a)
        return a + (half - y[a]) / (y[b] - y[a]) * (b - a)

    w_pts = interp(right - 1, right) - interp(left, left + 1) if right > left else 0
    return float(abs(w_pts) * s.hz_per_point)


def process_fid(s: Spectrum1D, apod: str = "exponential", lb: float = 0.3, zf_factor: int = 2,
                phase_mode: str = "auto", autophase_method: str = "peaks",
                p0: float = 0.0, p1: float = 0.0, reference_compound: str | None = "DSS",
                baseline_method: str | None = "arpls", baseline_kw: dict | None = None,
                exclude_from_phasing: list | None = None) -> Spectrum1D:
    """Standard 1D chain: apodize -> zero-fill -> FT -> phase -> baseline -> reference."""
    from .baseline import correct_baseline

    x = s
    if x.domain == "time":
        x = apodize(x, apod, lb=lb) if apod != "none" else x
        x = zero_fill(x, factor=zf_factor)
        x = fourier_transform(x)
        if phase_mode == "auto":
            x = autophase(x, autophase_method,
                          exclude=exclude_from_phasing or [(4.4, 5.2)])
        elif phase_mode == "manual":
            x = phase(x, p0, p1)
        elif phase_mode == "magnitude":
            x = magnitude(x)
    elif phase_mode == "manual" and np.iscomplexobj(x.data):
        x = phase(x, p0, p1)
    if reference_compound:
        try:
            x = reference(x, reference_compound)
        except ValueError:
            pass
    x = to_real(x)
    if baseline_method:
        x = correct_baseline(x, baseline_method, **(baseline_kw or {}))
    return x
