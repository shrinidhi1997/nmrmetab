import numpy as np
import pytest

from nmrmetab.core import processing as P
from nmrmetab.core.baseline import BASELINE_METHODS, correct_baseline, estimate_baseline
from nmrmetab.core.peaks import multiplet_table, pick_peaks
from nmrmetab.core.pipeline import PipelineConfig, ProcessingConfig, process_spectrum

from conftest import synthetic_fid


@pytest.mark.parametrize("method", ["none", "exponential", "gaussian", "sine", "sine_squared",
                                    "cosine", "traf"])
def test_apodization_windows(method):
    w = P.apodization_window(1024, 10000, method, lb=1.0 if method != "gaussian" else -1.0)
    assert w.shape == (1024,)
    assert np.all(np.isfinite(w))


def test_exponential_window_value():
    w = P.apodization_window(1000, 1000, "exponential", lb=1.0)
    assert w[0] == pytest.approx(1.0)
    assert w[100] == pytest.approx(np.exp(-np.pi * 0.1))


def test_zero_fill_power_of_two(fid):
    z = P.zero_fill(fid, factor=2)
    assert z.size == 32768
    assert np.allclose(z.data[: fid.size], fid.data)


def test_ft_peak_positions(freq_spectrum):
    s = P.to_real(freq_spectrum)
    pk = pick_peaks(s, threshold=20, prominence_snr=5)
    for target in (0.0, 1.33, 1.34, 3.0, 7.5):
        assert np.min(np.abs(pk["ppm"] - target)) < 0.002, target
    # axis is descending
    assert s.ppm[0] > s.ppm[-1]


def test_errors_on_wrong_domain(freq_spectrum, fid):
    with pytest.raises(ValueError):
        P.apodize(freq_spectrum)
    with pytest.raises(ValueError):
        P.phase(fid, 10)


@pytest.mark.parametrize("p0,p1", [(35.0, 0.0), (-120.0, 15.0), (80.0, -25.0)])
@pytest.mark.parametrize("method", ["peaks", "acme"])
def test_autophase_recovers_phase(p0, p1, method):
    lines = [(0.0, 1.0), (1.33, 0.8), (1.34, 0.8), (3.0, 0.5), (5.6, 0.4), (7.5, 0.3), (9.4, 0.3)]
    f = synthetic_fid(lines)
    good = P.fourier_transform(P.zero_fill(P.apodize(f, "exponential", lb=0.5), factor=2))
    fixed = P.autophase(P.phase(good, p0, p1), method, exclude=None)
    # residual phase error at every line must be small
    for ppm, _ in lines:
        i = fixed.index_of(ppm)
        i = i - 3 + int(np.argmax(np.abs(fixed.data[i - 3:i + 4])))
        err = np.degrees(np.angle(fixed.data[i] / good.data[i]))
        assert abs(err) < 10, (ppm, err)


def test_phase_roundtrip(freq_spectrum):
    a = P.phase(P.phase(freq_spectrum, 30, 10), -30, -10)
    assert np.allclose(a.data, freq_spectrum.data)


def test_reference_dss(freq_spectrum):
    s = freq_spectrum.copy()
    s.ppm = s.ppm + 0.07  # mis-referenced
    r = P.reference(s, "DSS")
    assert P.find_reference_peak(r, 0.0, 0.1) == pytest.approx(0.0, abs=5e-4)


def test_reference_requires_signal(freq_spectrum):
    s = P.crop(freq_spectrum, 0.5, 9.0)
    s.ppm = s.ppm - 0.6  # shift so the window holds only baseline/noise
    with pytest.raises(ValueError):
        P.reference(P.to_real(s), target_ppm=5.0, window=0.05)


def test_doublet_reference():
    f = synthetic_fid([(1.478 - 3.6 / 600, 1), (1.478 + 3.6 / 600, 1)])
    s = P.to_real(P.fourier_transform(P.zero_fill(f)))
    s.ppm = s.ppm + 0.03
    r = P.reference(s, "alanine")
    assert P.find_reference_peak(r, 1.478, 0.05, "doublet") == pytest.approx(1.478, abs=1e-3)


@pytest.mark.parametrize("method", [m for m in BASELINE_METHODS if m != "none"])
def test_baseline_methods_remove_curvature(freq_spectrum, method):
    s = P.to_real(freq_spectrum)
    x = np.linspace(-1, 1, s.size)
    rolled = s.copy()
    amp = np.max(s.data) * 0.05
    rolled.data = s.data + amp * (0.5 + x + 0.8 * x ** 2)
    c = correct_baseline(rolled, method)
    quiet = s.region_mask(4.5, 6.5)
    err = np.median(np.abs(c.data[quiet]))
    assert err < 0.25 * amp, (method, err / amp)


def test_baseline_unknown():
    with pytest.raises(ValueError):
        estimate_baseline(np.zeros(10), "nope")


def test_solvent_filter_suppresses_water():
    f = synthetic_fid([(4.7, 50.0), (3.0, 0.5), (1.0, 0.5)])
    base = P.to_real(P.fourier_transform(P.zero_fill(f)))
    sup = P.to_real(P.fourier_transform(P.zero_fill(P.suppress_solvent(f, 4.7, 30))))
    w = base.region_mask(4.65, 4.75)
    assert sup.data[w].max() < 0.1 * base.data[w].max()
    m = base.region_mask(2.95, 3.05)
    assert sup.data[m].max() == pytest.approx(base.data[m].max(), rel=0.1)


def test_noise_and_linewidth(freq_spectrum):
    s = P.to_real(freq_spectrum)
    assert P.estimate_noise(s) > 0
    lw = P.line_width_hz(s, 3.0)
    assert 0.8 < lw < 1.6  # synthetic lines have 1 Hz width


def test_pipeline_config_roundtrip(tmp_path):
    cfg = PipelineConfig()
    cfg.processing.lb_hz = 0.7
    p = tmp_path / "cfg.json"
    cfg.to_json(p)
    back = PipelineConfig.from_json(p)
    assert back.processing.lb_hz == 0.7
    assert back.dataset.binning == cfg.dataset.binning


def test_process_spectrum_chain(fid):
    s = process_spectrum(fid, ProcessingConfig(phase_mode="auto", reference_compound="DSS"))
    assert s.domain == "freq" and not np.iscomplexobj(s.data)
    steps = [h[0] for h in s.history]
    for step in ("apodize", "zero_fill", "fourier_transform", "autophase", "baseline", "reference"):
        assert step in steps


def test_multiplets(fid):
    s = P.to_real(P.fourier_transform(P.zero_fill(P.apodize(fid, "exponential", lb=1.0))))
    pk = pick_peaks(s, threshold=20)
    mt = multiplet_table(pk, sf=600)
    assert (mt["n_lines"] == 2).any()  # 1.33/1.34 pair -> doublet-like cluster
