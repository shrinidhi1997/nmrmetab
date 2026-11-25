import numpy as np
import pandas as pd
import pytest

from nmrmetab.core.alignment import align
from nmrmetab.core.binning import bin_spectra
from nmrmetab.core.dataset import Dataset
from nmrmetab.core.normalization import normalize, scale, transform
from nmrmetab.core.spectrum import Spectrum1D


def lor(x, c, w=0.002):
    return (w / 2) ** 2 / ((x - c) ** 2 + (w / 2) ** 2)


def make_ds(n=6, shift_sd=0.004, dilution=None, seed=0, shift_dss=False):
    rng = np.random.default_rng(seed)
    ppm = np.linspace(10, -0.5, 8000)
    spectra = []
    for i in range(n):
        d = rng.normal(0, shift_sd)
        f = dilution[i] if dilution is not None else 1.0
        y = f * (lor(ppm, 1.33 + d) + 0.5 * lor(ppm, 3.03 + d) + 0.8 * lor(ppm, 7.2 + d)
                 + lor(ppm, 0.0 + (d if shift_dss else 0.0)))
        spectra.append(Spectrum1D(y, {"sample_id": f"s{i}", "sf": 600, "sw_hz": 6300}, "freq", ppm))
    meta = pd.DataFrame({"group": ["a"] * (n // 2) + ["b"] * (n - n // 2)},
                        index=[f"s{i}" for i in range(n)])
    return Dataset.from_spectra(spectra, meta=meta)


def test_from_spectra_common_axis():
    ds = make_ds()
    assert ds.X.shape[0] == 6 and ds.X.shape[1] == ds.ppm.size
    assert list(ds.groups()) == ["a"] * 3 + ["b"] * 3


@pytest.mark.parametrize("method", ["icoshift", "global"])
def test_alignment_reduces_spread(method):
    ds = make_ds(shift_sd=0.006, shift_dss=(method == "global"))
    m = ds.region_mask(1.25, 1.42)

    def spread(X):
        return np.std([ds.ppm[m][np.argmax(r[m])] for r in X])

    out = align(ds, method, max_shift_ppm=0.03)
    assert spread(out.X) < 0.3 * spread(ds.X)


def test_peak_alignment():
    ds = make_ds(shift_sd=0.006)
    out = align(ds, "peak", reference_region=(1.25, 1.42), max_shift_ppm=0.03)
    m = ds.region_mask(1.25, 1.42)
    pos = [out.ppm[m][np.argmax(r[m])] for r in out.X]
    assert np.ptp(pos) < 2 * abs(ds.ppm[1] - ds.ppm[0]) + 1e-9


@pytest.mark.parametrize("method", ["uniform", "intelligent", "optimized", "peaks"])
def test_binning_preserves_area(method):
    ds = make_ds()
    table, bins = bin_spectra(ds, method, width=0.04)
    total = ds.X.sum(axis=1) * abs(ds.ppm[1] - ds.ppm[0])
    assert np.allclose(table.sum(axis=1).values, total, rtol=0.02)
    assert len(bins) == table.shape[1]


def test_custom_bins():
    ds = make_ds()
    t, b = bin_spectra(ds, "custom", regions=[(1.2, 1.45, "lactate"), (2.95, 3.1, "creatine")])
    assert list(t.columns) == ["lactate", "creatine"]
    assert (t["lactate"] > t["creatine"]).all()


def test_exclusion():
    ds = make_ds()
    ex = ds.exclude({"dss": (-0.5, 0.5)})
    assert np.all(ex.X[:, ds.region_mask(-0.5, 0.5)] == 0)
    dr = ds.exclude({"dss": (-0.5, 0.5)}, mode="drop")
    assert dr.ppm.min() > 0.5


def test_pqn_recovers_dilution():
    dil = np.array([1, 2, 0.5, 1.5, 1, 3.0])
    ds = make_ds(shift_sd=0, dilution=dil)
    Xn, f = normalize(ds.X, "pqn", return_factors=True)
    ratio = f / f[0]
    assert np.allclose(ratio, dil / dil[0], rtol=0.02)


@pytest.mark.parametrize("method", ["total", "vector", "max", "median", "quantile", "none"])
def test_normalize_methods(method):
    ds = make_ds(dilution=np.array([1, 2, 1, 2, 1, 2.0]), shift_sd=0)
    out = normalize(pd.DataFrame(ds.X), method)
    assert out.shape == ds.X.shape


def test_reference_normalization():
    ds = make_ds(dilution=np.array([1, 2, 1, 2, 1, 2.0]), shift_sd=0)
    out = normalize(ds.X, "reference", ppm=ds.ppm, reference_region=(-0.05, 0.05))
    assert np.allclose(out.max(axis=1), out.max(axis=1)[0], rtol=1e-6)


@pytest.mark.parametrize("method", ["mean", "auto", "pareto", "range", "vast", "level", "none"])
def test_scaling(method):
    X = pd.DataFrame(np.random.default_rng(0).lognormal(size=(10, 5)))
    out = scale(X, method)
    if method in ("mean", "auto", "pareto"):
        assert np.allclose(out.mean().values, 0, atol=1e-9)
    if method == "auto":
        assert np.allclose(out.std(ddof=1).values, 1)


@pytest.mark.parametrize("method", ["log", "log2", "log10", "glog", "sqrt", "cbrt", "none"])
def test_transforms(method):
    X = pd.DataFrame(np.abs(np.random.default_rng(1).normal(size=(5, 4))))
    assert np.isfinite(transform(X, method).values).all()
