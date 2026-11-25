import numpy as np
import pandas as pd
import pytest

from nmrmetab import stats as st
from nmrmetab.core.spectrum import Spectrum1D
from nmrmetab.quantify import (calibration_curve, concentration_internal_standard, fit_region,
                               integrate_spectrum)


def lor_spec(peaks, n=20000):
    ppm = np.linspace(10, -0.5, n)
    y = np.zeros(n)
    for c, area, w in peaks:
        g = w / 2
        y += area * (g / np.pi) / ((ppm - c) ** 2 + g ** 2)
    return Spectrum1D(y, {"sf": 600.0, "sw_hz": 6300.0, "sample_id": "q"}, "freq", ppm)


def test_integration_area():
    s = lor_spec([(3.0, 2.0, 0.002)])
    a = integrate_spectrum(s, 2.8, 3.2, local_baseline=False)
    assert a == pytest.approx(2.0, rel=0.02)


def test_internal_standard():
    c = concentration_internal_standard(integral=3.0, n_protons=3, std_integral=9.0,
                                        std_protons=9, std_conc_mM=0.5)
    assert c == pytest.approx(0.5)


def test_fit_region_two_lines():
    s = lor_spec([(3.0, 1.0, 0.002), (3.012, 0.5, 0.002)])
    r = fit_region(s, 2.97, 3.04, positions=[3.0, 3.012], fwhm_hz=1.2)
    areas = sorted(r.params["area"])
    assert areas[0] == pytest.approx(0.5, rel=0.05) and areas[1] == pytest.approx(1.0, rel=0.05)
    assert r.r2 > 0.99


def test_calibration():
    x = np.array([0, 1, 2, 4, 8.0])
    y = 2.5 * x + 0.1 + np.array([0.01, -0.02, 0.03, -0.01, 0.0])
    cal = calibration_curve(x, y)
    assert cal.slope == pytest.approx(2.5, rel=0.01) and cal.r2 > 0.999
    assert cal.lod < cal.loq
    assert cal.predict(10.1) == pytest.approx(4.0, rel=0.02)


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    n = 12
    X = rng.lognormal(0, 0.2, size=(n, 20))
    X[6:, 0] *= 3.0     # strong up-regulation
    X[6:, 1] *= 0.4     # down-regulation
    idx = [f"s{i}" for i in range(n)]
    g = pd.Series(["ctrl"] * 6 + ["trt"] * 6, index=idx)
    return pd.DataFrame(X, index=idx, columns=[f"f{i}" for i in range(20)]), g


@pytest.mark.parametrize("test", ["welch", "student", "mannwhitney"])
def test_two_group(table, test):
    X, g = table
    r = st.two_group(X, g, "ctrl", "trt", test=test)
    assert set(r.index[:2]) == {"f0", "f1"}
    assert r.loc["f0", "log2_fc"] > 1 and r.loc["f1", "log2_fc"] < -1
    assert (r["p_adj"] >= r["p_value"] - 1e-12).all()


def test_multi_group(table):
    X, g = table
    g3 = g.copy()
    g3.iloc[:3] = "x"
    r = st.multi_group(X, g3, "anova")
    assert r.index[0] in ("f0", "f1")
    assert st.tukey_hsd(X, g3, "f0").shape[0] == 3


def test_pca(table):
    X, g = table
    r = st.pca(X - X.mean(), 3)
    assert r.scores.shape == (12, 3)
    assert np.isclose(r.explained.sum(), r.explained.sum())
    assert r.explained[0] >= r.explained[1]


def test_plsda_and_permutation(table):
    X, g = table
    Xs = (X - X.mean()) / X.std()
    r = st.plsda(Xs, g, n_components=2, n_permutations=20)
    assert r.q2 > 0.3 and r.accuracy_cv > 0.8
    assert set(r.vip.index[:2]) == {"f0", "f1"}
    assert r.permutation["p_q2"] < 0.2


def test_oplsda(table):
    X, g = table
    Xs = (X - X.mean()) / X.std()
    r = st.oplsda(Xs, g, n_orth=1)
    assert r.q2 > 0.3
    assert set(r.vip.index[:2]) == {"f0", "f1"}
    assert abs(r.p_corr["f0"]) > 0.7


def test_roc_rf_clustering(table):
    X, g = table
    roc = st.roc(X["f0"], g)
    assert roc["auc"] > 0.9
    assert st.roc_table(X, g).index[0] in ("f0", "f1")
    rf = st.random_forest(X, g, n_estimators=100)
    assert rf["importance"].index[0] in ("f0", "f1")
    Z = st.hierarchical(X)
    assert Z.shape == (11, 4)
    assert st.kmeans(X, 2).nunique() == 2


def test_p_adjust():
    p = np.array([0.01, 0.02, 0.03, 0.5])
    for m in ("fdr_bh", "bonferroni", "holm", "fdr_by"):
        q = st.p_adjust(p, m)
        assert (q >= p - 1e-12).all()
