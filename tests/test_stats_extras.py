"""Pre-treatment (imputation, filtering, QC drift / batch correction), ASCA,
PCA diagnostics, power analysis, correlation network, pathway enrichment
(offline sets), GC-MS gap filling / derivative merging and the new plots."""
import numpy as np
import pandas as pd
import pytest

from nmrmetab import gcms, stats as st, viz
from nmrmetab.stats import enrichment as en


def _drift_data(seed=0):
    rng = np.random.default_rng(seed)
    n = 40
    order = np.arange(n)
    qc = order % 4 == 0
    batch = np.where(order < 20, "b1", "b2")
    base = rng.lognormal(3, 0.3, (n, 5))
    base[qc] = np.exp(3) * rng.lognormal(0, 0.03, (qc.sum(), 5))
    drift = 1 + 0.03 * order
    shift = np.where(batch == "b2", 1.6, 1.0)
    X = pd.DataFrame(base * drift[:, None] * shift[:, None], columns=list("abcde"),
                     index=[f"s{i}" for i in range(n)])
    return X, order, qc, batch


def test_impute_methods():
    X = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [0.0, 2.0, 2.0, 2.0], "c": [5, 6, 7, 8.0]})
    assert st.impute(X, "half-min").loc[2, "a"] == 0.5
    assert st.impute(X, "half-min").loc[0, "b"] == 1.0          # zero treated as missing
    assert st.impute(X, "half-min", zero_as_missing=False).loc[0, "b"] == 0.0
    k = st.impute(X, "knn", k=2)
    assert not k.isna().any().any()
    assert 1.0 <= k.loc[2, "a"] <= 4.0
    assert st.impute(X, "median").loc[2, "a"] == 2.0


def test_filter_features_and_qc():
    X, order, qc, batch = _drift_data()
    X["junk"] = np.nan
    X.loc[X.index[:5], "junk"] = 1.0
    f, rep = st.filter_features(X, max_missing=0.5)
    assert "junk" not in f and rep.loc["junk", "removed"] == "missing"
    s = st.qc_summary(X[list("abcde")], qc)
    assert {"qc_rsd", "sample_rsd", "d_ratio"} <= set(s.columns)


def test_drift_and_batch_correction():
    X, order, qc, batch = _drift_data()
    corr, rep = st.drift_correct(X, order, qc, batch)
    assert (rep["qc_rsd_after"] < rep["qc_rsd_before"] / 3).all()
    # batch offset gone: QC medians per batch now agree
    med = corr[qc].groupby(batch[qc]).median()
    assert np.allclose(med.iloc[0], med.iloc[1], rtol=0.1)
    bc = st.batch_correct(X, batch, "median")
    m = bc.groupby(batch).median()
    assert np.allclose(m.iloc[0], m.iloc[1], rtol=1e-3)   # median of an even count: log vs linear


def test_asca_pca_power_network():
    rng = np.random.default_rng(1)
    n = 32
    g = pd.Series(np.repeat(["ctrl", "trt"], n // 2))
    t = pd.Series(np.tile(["t1", "t2"], n // 2))
    X = pd.DataFrame(rng.normal(0, 1, (n, 12)), columns=[f"m{i}" for i in range(12)])
    X.loc[g == "trt", ["m0", "m1", "m2"]] += 2.0
    X["m3"] = X["m0"] * 0.9 + rng.normal(0, 0.2, n)
    r = st.asca(X, pd.DataFrame({"g": g, "t": t}), n_permutations=99)
    eff = r.effects.set_index("effect")
    assert eff.loc["g", "p_value"] < 0.05 and eff.loc["t", "p_value"] > 0.05
    assert abs(eff["SSQ_percent"].sum() - 100) < 1
    d = st.pca_diagnostics(X, 2)
    assert {"hotelling_T2", "Q_residual", "Q_limit", "DModX"} <= set(d.columns)
    assert np.isfinite(d["Q_limit"].iloc[0])
    p = st.power_analysis(X, g, "ctrl", "trt")
    assert p["mean_power"].is_monotonic_increasing
    e = st.correlation_network(X, threshold=0.7)
    assert {"m0", "m3"} <= set(e["source"]) | set(e["target"])
    for fig in (viz.asca_plot(r, "g", g), viz.influence_plot(d, g), viz.power_curve(p),
                viz.correlation_network(e)):
        assert fig.axes


def test_ora_with_given_sets():
    sets = {"map00020": {"C00022", "C00024", "C00036", "C00042", "C00122", "C00149", "C00158"},
            "map00260": {"C00037", "C00065", "C00188", "C00041"}}
    bg = {"C00022", "C00042", "C00122", "C00149", "C00158", "C00037", "C00065", "C00188", "C00041", "C00031"}
    hits = {"C00042", "C00122", "C00149", "C00158"}
    df = en.ora(hits, bg, sets, {"map00020": "TCA cycle"})
    assert df.iloc[0]["pathway"] == "TCA cycle" and df.iloc[0]["hits"] == 4
    assert df.iloc[0]["p_value"] < 0.05
    rk = en.rank_enrichment(pd.Series({"C00042": 5, "C00122": 4, "C00149": 4.5, "C00158": 6, "C00037": 0.1,
                                       "C00065": 0.2, "C00188": 0.1, "C00041": 0.3, "C00031": 0.2}), sets)
    assert rk.iloc[0]["pathway_id"] == "map00020"
    assert viz.enrichment_plot(df).axes
    # names with derivatisation suffixes map through the KEGG id pass-through / library
    assert en.name_to_kegg(["C00031", "unknown RT 8.1"]) .get("C00031") == "C00031"


def _ent(name, ions):
    mz = np.array(sorted(ions), float)
    return gcms.MSEntry(name=name, mz=mz, intensity=np.array([ions[m] for m in sorted(ions)], float))


def test_gcms_gap_fill_and_merge():
    A = _ent("Alanine, 2TMS", {73: 999, 116: 800, 147: 200, 190: 300})
    D = _ent("Lactic acid, 2TMS", {73: 999, 117: 300, 147: 300, 191: 700})
    lib = gcms.MSLibrary([A, D])
    runs = [gcms.simulate_run([A, D], [200, 300], [5e5, 8e4], run_s=400, seed=k, sample_id=f"r{k}")
            for k in range(4)]
    res = gcms.analyse(runs, lib)
    true = res.table["Lactic acid, 2TMS"]["r2"]
    idf = res.identifications["r2"]
    k = int(np.nonzero(idf["name"].str.startswith("Lactic").to_numpy())[0][0])
    res.peaks["r2"].pop(k)
    res.identifications["r2"] = idf.drop(index=k).reset_index(drop=True)
    t0, _ = gcms.build_table(res)
    assert t0.loc["r2", "Lactic acid, 2TMS"] == 0
    t1, ann = gcms.build_table(res, gap_fill=True)
    assert res.filled.loc["r2", "Lactic acid, 2TMS"]
    assert t1.loc["r2", "Lactic acid, 2TMS"] == pytest.approx(true, rel=0.25)
    # derivative forms: two glucose isomers become one feature
    table = pd.DataFrame({"Glucose, MeOX, 5TMS (1)": [3.0, 4.0], "Glucose, MeOX, 5TMS (2)": [1.0, 1.0],
                          "unknown RT 5.00": [2.0, 2.0]}, index=["x", "y"])
    ann = pd.DataFrame({"feature": list(table.columns), "rt_min": [10.0, 10.2, 5.0], "identified": [True, True, False]})
    mt, ma = gcms.merge_derivative_forms(table, ann)
    assert "Glucose" in mt.columns and mt.loc["x", "Glucose"] == 4.0
    assert len(mt.columns) == 2 and "; " in ma.set_index("feature").loc["Glucose", "merged_from"]


def test_qc_drift_plot():
    X, order, qc, batch = _drift_data()
    corr, _ = st.drift_correct(X, order, qc, batch)
    fig = viz.qc_drift(X["a"], order, qc, corr["a"], batch)
    assert len(fig.axes) == 2


def test_window_colours_not_blue():
    from nmrmetab.gui.common import WINDOW_ACCENTS, window_stylesheet

    def is_blue(h):
        r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
        return b > r + 40 and b > g + 10
    for mode, a in WINDOW_ACCENTS.items():
        assert not any(is_blue(v) for v in a.values()), mode
        assert a["line"] in window_stylesheet(mode, "Soft (default)")
