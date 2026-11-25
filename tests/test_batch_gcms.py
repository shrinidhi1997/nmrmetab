"""Quick batch analysis, presets, ggplot themes and the GC-MS module."""
import base64
import zlib

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_fid


# ------------------------------------------------------------------ themes
def test_ggplot_hue_palette_matches_r():
    from nmrmetab import viz
    assert viz.hue_pal(2) == ["#F8766D", "#00BFC4"]
    assert viz.hue_pal(3) == ["#F8766D", "#00BA38", "#619CFF"]


def test_themes_and_label_override():
    from nmrmetab import viz
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 3, 1, 5]}, index=list("wxyz"))
    g = pd.Series(["c", "c", "t", "t"], index=df.index)
    for th in viz.THEMES:
        viz.set_theme(th)
        fig = viz.boxplot(df, g, ["a", "b"])
        assert len(fig.axes) == 2
    viz.set_theme("ggplot2 (grey panel)")
    fig = viz.group_bars(df, g, ["a", "b"])
    viz.apply_labels(fig, {"title": "T", "xlabel": "X", "ylabel": "Y"})
    ax = fig.axes[0]
    assert (ax.get_title(), ax.get_xlabel(), ax.get_ylabel()) == ("T", "X", "Y")
    assert ax.get_facecolor()[:3] != (1.0, 1.0, 1.0)  # grey ggplot panel


# ------------------------------------------------------------------ presets
def test_preset_roundtrip(tmp_path, monkeypatch):
    from nmrmetab import batch as B
    monkeypatch.setattr(B, "PRESET_DIR", tmp_path)
    cfg = B.BatchConfig(name="my lab", description="urine")
    cfg.processing.lb_hz = 1.0
    cfg.stats.fc_threshold = 0.58
    cfg.plots.labels = {"pca": {"title": "PCA of urine"}}
    p = B.save_preset(cfg)
    assert p.exists() and B.list_presets() == ["my lab"]
    back = B.load_preset("my lab")
    assert back.processing.lb_hz == 1.0 and back.stats.fc_threshold == 0.58
    assert back.plots.labels["pca"]["title"] == "PCA of urine"
    # unknown keys from newer versions are ignored
    d = back.to_dict(); d["stats"]["future_option"] = 1
    assert B.BatchConfig.from_dict(d).stats.fc_threshold == 0.58
    assert B.delete_preset("my lab") and B.list_presets() == []


def test_guess_groups():
    from nmrmetab.batch import guess_groups
    g = guess_groups(["ctrl_1", "ctrl_2", "treat-1", "treat-2", "treat rep3"])
    assert g == {"ctrl_1": "ctrl", "ctrl_2": "ctrl", "treat-1": "treat", "treat-2": "treat", "treat rep3": "treat"}
    assert guess_groups(["a", "b"]) == {}


def test_compound_tables_drop_reference_and_low_confidence():
    from nmrmetab.batch import compound_tables
    prof = pd.DataFrame({"compound": ["Alanine", "DSS", "Junk"], "amplitude_per_H": [2.0, 9.0, 0.1],
                         "confidence": [0.9, 0.9, 0.1]})
    cons = pd.DataFrame({"compound": ["Alanine", "DSS", "Junk"], "confidence": [0.95, 0.9, 0.2]})
    C, K = compound_tables({"s1": {"profile": prof, "consensus": cons}}, 0.5)
    assert list(C.columns) == ["Alanine"]


def _spectra(n_per_group=2):
    from nmrmetab.core.pipeline import ProcessingConfig, process_spectrum
    cfg = ProcessingConfig(phase_mode="none", baseline_method="none")
    out = []
    for gi, scale in enumerate((1.0, 2.5)):
        for r in range(n_per_group):
            fid = synthetic_fid([(0.0, 1.0), (1.33, 0.8 * scale), (1.34, 0.8 * scale), (3.03, 0.5),
                                 (7.5, 0.3 / scale)], seed=gi * 10 + r)
            fid.params["sample_id"] = f"{'ab'[gi]}_{r + 1}"
            s = process_spectrum(fid, cfg)
            s.params["sample_id"] = f"{'ab'[gi]}_{r + 1}"
            out.append(s)
    return out


def test_run_batch_bins_and_figures(tmp_path):
    from nmrmetab import batch as B
    cfg = B.BatchConfig()
    cfg.identify.enabled = False
    cfg.dataset.align_method = "none"
    spectra = _spectra(3)
    ids = [s.sample_id for s in spectra]
    res = B.run_batch([], ids, B.guess_groups(ids), cfg, spectra=spectra)
    assert res.feature_kind == "bins" and res.comparison == ("a", "b")
    assert res.univariate is not None and res.univariate["p_value"].notna().any()
    assert res.pca is not None
    figs = B.batch_figures(res, labels={"volcano": {"title": "my volcano"}})
    assert {"spectra", "boxplots", "pca", "volcano", "heatmap"} <= set(figs)
    assert figs["volcano"].axes[0].get_title() == "my volcano"
    out = B.save_batch(res, tmp_path / "out", figs)
    assert (out / "pca.png").exists() and (out / "univariate.csv").exists()
    assert B.BatchConfig.from_json(out / "preset_used.json").identify.enabled is False


def test_run_batch_single_replicates_gives_fold_change_bars():
    from nmrmetab import batch as B
    cfg = B.BatchConfig()
    cfg.identify.enabled = False
    cfg.dataset.align_method = "none"
    spectra = _spectra(1)
    res = B.run_batch([], None, {"a_1": "A", "b_1": "B"}, cfg, spectra=spectra)
    figs = B.batch_figures(res)
    assert "volcano" in figs and "no replicates" in figs["volcano"].axes[0].get_title()
    assert any("single sample" in n for n in res.notes)


# ------------------------------------------------------------------ GC-MS
def _random_library(n=40, seed=0):
    from nmrmetab.gcms import MSEntry, MSLibrary
    rng = np.random.default_rng(seed)
    lib = MSLibrary()
    for i in range(n):
        mz = np.sort(rng.choice(np.arange(41, 450), 25, replace=False)).astype(float)
        it = rng.uniform(1, 100, 25) ** 2
        lib.append(MSEntry(name=f"compound {i}", mz=mz, intensity=it, ri=1000 + 40 * i, ri_system="kovats",
                           formula="C1", source="test"))
    return lib


def test_msp_roundtrip(tmp_path):
    from nmrmetab import gcms
    lib = _random_library(5)
    lib[0].derivative = "2 TMS"
    p = gcms.write_msp(lib, tmp_path / "x.msp.gz")
    back = gcms.read_msp(p)
    assert len(back) == 5 and back[0].name == "compound 0" and back[0].derivative == "2 TMS"
    assert back[2].ri == 1080 and back[2].ri_system == "kovats"
    np.testing.assert_allclose(back[1].mz, lib[1].mz)


def test_gcms_detect_identify_align(tmp_path):
    from nmrmetab import gcms
    lib = _random_library(40)
    picks = [3, 7, 11, 19, 25, 33]
    rts = [150, 260, 380, 470, 600, 720]
    alkanes = {10: 100.0, 20: 800.0}
    for i, rt in zip(picks, rts):
        lib[i].ri = 1000 + (rt - 100) / 700 * 1000
    runs = [gcms.simulate_run([lib[i] for i in picks], rts, [5e4, 8e4, 3e4, 6e4, 4e4, 9e4], seed=s,
                              sample_id=f"run{s}") for s in range(3)]
    res = gcms.analyse(runs, lib, alkanes=alkanes, identified_only=True)
    for sid, df in res.identifications.items():
        named = set(df.loc[df["confidence"] >= 0.5, "name"])
        assert {f"compound {i}" for i in picks} <= named, sid
        assert df["ri"].notna().all()
        assert (df.loc[df["name"] != "unknown", "msi_level"] == 2).all()
    assert res.table.shape == (3, 6)
    assert set(res.aligned["identified"]) == {True}
    # internal-standard normalisation
    t = gcms.batch.normalise_areas(res.table, "internal_standard", "compound 3")
    assert "compound 3" not in t.columns and t.shape[1] == 5


def test_coeluting_peaks_are_deconvolved():
    from nmrmetab import gcms
    lib = _random_library(20, seed=2)
    run = gcms.simulate_run([lib[4], lib[9]], [300.0, 301.5], [6e4, 6e4], width_s=2.0)
    res = gcms.analyse([run], lib, gcms.GCMSConfig(min_distance_s=0.6))
    names = set(res.identifications["sim"]["name"])
    assert "compound 4" in names or "compound 9" in names


def test_retention_index():
    from nmrmetab.gcms import retention_index
    ri = retention_index([150, 250, 50], {10: 100.0, 11: 200.0, 12: 300.0})
    np.testing.assert_allclose(ri, [1050, 1150, 950])


def test_gcms_file_formats(tmp_path):
    from nmrmetab import gcms
    lib = _random_library(3)
    run = gcms.simulate_run(lib, [60, 120, 180], [5e4, 5e4, 5e4], run_s=240)
    p = gcms.write_andi(run, tmp_path / "r.cdf")
    c = gcms.read_gcms(p)
    assert c.n_scans == run.n_scans and c.sample_id == "r"
    np.testing.assert_allclose(c.tic(), run.tic(), rtol=1e-5)

    def b64(a, dt):
        return base64.b64encode(zlib.compress(np.asarray(a, dt).tobytes())).decode()
    spectra = []
    for i in (10, 300):
        mz, it = run.spectrum_at(i)
        spectra.append(f'''<spectrum index="{i}" id="s{i}" defaultArrayLength="{mz.size}">
<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>
<scanList><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{run.rt[i] / 60}"
 unitAccession="UO:0000031" unitName="minute"/></scan></scanList>
<binaryDataArrayList count="2">
<binaryDataArray><cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/><cvParam accession="MS:1000514"/>
<binary>{b64(mz, "<f8")}</binary></binaryDataArray>
<binaryDataArray><cvParam accession="MS:1000521"/><cvParam accession="MS:1000574"/><cvParam accession="MS:1000515"/>
<binary>{b64(it, "<f4")}</binary></binaryDataArray>
</binaryDataArrayList></spectrum>''')
    (tmp_path / "r.mzML").write_text('<?xml version="1.0"?><mzML xmlns="http://psi.hupo.org/ms/mzml"><run>'
                                     '<spectrumList>' + "".join(spectra) + "</spectrumList></run></mzML>")
    m = gcms.read_gcms(tmp_path / "r.mzML")
    assert m.n_scans == 2 and abs(m.rt[1] - run.rt[300]) < 1e-6
    np.testing.assert_allclose(m.intensity[1], run.intensity[300], rtol=1e-6)
    mz, it = run.spectrum_at(300)
    inter = np.empty(mz.size * 2, ">f4"); inter[0::2] = mz; inter[1::2] = it
    (tmp_path / "r.mzXML").write_text(
        '<mzXML><msRun><scan num="1" msLevel="1" retentionTime="PT60.0S"><peaks precision="32" '
        f'byteOrder="network" compressionType="none">{base64.b64encode(inter.tobytes()).decode()}</peaks>'
        '</scan></msRun></mzXML>')
    x = gcms.read_gcms(tmp_path / "r.mzXML")
    assert x.rt[0] == 60.0
    np.testing.assert_allclose(x.mz[0], mz, rtol=1e-6)


def test_hmdb_gcms_import(tmp_path, monkeypatch):
    from nmrmetab import gcms
    from nmrmetab.gcms import library as L
    monkeypatch.setattr(L, "GCMS_LIB_DIR", tmp_path / "lib")
    xml = ("<c-ms><database-id>HMDB0000161</database-id><compound-name>L-Alanine</compound-name>"
           "<c-ms-peaks>" + "".join(f"<c-ms-peak><mass-charge>{m}</mass-charge><intensity>{i}</intensity>"
                                    "</c-ms-peak>" for m, i in ((116, 100), (147, 20), (190, 15), (73, 60)))
           + "</c-ms-peaks></c-ms>")
    (tmp_path / "HMDB0000161_c_ms_1.xml").write_text(xml)
    out = gcms.import_hmdb_spectra(tmp_path / "HMDB0000161_c_ms_1.xml")
    lib = gcms.read_msp(out)
    assert lib[0].name == "L-Alanine" and lib[0].base_peak == 116


# ------------------------------------------------------------------ CLI
def test_cli_preset_and_gcms(tmp_path, monkeypatch, capsys):
    from nmrmetab import batch as B, gcms
    from nmrmetab.cli import main
    from nmrmetab.gcms import library as L
    monkeypatch.setattr(B, "PRESET_DIR", tmp_path / "presets")
    monkeypatch.setattr(L, "GCMS_LIB_DIR", tmp_path / "gclib")
    assert main(["preset", "new", "lab"]) == 0
    assert main(["preset", "list"]) == 0
    assert "lab" in capsys.readouterr().out
    lib = _random_library(10)
    gcms.write_msp(lib, tmp_path / "mylib.msp")
    assert main(["gcms", "import", str(tmp_path / "mylib.msp")]) == 0
    run = gcms.simulate_run([lib[2], lib[5]], [100, 200], [5e4, 5e4], run_s=300)
    gcms.write_andi(run, tmp_path / "a.cdf")
    assert main(["gcms", "analyse", str(tmp_path / "a.cdf"), "--out", str(tmp_path / "o"), "--plot"]) == 0
    t = pd.read_csv(tmp_path / "o" / "area_table.csv", index_col=0)
    assert {"compound 2", "compound 5"} <= set(t.columns)
    assert (tmp_path / "o" / "tic_labelled.png").exists()


# ------------------------------------------------------------------ GUI
@pytest.fixture
def qapp():
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_wheel_does_not_change_combo(qapp):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox
    from nmrmetab.gui.common import install_wheel_guard
    install_wheel_guard(qapp)
    c = QComboBox(); c.addItems(["a", "b", "c"]); c.setCurrentIndex(1)
    s = QDoubleSpinBox(); s.setValue(5)

    def wheel(w):
        ev = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, -120), Qt.NoButton,
                         Qt.NoModifier, Qt.NoScrollPhase, False)
        QApplication.sendEvent(w, ev)
    wheel(c); wheel(s)
    assert c.currentIndex() == 1 and s.value() == 5


def test_gui_batch_and_gcms_tabs(qapp, tmp_path, monkeypatch):
    from nmrmetab import batch as B
    monkeypatch.setattr(B, "PRESET_DIR", tmp_path)
    from nmrmetab.gui.app import MainWindow
    from nmrmetab.gui.tab_batch import LabelsDialog, SettingsDialog
    w = MainWindow()
    assert w.stack.currentWidget() is w.home          # start screen first
    w.go("1h")
    names = [w.tabs.tabText(i) for i in range(w.tabs.count())]
    assert names[0] == "Processing" and "Quick batch" in names and "Statistics" in names
    w.go("gcms")
    names = [w.tabs.tabText(i) for i in range(w.tabs.count())]
    assert names[0].startswith("GC-MS") and "Statistics" in names and "Processing" not in names
    w.go("2d")
    assert w.tabs.widget(0) is w.twod
    w.go("results")
    assert w.stack.currentWidget() is w.results
    d = SettingsDialog(B.BatchConfig())
    d.widgets[("stats", "fc_threshold")].setValue(0.5)
    d.widgets[("plots", "theme")].setCurrentText("theme_bw")
    cfg = d.result_config()
    assert cfg.stats.fc_threshold == 0.5 and cfg.plots.theme == "theme_bw"
    ld = LabelsDialog({}, 10)
    ld.edits["pca"][0].setText("PCA title")
    assert ld.labels() == {"pca": {"title": "PCA title"}}
    w.batch.cfg = cfg
    w.batch.cfg.name = "x"
    B.save_preset(w.batch.cfg)
    assert "x" in B.list_presets()
    # GC-MS tab configs
    g = w.gcms.gcfg()
    assert g.min_snr == 10 and w.gcms.mcfg().min_match == 600


def test_results_screen_collects_graphs(qapp, tmp_path):
    from matplotlib.figure import Figure
    from nmrmetab.gui.common import results_hub
    from nmrmetab.gui.results import ResultsView
    hub = results_hub()
    hub.clear()
    v = ResultsView()
    for i in range(5):
        f = Figure(figsize=(6, 4)); ax = f.add_subplot(111); ax.plot([0, 1], [i, i + 1]); ax.set_title(f"graph {i}")
        hub.publish("Test", f"k{i}", f)
    f = Figure(); f.add_subplot(111).plot([1, 2]); hub.publish("Test", "k0", f, "replaced")
    assert len(hub.items) == 5 and hub.items[0]["title"] == "replaced"
    assert v.list.count() == 5 and len(v.cards) == 5           # scroll view shows all
    v.layout_mode.setCurrentText("Page: 2 graphs")
    assert len(v.cards) == 2 and v.page_lab.text() == "page 1 / 3"
    v._turn(1); v._turn(1)
    assert len(v.cards) == 1
    v.fmt.setCurrentText("pdf")
    d = v.save_all(str(tmp_path))
    assert len(list(tmp_path.glob("*.pdf"))) == 5
    hub.clear()
    assert v.list.count() == 0
