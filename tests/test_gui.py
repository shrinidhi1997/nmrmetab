"""GUI smoke tests (headless). Skipped automatically when PySide6 is missing."""
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from nmrmetab.core import export  # noqa: E402
from nmrmetab.core import processing as P  # noqa: E402
from nmrmetab.library import load_default_library, mixture_spectrum  # noqa: E402
from nmrmetab.core.spectrum import Spectrum1D  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture
def window(qtbot, monkeypatch):
    from nmrmetab.gui import common
    from nmrmetab.gui.app import MainWindow
    monkeypatch.setattr(common, "error_box", lambda parent, msg: (_ for _ in ()).throw(AssertionError(msg)))
    w = MainWindow()
    qtbot.addWidget(w)
    return w


@pytest.fixture
def spectra_files(tmp_path):
    lib = load_default_library().filter(dedupe=True)
    names = ["L-Alanine", "L-Lactic acid", "Citric acid", "L-Valine"]
    comps = [lib.search(n)[0] for n in names]
    ppm = np.linspace(10, -0.5, 32768)
    files = []
    for i in range(6):
        conc = [1.0, 2.0 + (1.5 if i >= 3 else 0), 1.0, 0.5]
        y = mixture_spectrum(ppm, comps, conc, 600, 1.2, noise_sd=0.01, reference_conc=0.5, seed=i)
        s = Spectrum1D(y, {"sf": 600.0, "sw_hz": 6300.0, "sample_id": f"s{i}"}, "freq", ppm)
        files.append(export.spectrum_to_csv(s, tmp_path / f"s{i}.csv"))
    return files


def _wait_idle(qtbot, w, timeout=120000):
    qtbot.waitUntil(lambda: w.busy == 0, timeout=timeout)


def test_full_workflow(qtbot, window, spectra_files):
    w = window
    w.samples._add_found([{"path": str(f), "format": "file", "ndim": 1, "experiment": "1H-1D",
                           "pulprog": "", "sample_id": f.stem, "has_pdata": False} for f in spectra_files])
    e = w.state.experiments
    e["group"] = ["ctrl"] * 3 + ["trt"] * 3
    w.state.signals.experiments_changed.emit()
    assert len(e) == 6
    # processing
    w.processing.bl.setCurrentText("none")
    w.processing.process_all()
    _wait_idle(qtbot, w)
    assert len(w.state.processed) == 6
    # dataset
    w.dataset.norm.setCurrentText("pqn")
    w.dataset.build()
    _wait_idle(qtbot, w)
    assert w.state.tables["bins"].shape[0] == 6
    # identification of one sample
    w.state.current = "s0"
    w.state.signals.selection_changed.emit("s0")
    w.identify.ref_mM.setValue(0.5)
    w.identify.run_current()
    _wait_idle(qtbot, w)
    cons = w.state.identifications["s0"]["consensus"]
    assert "L-Alanine" in set(cons["compound"].head(15))
    # quantification
    w.quantify.integrate()
    assert "integrals" in w.state.tables
    # statistics: every analysis must run without raising
    w.stats._refresh_meta()
    w.stats.source.setCurrentText("bins")
    w.stats.group_col.setCurrentText("group")
    for an in ["Univariate + volcano (A vs B)", "PCA scores", "PLS-DA", "OPLS-DA S-plot",
               "Heatmap (clustered)", "Boxplots (top features)", "ROC (top feature)",
               "Sample dendrogram", "Random forest importance", "STOCSY (driver ppm, full spectra)",
               "PCA loadings spectrum (full spectra)"]:
        w.stats.analysis.setCurrentText(an)
        w.stats.run()
        assert w.stats.model.rowCount() >= 0
    # library tab
    w.library.search.setText("alanine")
    assert w.library.model.rowCount() > 0
    w.library.show_compound(w.library.model.index(0, 0))


def test_project_roundtrip(tmp_path, qtbot, window, spectra_files):
    w = window
    w.samples._add_found([{"path": str(spectra_files[0]), "format": "file", "ndim": 1,
                           "experiment": "1H-1D", "pulprog": "", "sample_id": "a", "has_pdata": False}])
    p = tmp_path / "x.nmrproj"
    w.state.save(p)
    w.state.experiments = w.state.experiments.iloc[0:0]
    w.state.load(p)
    assert len(w.state.experiments) == 1


@pytest.mark.realdata
def test_2d_tab_real(qtbot, window):
    from conftest import real_2d
    root = real_2d()
    from nmrmetab.core.io import find_experiments
    w = window
    w.samples._add_found(find_experiments(root))
    w.twod._fill()
    w.twod.load()
    _wait_idle(qtbot, w)
    w.twod.pick()
    w.twod.match()
    assert w.twod.match_model.rowCount() > 0


def test_click_shows_spectrum(qtbot, window, spectra_files):
    w = window
    w.samples._add_found([{"path": str(f), "format": "file", "ndim": 1, "experiment": "1H-1D",
                           "pulprog": "", "sample_id": f.stem, "has_pdata": False} for f in spectra_files[:2]])
    w.tabs.setCurrentWidget(w.stats)
    w.samples._clicked(w.samples.model.index(1, 1))
    _wait_idle(qtbot, w)
    sid = w.samples.model.frame.iloc[1]["sample_id"]
    assert sid in w.state.processed                       # processed on click
    assert w.tabs.currentWidget() is w.processing         # spectrum tab brought to front
    assert len(w.processing.plot.getPlotItem().listDataItems()) >= 1
    assert len(w.identify.plot.getPlotItem().listDataItems()) >= 1   # other tabs updated too


@pytest.mark.realdata
def test_click_2d_sample_opens_2d_tab(qtbot, window):
    from conftest import real_2d
    from nmrmetab.core.io import find_experiments
    root = real_2d()
    w = window
    w.samples._add_found(find_experiments(root))
    row = int(w.samples.model.frame.index[w.samples.model.frame["experiment"] == "HSQC"][0])
    w.samples._clicked(w.samples.model.index(row, 1))
    _wait_idle(qtbot, w)
    assert w.tabs.currentWidget() is w.twod and w.twod.current is not None


def test_help_buttons_and_defaults(qtbot, window):
    from PySide6.QtWidgets import QPushButton
    w = window
    helps = [b for b in w.findChildren(QPushButton) if b.text() == "?"]
    assert len(helps) > 60          # nearly every setting has a help button
    w.identify.thr.setValue(30)
    w.identify.use_shape.setChecked(False)
    w.identify.restore_defaults()
    assert w.identify.thr.value() == 8.0 and w.identify.use_shape.isChecked()


def test_colour_dialog(qtbot, window):
    from nmrmetab import viz
    from nmrmetab.gui.dialogs import ColourDialog, apply_style
    d = ColourDialog(["ctrl", "trt"], window)
    d.palette.setCurrentText("Dark2")
    d.group_btns["ctrl"].color = "#ff0000"
    d.apply()
    apply_style()
    assert viz.STYLE["palette"] == "Dark2" and viz._colors(["ctrl"])["ctrl"] == "#ff0000"
    viz.STYLE.update(palette="default", group_colors={})
    apply_style()


def test_nmr_quick_batch_in_separate_process(qtbot, window, spectra_files, tmp_path, monkeypatch):
    monkeypatch.setenv("NMRMETAB_LOG_DIR", str(tmp_path / "logs"))
    w, b = window, window.batch
    bad = tmp_path / "broken.csv"
    bad.write_text("no spectrum")
    w.samples._add_found([{"path": str(f), "format": "file", "ndim": 1, "experiment": "1H-1D", "pulprog": "",
                           "sample_id": f.stem, "has_pdata": False} for f in [*spectra_files[:4], bad]])
    w.state.experiments["group"] = ["ctrl", "ctrl", "trt", "trt", "trt"]
    w.state.signals.experiments_changed.emit()
    b.refresh_samples()
    b.cfg.processing.baseline_method = "none"
    b.identify_on.setChecked(False)
    b.features.setCurrentText("bins")
    b.out_dir.setText(str(tmp_path / "out"))
    b.run()
    assert not b.run_btn.isEnabled() and b.runner is not None
    qtbot.waitUntil(lambda: w.busy == 0 and b.runner is None, timeout=120000)
    assert b.run_btn.isEnabled() and len(b.result.spectra) == 4
    assert any("broken" in n for n in b.result.notes)
    assert any((tmp_path / "out").rglob("*.csv")) and "Saved to" in b.status.text()
