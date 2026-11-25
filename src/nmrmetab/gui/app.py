"""nmrmetab desktop application (PySide6)."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import (QApplication, QDockWidget, QFileDialog, QLabel, QMainWindow,
                               QMessageBox, QPlainTextEdit, QProgressBar, QStackedWidget, QTabWidget,
                               QToolBar, QVBoxLayout, QWidget)

from .. import __version__
from .state import AppState
from .tab_2d import TwoDTab
from .tab_batch import BatchTab
from .tab_dataset import DatasetTab
from .tab_gcms import GCMSTab
from .tab_identify import IdentifyTab
from .tab_library import LibraryTab
from .tab_processing import ProcessingTab
from .tab_quantify import QuantifyTab
from .tab_samples import SamplesPanel
from .tab_stats import StatsTab

HELP = """<h3>nmrmetab {v}</h3>
<p>1D and 2D NMR metabolomics: processing, identification, quantification and statistics.</p>
<p>The start screen asks which data you are adding (<b>1H NMR</b>, <b>2D NMR</b>, <b>GC-MS</b>); each
has its own workflow tabs, and <b>Results &amp; graphs</b> collects every graph (scroll or page by page).</p>
<p><b>Fastest route (1H):</b> open a folder, set the groups, then <i>Quick batch → Run batch analysis</i>
(processing, identification, quantification, statistics and graphs with the recommended defaults or a saved
preset).</p>
<ol>
<li><b>Samples</b> (left): <i>Open folder</i> scans for Bruker / Varian / JCAMP data. Edit
<i>group</i>, <i>time</i>, <i>batch</i> in the table or import a CSV; untick <i>include</i> to skip.</li>
<li><b>Processing</b>: choose window, phasing (TopSpin phases, automatic or manual sliders),
baseline and referencing; preview one sample, then <i>Process all</i>.</li>
<li><b>Dataset</b>: exclusion regions, alignment (icoshift), normalisation (PQN ...), binning
→ feature table; export to CSV / MetaboAnalyst.</li>
<li><b>Identification</b>: peak picking + library matching and Chenomx-style profiling with
confidence scores and MSI levels; <i>Profile all</i> gives a concentration table.</li>
<li><b>Quantification</b>: region integrals, internal-standard concentrations, deconvolution,
calibration curves (LOD / LOQ).</li>
<li><b>Statistics</b>: t-tests / ANOVA with FDR, volcano, PCA, PLS-DA, OPLS-DA, heatmaps,
ROC, random forest, trajectories, STOCSY.</li>
<li><b>2D</b>: HSQC / TOCSY / COSY contour plots, peak picking and library matching.</li>
<li><b>GC-MS</b>: open AIA/netCDF, mzML or mzXML runs; peak detection + deconvolution, retention
indices from an alkane ladder, NIST-style library search (MoNA FiehnLib / GC-MS, MassBank, HMDB or your own
NIST MSP export), aligned area table → Statistics.</li>
<li><b>Library</b>: browse the BMRB-derived library; add your own standards.</li>
</ol>
<p>Reference data: BioMagResBank (Ulrich et al., Nucleic Acids Res. 2008).</p>"""


class QtLogHandler(logging.Handler):
    def __init__(self, widget):
        super().__init__()
        self.widget = widget

    def emit(self, record):
        try:
            self.widget.appendPlainText(self.format(record))
        except RuntimeError:  # the window was closed: detach
            logging.getLogger("nmrmetab").removeHandler(self)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"nmrmetab {__version__} — NMR metabolomics")
        self.state = AppState()
        self.settings = QSettings("nmrmetab", "nmrmetab")
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.batch = BatchTab(self.state)
        self.processing = ProcessingTab(self.state)
        self.dataset = DatasetTab(self.state)
        self.identify = IdentifyTab(self.state)
        self.quantify = QuantifyTab(self.state)
        self.stats = StatsTab(self.state)
        self.twod = TwoDTab(self.state)
        self.library = LibraryTab(self.state)
        self.gcms = GCMSTab(self.state)
        self.logview = QPlainTextEdit(); self.logview.setReadOnly(True)
        from .home import HomePage
        from .results import ResultsView
        self.home = HomePage()
        self.home.chosen.connect(self.go)
        self.results = ResultsView()
        # workspace = coloured header strip + the tabs of the chosen data type
        self.workspace = QWidget()
        wl = QVBoxLayout(self.workspace)
        wl.setContentsMargins(6, 4, 6, 4)
        self.ws_header = QLabel()
        wl.addWidget(self.ws_header)
        wl.addWidget(self.tabs, 1)
        self.stack = QStackedWidget()
        for w in (self.home, self.workspace, self.results):
            self.stack.addWidget(w)
        self.setCentralWidget(self.stack)
        self.mode = None
        self._holder = QWidget(self)
        self._holder.hide()
        self.samples = SamplesPanel(self.state)
        dock = QDockWidget("Samples", self)
        self.dock = dock
        dock.setWidget(self.samples)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self.resizeDocks([dock], [420], Qt.Horizontal)
        self.progress = QProgressBar(); self.progress.setMaximumWidth(260); self.progress.hide()
        self.status = QLabel("Ready")
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.progress)
        self._menus()
        self._navbar()
        self.set_mode("1h")
        self.go("home")
        self.state.signals.selection_changed.connect(self._on_select)
        h = QtLogHandler(self.logview)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        logging.getLogger("nmrmetab").addHandler(h)
        logging.getLogger("nmrmetab").setLevel(logging.INFO)
        from .dialogs import load_style
        load_style(self.settings)
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        else:
            self.resize(1500, 900)

    # ----------------------------------------------------------------- menus
    def _menus(self):
        mb = self.menuBar()
        f = mb.addMenu("&File")
        self._act(f, "Open data folder...", self.samples.open_folder, QKeySequence.Open)
        self._act(f, "Add spectrum files...", self.samples.add_files)
        f.addSeparator()
        self._act(f, "Open project...", self.open_project)
        self._act(f, "Save project...", self.save_project, QKeySequence.Save)
        f.addSeparator()
        self._act(f, "Quit", self.close, QKeySequence.Quit)
        r = mb.addMenu("&Run")
        self._act(r, "Quick batch analysis (1H, defaults / preset)", lambda: self.go("1h", self.batch),
                  "Ctrl+Shift+B")
        self._act(r, "Process all samples", self.processing.process_all, "Ctrl+P")
        self._act(r, "Build dataset + table", self.dataset.build, "Ctrl+B")
        self._act(r, "Identify selected sample", self.identify.run_current, "Ctrl+I")
        self._act(r, "Profile all samples", self.identify.run_all)
        self._act(r, "Run statistics", self.stats.run, "Ctrl+R")
        v = mb.addMenu("&View")
        self._act(v, "Start screen (choose data type)", lambda: self.go("home"), "Ctrl+H")
        self._act(v, "1H NMR workflow", lambda: self.go("1h"), "Ctrl+1")
        self._act(v, "2D NMR workflow", lambda: self.go("2d"), "Ctrl+2")
        self._act(v, "GC-MS workflow", lambda: self.go("gcms"), "Ctrl+3")
        self._act(v, "Results && graphs", lambda: self.go("results"), "Ctrl+G")
        v.addSeparator()
        self._act(v, "Colours for graphs...", self.colours)
        th = v.addMenu("Window colour theme")
        from .common import UI_THEMES
        from PySide6.QtGui import QActionGroup
        ag = QActionGroup(self)
        from .common import DEFAULT_UI_THEME
        cur = self.settings.value("ui_theme", DEFAULT_UI_THEME)
        cur = cur if cur in UI_THEMES else DEFAULT_UI_THEME
        for name in UI_THEMES:
            a = self._act(th, name, lambda checked=False, n=name: self.set_ui_theme(n))
            a.setCheckable(True)
            a.setChecked(name == cur)
            ag.addAction(a)
        gt = v.addMenu("Graph theme")
        from .. import viz
        ag2 = QActionGroup(self)
        for name in viz.THEMES:
            a = self._act(gt, name, lambda checked=False, n=name: self.set_graph_theme(n))
            a.setCheckable(True)
            a.setChecked(name == viz.STYLE.get("theme"))
            ag2.addAction(a)
        h = mb.addMenu("&Help")
        ex = self._act(h, "Explain settings when changed", self._toggle_explain)
        ex.setCheckable(True)
        ex.setChecked(self.settings.value("explain_on_change", "true") == "true")
        self._toggle_explain(ex.isChecked())
        self._act(h, "What do the settings do? (all help texts)", self.all_help)
        self._act(h, "Quick guide", lambda: QMessageBox.information(self, "nmrmetab", HELP.format(v=__version__)))
        self._act(h, "About", lambda: QMessageBox.about(
            self, "About nmrmetab", f"nmrmetab {__version__}\nPython {sys.version.split()[0]}\n"
            "Core library: nmrglue, NumPy, SciPy, pandas, scikit-learn, statsmodels.\n"
            "GUI: PySide6, pyqtgraph, matplotlib.\nReference spectra: BMRB."))

    def _toggle_explain(self, on):
        from .common import EXPLAIN_ON_CHANGE
        EXPLAIN_ON_CHANGE["on"] = bool(on)
        self.settings.setValue("explain_on_change", "true" if on else "false")

    # ----------------------------------------------------------------- navigation
    MODES = {
        "1h": ("1H NMR", "processing → dataset → identification → quantification → quick batch → statistics"),
        "2d": ("2D NMR", "HSQC / TOCSY / COSY processing and matching → statistics"),
        "gcms": ("GC-MS", "peak detection, library search, quick batch over all runs → statistics"),
    }

    def _mode_tabs(self, mode):
        if mode == "2d":
            return [(self.twod, "2D processing && matching"), (self.library, "Library"),
                    (self.stats, "Statistics"), (self.logview, "Log")]
        if mode == "gcms":
            return [(self.gcms, "GC-MS processing && quick batch"), (self.stats, "Statistics"),
                    (self.logview, "Log")]
        return [(self.processing, "Processing"), (self.dataset, "Dataset && binning"),
                (self.identify, "Identification"), (self.quantify, "Quantification"),
                (self.batch, "Quick batch"), (self.stats, "Statistics"), (self.library, "Library"),
                (self.logview, "Log")]

    def _navbar(self):
        from .common import MODE_COLORS
        tb = QToolBar("Navigation")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.addToolBar(Qt.TopToolBarArea, tb)
        self.nav = {}
        grp = QActionGroup(self)
        for key, text in (("home", "⌂  Start"), ("1h", "1H NMR"), ("2d", "2D NMR"), ("gcms", "GC-MS"),
                          ("results", "Results && graphs")):
            a = QAction(text.replace("&&", "&&"), self)
            a.setCheckable(True)
            a.triggered.connect(lambda _=False, k=key: self.go(k))
            tb.addAction(a)
            grp.addAction(a)
            btn = tb.widgetForAction(a)
            bg, fg = MODE_COLORS[key]
            if btn is not None:
                btn.setStyleSheet(f"QToolButton{{color:{fg};padding:5px 14px;border-radius:7px;}}"
                                  f"QToolButton:hover{{background:{bg};}}"
                                  f"QToolButton:checked{{background:{bg};font-weight:600;border:1px solid {fg};}}")
            self.nav[key] = a
        self.navbar = tb

    def set_mode(self, mode):
        """Show the tabs that belong to one kind of data."""
        from .common import MODE_COLORS
        if mode == self.mode:
            return
        cur = self.tabs.currentWidget()
        self.tabs.blockSignals(True)
        self.tabs.clear()
        # tabs of the other data types stay children of the window (hidden), so their
        # background work still reports progress and they keep their state
        shown = {id(w) for w, _ in self._mode_tabs(mode)}
        for w in (self.processing, self.dataset, self.identify, self.quantify, self.batch, self.stats,
                  self.twod, self.gcms, self.library, self.logview):
            if id(w) not in shown:
                w.setParent(self._holder)
        for w, name in self._mode_tabs(mode):
            self.tabs.addTab(w, name)
        self.tabs.blockSignals(False)
        if cur is not None and self.tabs.indexOf(cur) >= 0:
            self.tabs.setCurrentWidget(cur)
        self.mode = mode
        bg, fg = MODE_COLORS[mode]
        title, sub = self.MODES[mode]
        self.ws_header.setText(f"<span style='font-size:13pt;font-weight:600;color:{fg}'>{title}</span>"
                               f"<span style='color:#5B677A'>   {sub}</span>")
        self.ws_header.setStyleSheet(f"background:{bg};border-radius:8px;padding:6px 12px;")

    def go(self, where, tab=None):
        """Navigate: 'home', 'results' or a data type ('1h', '2d', 'gcms')."""
        if where == "home":
            self.stack.setCurrentWidget(self.home)
            self.dock.hide()
        elif where == "results":
            self.stack.setCurrentWidget(self.results)
            self.dock.hide()
        else:
            self.set_mode(where)
            self.stack.setCurrentWidget(self.workspace)
            self.dock.setVisible(where in ("1h", "2d"))
            if tab is not None and self.tabs.indexOf(tab) >= 0:
                self.tabs.setCurrentWidget(tab)
        if where in self.nav:
            self.nav[where].setChecked(True)

    def set_ui_theme(self, name):
        from .common import apply_ui_theme
        apply_ui_theme(QApplication.instance(), name)
        self.settings.setValue("ui_theme", name)
        self.state.signals.spectra_changed.emit()

    def set_graph_theme(self, name):
        from .. import viz
        from .dialogs import apply_style
        viz.set_theme(name)
        self.batch.cfg.plots.theme = name
        apply_style(self.settings)
        self.batch.redraw()
        self.status.setText(f"Graph theme '{name}' - re-run an analysis to redraw its graph.")

    def colours(self):
        from .dialogs import ColourDialog, apply_style
        m = self.state.meta()
        groups = sorted(m["group"].dropna().astype(str).unique()) if (not m.empty and "group" in m) else []
        groups = [g for g in groups if g not in ("", "nan")]
        dlg = ColourDialog(groups, self)
        if dlg.exec():
            dlg.apply()
            apply_style(self.settings)
            self.state.signals.spectra_changed.emit()
            self.status.setText("Colours updated - re-run an analysis to redraw its graph.")

    def all_help(self):
        from PySide6.QtWidgets import QDialog, QTextBrowser, QVBoxLayout
        from .helptext import HELP
        d = QDialog(self)
        d.setWindowTitle("Settings help")
        d.resize(760, 680)
        tb = QTextBrowser()
        html = "".join(f"<h4>{k.replace('/', ' → ')}</h4><p>{v.replace(chr(10), '<br>')}</p>" for k, v in HELP.items())
        tb.setHtml(html)
        QVBoxLayout(d).addWidget(tb)
        d.exec()

    def _act(self, menu, text, slot, shortcut=None):
        a = QAction(text, self)
        a.triggered.connect(slot)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        menu.addAction(a)
        return a

    def _on_select(self, sid):
        """Bring a tab that can display the clicked sample to the front."""
        e = self.state.experiments
        row = e[e["sample_id"] == sid]
        if not len(row):
            return
        if int(row["ndim"].iloc[0]) == 2:
            self.go("2d", self.twod)
            self.twod.select_sample(sid)
        else:
            if self.mode != "1h" or self.stack.currentWidget() is not self.workspace:
                self.go("1h")
            if self.tabs.currentWidget() not in (self.processing, self.identify, self.quantify):
                self.tabs.setCurrentWidget(self.processing)

    # ----------------------------------------------------------------- busy
    busy = 0

    def set_busy(self, busy, text="Working..."):
        self.busy = max(self.busy + (1 if busy else -1), 0)
        self.status.setText(text if busy else "Ready")
        self.progress.setVisible(busy)
        self.progress.setRange(0, 0)
        QApplication.setOverrideCursor(Qt.BusyCursor) if busy else QApplication.restoreOverrideCursor()

    def show_progress(self, i, n, msg):
        self.progress.setRange(0, max(n, 1))
        self.progress.setValue(i)
        self.status.setText(f"{msg} ({i}/{n})")

    # ----------------------------------------------------------------- project
    def save_project(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save project", "project.nmrproj", "nmrmetab project (*.nmrproj)")
        if path:
            self.state.config.processing = self.processing.config()
            skipped = self.state.save(path)
            self.status.setText(f"Saved {path}")
            if skipped:
                QMessageBox.warning(self, "Save project", "Saved, but these items could not be stored and will be "
                                    "missing when the project is reopened:\n\n" + "\n".join(skipped[:15]))

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open project", "", "nmrmetab project (*.nmrproj)")
        if not path:
            return
        from ..core.project_io import LegacyProjectError
        try:
            self.state.load(path)
        except LegacyProjectError:
            ans = QMessageBox.warning(
                self, "Older project file",
                f"{Path(path).name} was saved by an older nmrmetab version in a format that can run code when "
                "it is opened.\n\nOpen it only if you created this file yourself. After opening, save it again "
                "to convert it to the new safe format.\n\nOpen it?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
            self.state.load(path, allow_legacy=True)
        except (ValueError, KeyError, OSError) as exc:
            QMessageBox.critical(self, "Open project", f"Could not open {Path(path).name}:\n{exc}")
            return
        s = self.state.signals
        s.experiments_changed.emit(); s.spectra_changed.emit(); s.tables_changed.emit()
        s.library_changed.emit()
        self.status.setText(f"Opened {Path(path).name}")

    def closeEvent(self, ev):
        self.settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(ev)


def main(argv=None) -> int:
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName("nmrmetab")
    app.setStyle("Fusion")
    from .common import apply_ui_theme, install_wheel_guard
    install_wheel_guard(app)
    apply_ui_theme(app, QSettings("nmrmetab", "nmrmetab").value("ui_theme", "Soft (default)"))
    try:
        from importlib import resources
        from PySide6.QtGui import QIcon
        app.setWindowIcon(QIcon(str(resources.files("nmrmetab") / "data" / "icon.png")))
    except Exception:
        pass
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
