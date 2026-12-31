"""nmrmetab desktop application (PySide6)."""
from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, QtMsgType, QTimer, Signal, qInstallMessageHandler
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import (QApplication, QDockWidget, QFileDialog, QLabel, QMainWindow,
                               QMessageBox, QPlainTextEdit, QProgressBar, QStackedWidget, QTabWidget,
                               QToolBar, QToolButton, QVBoxLayout, QWidget)

from .. import __version__, errorlog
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


class _LogSignal(QObject):
    line = Signal(str)


class QtLogHandler(logging.Handler):
    """Log lines may come from any thread; widgets may only be touched by the
    user-interface thread, so each line travels through a queued signal."""

    def __init__(self, widget):
        super().__init__()
        self.sig = _LogSignal()
        widget.setMaximumBlockCount(5000)
        self.sig.line.connect(widget.appendPlainText, Qt.QueuedConnection)

    def emit(self, record):
        try:
            self.sig.line.emit(self.format(record))
        except RuntimeError:  # the window was closed: detach
            logging.getLogger("nmrmetab").removeHandler(self)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"nmrmetab {__version__} — NMR metabolomics")
        from .launch import app_icon
        self.setWindowIcon(app_icon())
        self.setAcceptDrops(True)
        from .convert_dialog import load_msconvert_setting
        load_msconvert_setting()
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
        self.cancel_btn = QToolButton()
        self.cancel_btn.setText("Stop analysis")
        self.cancel_btn.clicked.connect(self.cancel_running)
        self.cancel_btn.hide()
        self.statusBar().addPermanentWidget(self.cancel_btn)
        self.err_btn = QToolButton()
        self.err_btn.setToolTip("errors recorded since the program was started - click to open the error log")
        self.err_btn.clicked.connect(lambda: self.show_error_log())
        self.err_btn.hide()
        self.statusBar().addPermanentWidget(self.err_btn)
        self.new_errors = 0
        self.error_window = None
        from .errorlog_window import RecordBridge
        self.bridge = RecordBridge(self)
        self.bridge.added.connect(self._on_record, Qt.QueuedConnection)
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

    def open_repository(self):
        from .repo_window import RepositoryWindow
        if getattr(self, "repo_win", None) is None:
            self.repo_win = RepositoryWindow(self)
        self.repo_win.show()
        self.repo_win.raise_()

    # ----------------------------------------------------------------- menus
    def _menus(self):
        mb = self.menuBar()
        f = mb.addMenu("&File")
        self._act(f, "Open data folder...", self.samples.open_folder, QKeySequence.Open)
        self._act(f, "Add spectrum files...", self.samples.add_files)
        self._act(f, "Open GC-MS runs (mzML / mzXML / netCDF)...",
                  lambda: (self.go("gcms"), self.gcms.open_files()))
        self._act(f, "MS File Converter (raw -> mzML / mzXML / netCDF / CSV)...",
                  lambda: self.gcms.convert_files())
        self._act(f, "Published datasets (MetaboLights / Zenodo)...", self.open_repository)
        self._act(f, "GC-MS spectrum viewer (Thermo-style)...", lambda: self.gcms.view_spectra([]))
        f.addSeparator()
        self._act(f, "Create desktop && Start-menu shortcut", self.create_shortcuts)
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
        from .common import WINDOW_COLOURS
        WINDOW_COLOURS["on"] = self.settings.value("window_colours", "true") == "true"
        wc = self._act(v, "Colour each window differently", self.set_window_colours)
        wc.setCheckable(True)
        wc.setChecked(WINDOW_COLOURS["on"])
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
        self._act(h, "Error log...", lambda: self.show_error_log(), "Ctrl+L")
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
                               f"<span style='color:#6E6457'>   {sub}</span>")
        self.ws_header.setStyleSheet(f"background:{bg};border-radius:8px;padding:6px 12px;")
        self._tint()

    def _tint(self):
        """Give the start page, the workspace (by data type) and the results page
        their own colours; the Samples panel follows the workspace."""
        from .common import window_stylesheet
        theme = self.settings.value("ui_theme", "Soft (default)")
        self.home.setStyleSheet(window_stylesheet("home", theme))
        self.results.setStyleSheet(window_stylesheet("results", theme))
        ws = window_stylesheet(self.mode or "1h", theme)
        self.workspace.setStyleSheet(ws)
        self.dock.setStyleSheet(ws)

    def set_window_colours(self, on):
        from .common import WINDOW_COLOURS
        WINDOW_COLOURS["on"] = bool(on)
        self.settings.setValue("window_colours", "true" if on else "false")
        self._tint()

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
        self._tint()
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

    def set_busy(self, busy, text="Working...", cursor=True):
        """``cursor=False``: work in another process - the window stays fully usable."""
        from .process_runner import RUNNING
        self.busy = max(self.busy + (1 if busy else -1), 0)
        if busy:
            self.status.setText(text)
            self.progress.setRange(0, 0)
        elif not self.busy:
            self.status.setText("Ready")
        self.progress.setVisible(self.busy > 0)
        self.cancel_btn.setVisible(bool(RUNNING))
        if cursor:
            QApplication.setOverrideCursor(Qt.BusyCursor) if busy else QApplication.restoreOverrideCursor()

    def cancel_running(self):
        from .process_runner import RUNNING
        for r in list(RUNNING):
            r.cancel()

    # ----------------------------------------------------------------- error log
    def show_error_log(self):
        from .errorlog_window import ErrorLogWindow
        if self.error_window is None:
            self.error_window = ErrorLogWindow(self)
        self.error_window.reload()
        self.error_window.show(); self.error_window.raise_(); self.error_window.activateWindow()
        self.new_errors = 0
        self.err_btn.hide()

    def _on_record(self, rec):
        self.new_errors += 1
        self.err_btn.setText(f"{self.new_errors} new error{'s' if self.new_errors > 1 else ''}")
        self.err_btn.show()
        if self.error_window is not None and self.error_window.isVisible():
            self.error_window.reload()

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

    def open_project(self, path=None):
        if not path:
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

    # ------------------------------------------------------------ files: drop / command line
    NMR_FILE_EXT = {".dx", ".jdx", ".jcamp", ".fid", ".ft", ".ft1", ".ft2", ".txt"}
    GC_FILE_EXT = {".cdf", ".nc", ".mzml", ".mzxml", ".raw", ".wiff"}

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dragMoveEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        paths = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
        ev.acceptProposedAction()
        if paths:
            self.open_paths(paths)

    @classmethod
    def classify_path(cls, path, mode=None) -> str:
        """'project' | 'gcms' | 'nmr' | 'nmr-folder' | 'table' | '' for a dropped / passed path."""
        p = Path(path)
        ext = p.suffix.lower()
        if ext == ".nmrproj":
            return "project"
        if p.is_dir():
            if ext in (".d", ".raw"):
                return "gcms"
            names = {c.name.lower() for c in p.iterdir()} if p.exists() else set()
            if names & {"fid", "ser", "acqus", "procpar"}:
                return "nmr-folder"
            try:
                from ..gcms.io import find_gcms_files
                head = [f for f in p.rglob("*") if f.suffix.lower() in cls.GC_FILE_EXT or
                        (f.is_dir() and f.suffix.lower() == ".d")][:1]
                if head and not any(p.rglob("acqus")):
                    return "gcms"
            except Exception:
                pass
            return "nmr-folder"
        if ext in cls.GC_FILE_EXT:
            return "gcms"
        if ext in (".csv", ".xlsx"):
            return "gcms" if mode == "gcms" and ext == ".csv" else "table"
        if ext in cls.NMR_FILE_EXT:
            return "nmr"
        return ""

    def open_paths(self, paths):
        """Open dropped / command-line paths by type: projects, GC-MS runs (open or
        vendor raw - converted with msconvert), NMR folders and spectrum files,
        feature tables (-> Statistics)."""
        kinds = {}
        for p in paths:
            kinds.setdefault(self.classify_path(p, self.mode), []).append(p)
        if kinds.get("project"):
            self.open_project(kinds["project"][0])
        if kinds.get("gcms"):
            files = []
            from ..gcms.io import find_gcms_files
            for p in kinds["gcms"]:
                files += [str(f) for f in find_gcms_files(p)]
            self.go("gcms")
            if files:
                self.gcms._add_paths(files)
        nmr_dirs = kinds.get("nmr-folder", [])
        for d in nmr_dirs:
            from ..core.io import find_experiments
            from .common import run_async
            run_async(self, find_experiments, d, on_done=self.samples._add_found, busy_text="Scanning folder...")
        if kinds.get("nmr"):
            self.samples._add_found([{"path": f, "format": "file", "ndim": 1, "experiment": "1H-1D", "pulprog": "",
                                      "sample_id": Path(f).stem, "has_pdata": False} for f in kinds["nmr"]])
        if nmr_dirs or kinds.get("nmr"):
            self.go("1h")
        for t in kinds.get("table", []):
            self.stats.load_table(t)
            self.go(self.mode if self.mode in ("1h", "2d", "gcms") else "1h", self.stats)
        if kinds.get(""):
            self.status.setText("Not recognised: " + ", ".join(Path(p).name for p in kinds[""][:3]))

    def offer_shortcuts(self):
        self.settings.setValue("shortcut_offered", "true")
        ans = QMessageBox.question(
            self, "nmrmetab", "Create a desktop and Start-menu shortcut for nmrmetab?\n\n(Do not copy "
            "nmrmetab.exe on its own - it needs the _internal folder next to it. Shortcuts can also be made "
            "later from File > Create desktop & Start-menu shortcut.)", QMessageBox.Yes | QMessageBox.No)
        if ans == QMessageBox.Yes:
            self.create_shortcuts()

    def create_shortcuts(self):
        from .shortcuts import create_shortcuts
        try:
            made = create_shortcuts()
        except Exception as exc:
            QMessageBox.warning(self, "Shortcuts", f"Could not create the shortcuts:\n{exc}")
            return
        QMessageBox.information(self, "Shortcuts", "Created:\n" + "\n".join(str(m) for m in made) +
                                "\n\nUse these shortcuts instead of copying nmrmetab.exe - the exe needs the "
                                "_internal folder next to it.")

    def closeEvent(self, ev):
        from .process_runner import RUNNING, stop_all
        if RUNNING:
            ans = QMessageBox.question(self, "nmrmetab", "An analysis is still running. Stop it and quit?",
                                       QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                ev.ignore()
                return
            stop_all()
        self.bridge.close()
        self.settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(ev)


def _qt_message(kind, ctx, msg):
    """Messages of the Qt library itself: serious ones go to the error log."""
    if kind in (QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
        errorlog.record(msg, operation="user interface (Qt)", kind="QtCritical",
                        source=f"{ctx.file}:{ctx.line}" if ctx.file else "")
    elif kind == QtMsgType.QtWarningMsg:
        logging.getLogger("nmrmetab").info("Qt: %s", msg)


def main(argv=None, splash=None, files=None) -> int:
    from .launch import _set_app_id, app_icon
    _set_app_id()
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName("nmrmetab")
    app.setStyle("Fusion")
    from .common import apply_ui_theme, install_wheel_guard
    install_wheel_guard(app)
    apply_ui_theme(app, QSettings("nmrmetab", "nmrmetab").value("ui_theme", "Soft (default)"))
    app.setWindowIcon(app_icon())
    qInstallMessageHandler(_qt_message)
    w = MainWindow()
    w.show()
    from ..procs import remove_stale_folders
    threading.Thread(target=remove_stale_folders, daemon=True).start()
    dog = errorlog.FreezeWatchdog()
    beat = QTimer(w)
    beat.timeout.connect(dog.beat)
    beat.start(500)
    dog.beat()
    dog.start()
    old = [r for r in errorlog.read_records(limit=5, level="crash") if r.get("pid") == os.getpid()]
    if old:
        w._on_record(old[0])
    if splash is not None:
        splash.finish(w)
    if files:
        QTimer.singleShot(300, lambda: w.open_paths(files))
    if getattr(sys, "frozen", False) and sys.platform.startswith("win") and \
            w.settings.value("shortcut_offered", "false") != "true":
        QTimer.singleShot(1500, w.offer_shortcuts)
    code = app.exec()
    dog.stop()
    errorlog.end_session()
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
