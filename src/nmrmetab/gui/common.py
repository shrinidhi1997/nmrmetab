"""Shared GUI building blocks: background workers, table models, plots, forms."""
from __future__ import annotations

import logging
import traceback

import numpy as np
import pandas as pd
import pyqtgraph as pg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSpinBox, QTableView, QVBoxLayout, QWidget)

from .. import errorlog  # noqa: E402

pg.setConfigOptions(antialias=True, background="w", foreground="k")
log = logging.getLogger("nmrmetab")

SPECTRUM_COLOR = {"main": "#3B6EA5"}   # main spectrum trace (changes with the UI theme)
GROUP_OVERRIDES: dict = {}  # group name -> colour chosen in the Colours dialog
GROUP_COLORS = ["#2a6fdb", "#e4572e", "#17a398", "#f3a712", "#8e44ad", "#6c757d", "#c0392b",
                "#27ae60", "#d35400", "#2c3e50"]


# ------------------------------------------------------------------- workers
class WorkerSignals(QObject):
    finished = Signal(object)
    error = Signal(str)
    progress = Signal(int, int, str)


class Worker(QRunnable):
    """Run ``fn(*args, progress=cb, **kw)`` in the thread pool."""

    def __init__(self, fn, *args, use_progress=False, operation="", **kw):
        super().__init__()
        self.operation = operation
        self.fn, self.args, self.kw = fn, args, kw
        self.signals = WorkerSignals()
        self.use_progress = use_progress

    def run(self):
        try:
            if self.use_progress:
                self.kw["progress"] = lambda i, n, m: self.signals.progress.emit(i, n, str(m))
            res = self.fn(*self.args, **self.kw)
        except Exception as exc:  # pragma: no cover - surfaced to UI
            errorlog.record(exc, operation=self.operation)
            self.signals.error.emit(f"{exc}\n\n{traceback.format_exc()}")
            return
        self.signals.finished.emit(res)


_ACTIVE: set = set()  # keep Python references alive until the worker reports back


def run_async(parent, fn, *args, on_done=None, progress=False, busy_text="Working...", **kw):
    """Start a worker; shows status text and routes errors to a message box and the
    error log. A long task (``progress``) that is still running is not started twice."""
    key = (id(parent), getattr(fn, "__code__", None) or getattr(getattr(fn, "__func__", None), "__code__", fn))
    win = parent.window()
    if progress:
        for old in _ACTIVE:
            if old.key == key:
                if hasattr(win, "status"):
                    win.status.setText(f"{busy_text} is already running - please wait")
                return old
    w = Worker(fn, *args, use_progress=progress, operation=busy_text.rstrip(". "), **kw)
    w.key = key if progress else None
    w.setAutoDelete(False)
    _ACTIVE.add(w)
    if hasattr(win, "set_busy"):
        win.set_busy(True, busy_text)
        w.signals.progress.connect(lambda i, n, m: win.show_progress(i, n, m))

    def done(res):
        _ACTIVE.discard(w)
        if hasattr(win, "set_busy"):
            win.set_busy(False)
        if on_done:
            try:
                on_done(res)
            except Exception as exc:
                errorlog.record(exc, operation=w.operation + " (showing the result)")
                error_box(parent, f"{exc}\n\n{traceback.format_exc()}")

    def err(msg):
        _ACTIVE.discard(w)
        if hasattr(win, "set_busy"):
            win.set_busy(False)
        error_box(parent, msg)

    w.signals.finished.connect(done)
    w.signals.error.connect(err)
    QThreadPool.globalInstance().start(w)
    return w


def error_box(parent, msg):
    short = msg.split("\n\n")[0]
    box = QMessageBox(QMessageBox.Warning, "nmrmetab", short, parent=parent)
    if "\n\n" in msg:
        box.setDetailedText(msg)
    win = parent.window() if parent is not None else None
    show = box.addButton("Open error log", QMessageBox.ActionRole) \
        if "\n\n" in msg and hasattr(win, "show_error_log") else None
    box.addButton(QMessageBox.Ok)
    box.exec()
    if show is not None and box.clickedButton() is show:
        win.show_error_log()


# --------------------------------------------------------------- table model
class PandasModel(QAbstractTableModel):
    def __init__(self, df: pd.DataFrame | None = None, editable_cols: set | None = None,
                 float_fmt="{:.4g}"):
        super().__init__()
        self._df = df if df is not None else pd.DataFrame()
        self.editable = editable_cols or set()
        self.float_fmt = float_fmt

    def set_frame(self, df: pd.DataFrame):
        self.beginResetModel()
        self._df = df.copy() if df is not None else pd.DataFrame()
        self.endResetModel()

    @property
    def frame(self) -> pd.DataFrame:
        return self._df

    def rowCount(self, parent=QModelIndex()):
        return len(self._df)

    def columnCount(self, parent=QModelIndex()):
        return self._df.shape[1]

    def data(self, idx, role=Qt.DisplayRole):
        if not idx.isValid():
            return None
        v = self._df.iat[idx.row(), idx.column()]
        if role in (Qt.DisplayRole, Qt.EditRole):
            if isinstance(v, (float, np.floating)):
                return "" if pd.isna(v) else self.float_fmt.format(v)
            return str(v)
        if role == Qt.BackgroundRole and self._df.columns[idx.column()] in ("confidence", "category"):
            try:
                c = float(self._df["confidence"].iat[idx.row()])
            except Exception:
                return None
            from PySide6.QtGui import QColor
            return QColor("#d8f3dc") if c >= 0.8 else QColor("#fff3bf") if c >= 0.5 else QColor("#ffe3e3")
        return None

    def headerData(self, s, orient, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orient == Qt.Horizontal:
            return str(self._df.columns[s])
        return str(self._df.index[s])

    def flags(self, idx):
        f = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        if self._df.columns[idx.column()] in self.editable:
            f |= Qt.ItemIsEditable
        return f

    def setData(self, idx, value, role=Qt.EditRole):
        if role != Qt.EditRole:
            return False
        col = self._df.columns[idx.column()]
        old = self._df.iat[idx.row(), idx.column()]
        try:
            if isinstance(old, (float, np.floating)) or (isinstance(old, (int, np.integer)) and not isinstance(old, bool)):
                value = float(value) if value != "" else np.nan
        except ValueError:
            pass
        self._df[col] = self._df[col].astype(object)
        self._df.iat[idx.row(), idx.column()] = value
        self.dataChanged.emit(idx, idx)
        return True

    def sort(self, column, order=Qt.AscendingOrder):
        if self._df.empty:
            return
        self.layoutAboutToBeChanged.emit()
        col = self._df.columns[column]
        self._df = self._df.sort_values(col, ascending=order == Qt.AscendingOrder, kind="mergesort")
        self.layoutChanged.emit()


def make_table(model: PandasModel, sortable=True) -> QTableView:
    t = QTableView()
    t.setModel(model)
    t.setSortingEnabled(sortable)
    t.setSelectionBehavior(QTableView.SelectRows)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
    t.horizontalHeader().setStretchLastSection(True)
    t.verticalHeader().setDefaultSectionSize(22)
    t.setAlternatingRowColors(True)
    return t


# ------------------------------------------------------------------- results hub
class ResultsHub(QObject):
    """Collects every graph produced anywhere in the app for the Results screen.

    Each item keeps a screen rendering (PNG) and a pickled copy of the figure so
    it can be saved later at full resolution in any format, even after the tab
    that drew it has redrawn something else."""
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.items: list = []

    def publish(self, source: str, key: str, fig, title: str | None = None):
        import io
        import pickle
        import time
        if fig is None or not fig.axes:
            return
        title = title or _figure_title(fig) or key
        buf = io.BytesIO()
        try:
            fig.savefig(buf, format="png", dpi=110)
        except Exception as exc:  # pragma: no cover - never break the calling tab
            log.warning("could not render figure for Results: %s", exc)
            return
        try:
            pk = pickle.dumps(fig)
        except Exception:
            pk = None
        item = {"source": source, "key": key, "title": title, "png": buf.getvalue(), "fig": pk,
                "time": time.strftime("%H:%M:%S")}
        for i, it in enumerate(self.items):
            if it["source"] == source and it["key"] == key:
                self.items[i] = item
                break
        else:
            self.items.append(item)
        self.changed.emit()

    def remove(self, item):
        if item in self.items:
            self.items.remove(item)
            self.changed.emit()

    def clear(self, source: str | None = None):
        self.items = [it for it in self.items if source is not None and it["source"] != source]
        self.changed.emit()

    def sources(self) -> list:
        return list(dict.fromkeys(it["source"] for it in self.items))

    @staticmethod
    def figure(item):
        import pickle
        return pickle.loads(item["fig"]) if item.get("fig") else None


def _figure_title(fig) -> str:
    st = fig._suptitle.get_text() if getattr(fig, "_suptitle", None) is not None else ""
    if st:
        return st
    for a in fig.axes:
        if a.get_title():
            return a.get_title()
    return ""


_HUB: list = []


def results_hub() -> ResultsHub:
    if not _HUB:
        _HUB.append(ResultsHub())
    return _HUB[0]


# ------------------------------------------------------------------- plots
class SpectrumPlot(pg.PlotWidget):
    """Fast 1D spectrum plot with reversed ppm axis, crosshair and region tool."""

    def __init__(self, parent=None, xlabel="chemical shift (ppm)"):
        super().__init__(parent)
        self.getPlotItem().invertX(True)
        self.setLabel("bottom", xlabel)
        self.showGrid(x=False, y=False)
        self.addLegend(offset=(-10, 10), labelTextSize="8pt")
        self.setXRange(-0.5, 10.0, padding=0)
        self.region = pg.LinearRegionItem(values=(1.0, 1.5), brush=(42, 111, 219, 40))
        self.region.setZValue(10)
        self.region.hide()
        self.addItem(self.region)
        self._label = pg.TextItem(anchor=(1, 0), color="#555")
        self._label.setParentItem(self.getPlotItem())
        self._label.setPos(self.width() - 10, 5)
        self.scene().sigMouseMoved.connect(self._moved)

    def _moved(self, pos):
        vb = self.getPlotItem().vb
        if self.sceneBoundingRect().contains(pos):
            p = vb.mapSceneToView(pos)
            self._label.setText(f"{p.x():.4f} ppm   {p.y():.4g}")
            self._label.setPos(self.width() - 10, 5)

    def clear_curves(self):
        self.getPlotItem().enableAutoRange(axis="x", enable=False)
        for it in list(self.getPlotItem().listDataItems()):
            self.removeItem(it)
        if self.getPlotItem().legend:
            self.getPlotItem().legend.clear()

    def plot_curve(self, x, y, color="k", name=None, width=1.0, fill=None, style=None):
        if color in ("k", "black"):
            color = SPECTRUM_COLOR["main"]
        pen = pg.mkPen(color=color, width=width, style=style or Qt.SolidLine)
        kw = {"pen": pen, "name": name}
        if fill is not None:
            kw.update(fillLevel=0, brush=pg.mkBrush(fill))
        step = max(1, len(x) // 60000)  # keep it snappy for big spectra
        return self.plot(np.asarray(x)[::step], np.asarray(y)[::step], **kw)

    def robust_yrange(self, x, y, ignore=((4.4, 5.2), (-0.3, 0.3)), pct=99.95):
        """Scale the y axis to the metabolite signals, ignoring water/DSS."""
        x = np.asarray(x); y = np.asarray(y, float)
        m = np.ones(x.size, bool)
        for lo, hi in ignore:
            m &= ~((x >= lo) & (x <= hi))
        if m.sum() < 10:
            m[:] = True
        top = float(np.percentile(y[m], pct)) if m.any() else float(np.max(y))
        mx = float(np.max(y[m]))
        top = max(top, 0.25 * mx)
        self.setYRange(-0.05 * top, 1.15 * top, padding=0)

    def show_region(self, lo, hi):
        self.region.setRegion((lo, hi))
        self.region.show()

    def region_values(self):
        lo, hi = self.region.getRegion()
        return min(lo, hi), max(lo, hi)

    def view_range_ppm(self):
        (x0, x1), _ = self.getPlotItem().vb.viewRange()
        return min(x0, x1), max(x0, x1)


class MplCanvas(QWidget):
    """Matplotlib figure + navigation toolbar."""

    def __init__(self, parent=None, size=(8, 5)):
        super().__init__(parent)
        self.figure = Figure(figsize=size, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas)

    publish_as: str | None = None   # Results-screen source name (None = do not publish)

    def draw_with(self, fn, *args, **kw):
        fn(*args, fig=self.figure, **kw)
        self.canvas.draw_idle()
        self.publish(getattr(fn, "__name__", "figure"))

    def publish(self, key: str, title: str | None = None):
        """Copy the current figure to the Results screen (debounced: rapid
        redraws, e.g. while a slider moves, produce a single copy)."""
        if not self.publish_as:
            return
        from PySide6.QtCore import QTimer
        self._pending = (key, title)
        if getattr(self, "_pub_timer", None) is None:
            self._pub_timer = QTimer(self)
            self._pub_timer.setSingleShot(True)
            self._pub_timer.timeout.connect(self._do_publish)
        self._pub_timer.start(600)

    def _do_publish(self):
        key, title = getattr(self, "_pending", (None, None))
        if key is not None:
            results_hub().publish(self.publish_as, key, self.figure, title)

    def save(self, parent=None):
        path, _ = QFileDialog.getSaveFileName(parent or self, "Save figure", "figure.png",
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;TIFF (*.tiff)")
        if path:
            self.figure.savefig(path, dpi=300)


# ------------------------------------------------------------------- forms
def combo(items, current=None, tooltip=None) -> QComboBox:
    c = QComboBox()
    c.addItems([str(i) for i in items])
    if current is not None and str(current) in [str(i) for i in items]:
        c.setCurrentText(str(current))
    if tooltip:
        c.setToolTip(tooltip)
    return c


def dspin(value=0.0, lo=-1e9, hi=1e9, step=0.1, decimals=3, tooltip=None, suffix="") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    if suffix:
        s.setSuffix(suffix)
    if tooltip:
        s.setToolTip(tooltip)
    s.setKeyboardTracking(False)
    return s


def ispin(value=0, lo=0, hi=10 ** 9, tooltip=None) -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(value)
    if tooltip:
        s.setToolTip(tooltip)
    s.setKeyboardTracking(False)
    return s


def check(text, value=False, tooltip=None) -> QCheckBox:
    c = QCheckBox(text)
    c.setChecked(value)
    if tooltip:
        c.setToolTip(tooltip)
    return c


def button(text, slot=None, tooltip=None) -> QPushButton:
    b = QPushButton(text)
    if slot:
        b.clicked.connect(slot)
    if tooltip:
        b.setToolTip(tooltip)
    return b


EXPLAIN_ON_CHANGE = {"on": True}   # balloon help when a setting is changed (Help menu toggle)


def _show_help(parent, title, text):
    box = QMessageBox(QMessageBox.Information, f"Help - {title}", text, parent=parent)
    box.exec()


def _balloon(widget, text):
    if not EXPLAIN_ON_CHANGE["on"] or not widget.isVisible():
        return
    from PySide6.QtWidgets import QToolTip
    QToolTip.showText(widget.mapToGlobal(widget.rect().bottomLeft()), text, widget, widget.rect(), 6000)


def _connect_change(widget, text):
    first = text.split("\n")[0]
    for sig in ("valueChanged", "currentTextChanged", "toggled", "editingFinished"):
        if hasattr(widget, sig):
            try:
                getattr(widget, sig).connect(lambda *a, w=widget: _balloon(w, first))
            except Exception:
                pass
            break


def help_button(title, text, parent=None) -> QPushButton:
    """Small round '?' button that pops up an explanation."""
    b = QPushButton("?")
    b.setFixedSize(20, 20)
    b.setToolTip(text.split("\n")[0])
    b.setStyleSheet("QPushButton{border-radius:10px;border:1px solid #C9BFAF;color:#6E6457;font-weight:bold;"
                    "background:#F6F3EE;padding:0} QPushButton:hover{background:#FBE6D6;color:#7A4A2A}")
    b.clicked.connect(lambda: _show_help(b.window(), title, text))
    return b


def with_help(widget, title, text):
    """Return a container with ``widget`` followed by a '?' help button."""
    if not text:
        return widget
    if not widget.toolTip():
        widget.setToolTip(text.split("\n")[0])
    _connect_change(widget, text)
    box = QWidget()
    h = QHBoxLayout(box)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(4)
    h.addWidget(widget, 1)
    h.addWidget(help_button(title, text))
    return box


def group(title, rows: list, form=True) -> QGroupBox:
    """Group box; every setting with a help text gets a '?' button."""
    from .helptext import help_for
    g = QGroupBox(title)

    def wrap(lab, w):
        if isinstance(w, QWidget) and not isinstance(w, QPushButton):
            key = lab if isinstance(lab, str) else (w.text() if isinstance(w, QCheckBox) else None)
            txt = help_for(title, key)
            if txt is None and isinstance(w, QCheckBox):
                txt = help_for(title, w.text())
            if txt:
                return with_help(w, key or title, txt)
        return w

    if form:
        lay = QFormLayout(g)
        lay.setLabelAlignment(Qt.AlignRight)
        for r in rows:
            if isinstance(r, tuple):
                lab, w = r
                if isinstance(lab, QCheckBox):
                    lab = wrap(None, lab)
                lay.addRow(lab, wrap(lab if isinstance(lab, str) else None, w))
            else:
                lay.addRow(wrap(None, r) if isinstance(r, QCheckBox) else r)
    else:
        lay = QVBoxLayout(g)
        for r in rows:
            if isinstance(r, QWidget):
                lay.addWidget(wrap(None, r) if isinstance(r, QCheckBox) else r)
            else:
                lay.addLayout(r)
    return g


def hbox(*widgets, stretch=True) -> QHBoxLayout:
    h = QHBoxLayout()
    for w in widgets:
        if isinstance(w, QWidget):
            h.addWidget(w)
        elif w is None:
            h.addStretch(1)
        else:
            h.addLayout(w)
    if stretch:
        h.addStretch(1)
    return h


def save_table(parent, df: pd.DataFrame, default="table.csv"):
    if df is None or df.empty:
        error_box(parent, "Nothing to export yet.")
        return
    path, _ = QFileDialog.getSaveFileName(parent, "Export table", default,
                                          "CSV (*.csv);;Excel (*.xlsx);;Tab-separated (*.tsv)")
    if path:
        from ..core.export import table_to_file
        table_to_file(df, path)


def parse_regions(text: str) -> list[tuple]:
    """'0.5-1.2, -0.3-0.3, 3 to 3.1' -> [(0.5, 1.2), (-0.3, 0.3), (3.0, 3.1)]"""
    import re
    num = r"(-?\d*\.?\d+)"
    pairs = re.findall(num + r"\s*(?:to|:|\.\.|-)\s*" + num, text)
    return [(float(a), float(b)) for a, b in pairs]


class LineEditRegions(QLineEdit):
    def __init__(self, regions=None, tooltip="comma-separated ppm ranges, e.g. 4.4-5.2, -0.3-0.3"):
        super().__init__()
        self.set_regions(regions or [])
        self.setToolTip(tooltip)

    def set_regions(self, regions):
        self.setText(", ".join(f"{a:g}-{b:g}" for a, b in regions))

    def regions(self):
        try:
            return parse_regions(self.text())
        except Exception:
            return []


def label(text, bold=False, wrap=True) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(wrap)
    if bold:
        f = lab.font()
        f.setBold(True)
        lab.setFont(f)
    return lab


# ------------------------------------------------------------------- wheel guard
class WheelGuard(QObject):
    """Stop the mouse wheel from changing drop-down lists, spin boxes and sliders
    while the page is being scrolled. Drop-downs never react to the wheel;
    spin boxes / sliders only after they were clicked (have keyboard focus).
    The wheel event is passed on to the surrounding scroll area instead."""

    def eventFilter(self, obj, ev):
        from PySide6.QtCore import QEvent
        from PySide6.QtWidgets import QAbstractScrollArea, QAbstractSpinBox, QApplication, QSlider
        if ev.type() != QEvent.Wheel or not isinstance(obj, QWidget):
            return False
        is_combo = isinstance(obj, QComboBox)
        is_spin = isinstance(obj, (QAbstractSpinBox, QSlider))
        if not (is_combo or is_spin):
            return False
        if is_spin and obj.hasFocus():
            return False
        if is_combo and obj.view().isVisible():  # popup list open: let it scroll
            return False
        p = obj.parentWidget()
        while p is not None and not isinstance(p, QAbstractScrollArea):
            p = p.parentWidget()
        if p is not None:
            QApplication.sendEvent(p.verticalScrollBar(), ev)
        return True


def install_wheel_guard(app):
    from PySide6.QtWidgets import QAbstractSpinBox, QSlider  # noqa: F401
    g = WheelGuard(app)
    app.installEventFilter(g)
    app._wheel_guard = g
    return g


# ------------------------------------------------------------------- UI themes
UI_THEMES = {
    "Soft (default)": {"bg": "#F8F7F4", "panel": "#FFFFFF", "text": "#34312C", "btn": "#EDEAE4",
                       "btn_text": "#45403A", "btn_border": "#D8D2C8", "hover": "#FBE6D6", "tab": "#F1EEE9",
                       "tab_sel": "#E4DED3", "tab_line": "#B9AD9A", "group": "#6E6457", "sel": "#E6E0D6",
                       "chunk": "#A9D6BC", "dock": "#EFEBE5"},
    "Sage & peach": {"bg": "#F6F9F6", "panel": "#FFFFFF", "text": "#2F3A33", "btn": "#E0EFE4",
                     "btn_text": "#2E4A38", "btn_border": "#BFDCC8", "hover": "#FBE3D2", "tab": "#EDF4EF",
                     "tab_sel": "#D4EBDC", "tab_line": "#8FC4A1", "group": "#5D8C6E", "sel": "#D4EBDC",
                     "chunk": "#F2C4A4", "dock": "#E4F1E8"},
    "Lavender": {"bg": "#F8F7FC", "panel": "#FFFFFF", "text": "#322F3D", "btn": "#ECE7F7",
                 "btn_text": "#463C66", "btn_border": "#D6CCEE", "hover": "#FCE4EC", "tab": "#F1EEF8",
                 "tab_sel": "#E1D9F3", "tab_line": "#ADA0D8", "group": "#7466A8", "sel": "#E1D9F3",
                 "chunk": "#C9BEEA", "dock": "#EEEAF8"},
    "Warm sand": {"bg": "#FBF9F5", "panel": "#FFFFFF", "text": "#3A352E", "btn": "#F3EBDD",
                  "btn_text": "#5A4A30", "btn_border": "#E3D4BA", "hover": "#E3EEF7", "tab": "#F5F0E7",
                  "tab_sel": "#EADFCB", "tab_line": "#CDB38A", "group": "#97784A", "sel": "#EADFCB",
                  "chunk": "#CFE3C4", "dock": "#F2EBDF"},
    "Dark (soft)": {"bg": "#262A31", "panel": "#2E333B", "text": "#E3E6EB", "btn": "#3A4250",
                    "btn_text": "#E3E6EB", "btn_border": "#4A5364", "hover": "#5A4A44", "tab": "#323843",
                    "tab_sel": "#45536A", "tab_line": "#8FB0D8", "group": "#A9C4E6", "sel": "#45536A",
                    "chunk": "#7FAE91", "dock": "#353C48"},
    "Plain (system)": None,
}
DEFAULT_UI_THEME = "Soft (default)"

# Each window has its own (non-blue) colour: start = warm sand, 1H NMR = teal,
# 2D NMR = plum, GC-MS = amber, results = rose. Per window: pale background,
# soft fill (selected tab, pressed button), line (borders, scrollbars), text.
WINDOW_ACCENTS = {
    "home":    {"pale": "#F6F0E6", "soft": "#EADCC5", "line": "#C4A478", "text": "#76552A"},
    "1h":      {"pale": "#E6F4F1", "soft": "#C6E6DF", "line": "#5DAE9F", "text": "#2A6A5F"},
    "2d":      {"pale": "#F3EBF6", "soft": "#E2D0EA", "line": "#AC7DC2", "text": "#66407A"},
    "gcms":    {"pale": "#FDF1E2", "soft": "#F6DDBC", "line": "#DF9F55", "text": "#87531A"},
    "results": {"pale": "#FBEBED", "soft": "#F3D0D5", "line": "#D47F8B", "text": "#8A3A48"},
}
WINDOW_COLOURS = {"on": True}   # View > "Colour each window differently"

# gentle colours for the data-type workspaces (start screen cards, header strip)
MODE_COLORS = {k: (v["soft"], v["text"]) for k, v in WINDOW_ACCENTS.items()}


def window_stylesheet(mode: str, theme: str | None = None) -> str:
    """Stylesheet that tints one window (workspace / start / results page) in its
    own colour on top of the application theme."""
    a = WINDOW_ACCENTS.get(mode)
    if a is None or not WINDOW_COLOURS["on"]:
        return ""
    plain = theme == "Plain (system)"
    dark = bool(theme) and theme.startswith("Dark")
    lines = f"""
QScrollArea {{ border: 3px solid {a['line']}; border-radius: 8px; }}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{ background: {a['line']}; }}
QGroupBox::title {{ color: {a['line'] if dark else a['text']}; }}
QTabBar::tab:selected {{ border-bottom: 3px solid {a['line']}; }}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border: 1px solid {a['line']}; }}
"""
    if plain or dark:
        return lines
    return lines + f"""
QTabBar::tab:selected {{ background: {a['soft']}; color: {a['text']}; }}
QTabBar::tab:hover:!selected {{ background: {a['pale']}; }}
QPushButton {{ background: {a['pale']}; border: 1px solid {a['soft']}; color: {a['text']}; }}
QPushButton:hover {{ background: {a['soft']}; }}
QPushButton:pressed, QPushButton:checked {{ background: {a['soft']}; border-color: {a['line']}; }}
QPushButton:disabled {{ color: #A8A39B; background: #F1EEE9; }}
QHeaderView::section {{ background: {a['pale']}; }}
QTableView {{ selection-background-color: {a['soft']}; }}
QListWidget::item:selected {{ background: {a['soft']}; }}
QProgressBar::chunk {{ background: {a['line']}; }}
QGroupBox {{ border: 1px solid {a['soft']}; }}
QTabWidget::pane {{ border: 1px solid {a['soft']}; }}
"""

# soft "primary action" button (Run ...)
RUN_BUTTON_STYLE = ("QPushButton{background:#CFEBD8;color:#1F5A37;border:1px solid #A8D6B8;border-radius:8px;"
                    "font-weight:bold;font-size:11pt;padding:6px} QPushButton:hover{background:#FBE3D2;"
                    "color:#6B3D1E;border-color:#F0C7A8}")


def ui_stylesheet(name: str) -> str:
    t = UI_THEMES.get(name, UI_THEMES[DEFAULT_UI_THEME]) if name != "Plain (system)" else None
    if not t:
        return "QScrollArea { border: 3px solid #7A8899; border-radius: 6px; }"
    return f"""
QMainWindow, QDialog {{ background: {t['bg']}; }}
QWidget {{ color: {t['text']}; }}
QTabWidget::pane {{ border: 1px solid {t['tab']}; background: {t['panel']}; border-radius: 6px; }}
QTabBar::tab {{ background: {t['tab']}; color: {t['text']}; padding: 6px 14px; margin-right: 3px;
               border-top-left-radius: 7px; border-top-right-radius: 7px; border-bottom: 3px solid transparent; }}
QTabBar::tab:selected {{ background: {t['tab_sel']}; border-bottom: 3px solid {t['tab_line']}; font-weight: 600; }}
QTabBar::tab:hover:!selected {{ background: {t['hover']}; }}
QGroupBox {{ border: 1px solid {t['tab']}; border-radius: 8px; margin-top: 14px; padding-top: 6px;
            background: {t['panel']}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {t['group']};
                   font-weight: bold; }}
QPushButton {{ background: {t['btn']}; color: {t['btn_text']}; border: 1px solid {t['btn_border']};
              border-radius: 6px; padding: 5px 12px; }}
QPushButton:hover {{ background: {t['hover']}; }}
QPushButton:pressed, QPushButton:checked {{ background: {t['tab_sel']}; border-color: {t['tab_line']}; }}
QPushButton:disabled {{ color: #A0A7B4; background: {t['tab']}; }}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit {{ background: {t['panel']};
            border: 1px solid {t['btn_border']}; border-radius: 4px; padding: 2px 4px; color: {t['text']}; }}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border: 1px solid {t['tab_line']}; }}
QHeaderView::section {{ background: {t['tab']}; padding: 4px; border: none; font-weight: 600; }}
QTableView {{ gridline-color: {t['tab']}; selection-background-color: {t['sel']}; selection-color: {t['text']};
             alternate-background-color: {t['bg']}; background: {t['panel']}; }}
QListWidget {{ background: {t['panel']}; border: 1px solid {t['tab']}; border-radius: 6px; }}
QListWidget::item:selected {{ background: {t['sel']}; color: {t['text']}; }}
QProgressBar {{ border: 1px solid {t['tab']}; border-radius: 4px; text-align: center; }}
QProgressBar::chunk {{ background: {t['chunk']}; }}
QDockWidget::title {{ background: {t['dock']}; padding: 5px; }}
QToolBar {{ background: {t['panel']}; border: none; border-bottom: 1px solid {t['tab']}; spacing: 4px; padding: 3px; }}
QToolButton {{ border-radius: 6px; padding: 5px 12px; color: {t['btn_text']}; }}
QToolButton:hover {{ background: {t['hover']}; }}
QToolButton:checked {{ background: {t['tab_sel']}; font-weight: 600; }}
QMenuBar {{ background: {t['panel']}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {t['sel']}; color: {t['text']}; }}
QStatusBar {{ background: {t['tab']}; }}
QScrollArea {{ background: transparent; border: 3px solid {t['tab_line']}; border-radius: 8px; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ width: 14px; background: {t['tab']}; border-left: 1px solid {t['btn_border']}; }}
QScrollBar::handle:vertical {{ background: {t['tab_line']}; min-height: 30px; border-radius: 5px; margin: 2px; }}
QScrollBar:horizontal {{ height: 14px; background: {t['tab']}; }}
QScrollBar::handle:horizontal {{ background: {t['tab_line']}; min-width: 30px; border-radius: 5px; margin: 2px; }}
"""


def apply_ui_theme(app, name: str):
    if name not in UI_THEMES:
        name = DEFAULT_UI_THEME
    app.setStyleSheet(ui_stylesheet(name))
    dark = name.startswith("Dark")
    SPECTRUM_COLOR["main"] = "#A9C4E6" if dark else ("#3B6EA5" if UI_THEMES.get(name) else "#000000")
    pg.setConfigOptions(background="#2E333B" if dark else "w", foreground="#E3E6EB" if dark else "k")
    return name
