"""GC-MS spectrum viewer modelled on Thermo Xcalibur Qual Browser / FreeStyle.

* Raw data, never smoothed (optional boxcar smoothing, off by default).
* Chromatogram (TIC, base peak, mass range or XIC) on top, mass spectrum below.
* Relative abundance re-normalised to the largest peak in the visible window
  (NL shown), so zooming into a region shows its small peaks at full height;
  extra range magnification x2 ... x100.
* Peak-top RT labels and m/z labels like Xcalibur; downsampling keeps every
  peak top ("peak" mode), so nothing is hidden at any zoom level.
* Click the chromatogram for the spectrum at that time (arrow keys step scans);
  average a time range and subtract a background range; double-click a
  spectrum peak for its XIC; overlay several runs.
* Runs load in the background and only a few are kept in memory.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from .. import gcms
from ..gcms.rawview import RunArrays, chromatogram_labels, spectrum_labels
from .common import run_async, save_table

TRACE_COLORS = ["#000000", "#C0392B", "#1E8449", "#8E44AD", "#D35400", "#7B5A3C", "#B7950B", "#C2185B"]
OPEN_FILTER = ("GC-MS runs (*.mzML *.mzXML *.cdf *.CDF *.nc *.csv);;mzML / mzXML (*.mzML *.mzXML);;"
               "netCDF / AIA (*.cdf *.CDF *.nc);;All files (*)")
MAX_LOADED = 4
MAGNIFY = ["x1", "x2", "x5", "x10", "x20", "x50", "x100"]


def _sci(v: float) -> str:
    return f"{v:.2E}"


def _boxcar(y: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return y
    k = np.ones(n) / n
    return np.convolve(y, k, mode="same")


class SpectrumViewer(QWidget):
    def __init__(self, parent=None, paths=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("nmrmetab - GC-MS spectrum viewer")
        self.resize(1400, 900)
        self.setAcceptDrops(True)
        self.settings = QSettings("nmrmetab", "nmrmetab")
        self.paths: dict[str, str] = {}
        self.runs: OrderedDict[str, RunArrays] = OrderedDict()
        self.loading: set[str] = set()
        self.current: str | None = None
        self.scan = 0
        self.traces: dict[str, tuple] = {}     # sid -> (x, y raw)
        self.spec = (np.zeros(0), np.zeros(0))
        self._labels_c, self._labels_s = [], []

        # ---------------------------------------------------------------- left panel
        self.list = QListWidget(); self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.itemSelectionChanged.connect(self._selection_changed)
        b_open = QPushButton("Open runs..."); b_open.clicked.connect(self.open_files)
        b_rem = QPushButton("Remove"); b_rem.clicked.connect(self.remove_selected)
        self.trace = QComboBox(); self.trace.addItems(["TIC", "Base peak", "Mass range", "XIC (m/z)"])
        self.mzs = QLineEdit(); self.mzs.setPlaceholderText("e.g. 73, 147  (XIC)")
        self.tol = QDoubleSpinBox(); self.tol.setRange(0.001, 5); self.tol.setDecimals(3); self.tol.setValue(0.5)
        self.lo = QDoubleSpinBox(); self.lo.setRange(0, 1e5); self.lo.setValue(50)
        self.hi = QDoubleSpinBox(); self.hi.setRange(0, 1e5); self.hi.setValue(600)
        self.overlay = QCheckBox("Overlay all selected runs")
        self.relative = QCheckBox("Relative abundance (normalise to visible window)"); self.relative.setChecked(True)
        self.smooth = QSpinBox(); self.smooth.setRange(0, 51); self.smooth.setValue(0)
        self.smooth.setSpecialValueText("off (raw data)")
        self.smooth.setToolTip("boxcar smoothing points; off shows the raw trace exactly as acquired")
        self.mag = QComboBox(); self.mag.addItems(MAGNIFY)
        self.mag.setToolTip("range magnification: blow up small peaks (tall peaks go off scale)")
        self.lab_c = QSpinBox(); self.lab_c.setRange(0, 60); self.lab_c.setValue(12)
        self.lab_s = QSpinBox(); self.lab_s.setRange(0, 60); self.lab_s.setValue(12)
        self.avg = QCheckBox("Average over a time range (drag the green band)")
        self.bg = QCheckBox("Subtract background range (orange band)")
        self.dec = QSpinBox(); self.dec.setRange(0, 5); self.dec.setValue(1)
        self.dec.setToolTip("m/z decimals shown and used to merge points when averaging")
        b_reset = QPushButton("Reset zoom"); b_reset.clicked.connect(self.reset_zoom)
        b_exp_s = QPushButton("Export spectrum..."); b_exp_s.clicked.connect(self.export_spectrum)
        b_exp_c = QPushButton("Export chromatogram..."); b_exp_c.clicked.connect(self.export_chromatogram)
        b_copy = QPushButton("Copy spectrum"); b_copy.clicked.connect(self.copy_spectrum)

        g_runs = QGroupBox("Runs (drop files here)"); v = QVBoxLayout(g_runs)
        v.addWidget(self.list); v.addLayout(self._row(b_open, b_rem))
        g_tr = QGroupBox("Chromatogram"); f = QFormLayout(g_tr)
        f.addRow("trace", self.trace); f.addRow("XIC m/z", self.mzs); f.addRow("tolerance (+-)", self.tol)
        f.addRow("mass range", self._row(self.lo, QLabel("-"), self.hi))
        f.addRow(self.overlay); f.addRow(self.relative)
        f.addRow("smoothing", self.smooth); f.addRow("magnify", self.mag); f.addRow("peak labels", self.lab_c)
        g_sp = QGroupBox("Spectrum"); f2 = QFormLayout(g_sp)
        f2.addRow(self.avg); f2.addRow(self.bg); f2.addRow("m/z labels", self.lab_s); f2.addRow("m/z decimals", self.dec)
        self.table = QTableWidget(0, 3); self.table.setHorizontalHeaderLabels(["m/z", "intensity", "rel %"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        left = QWidget(); lv = QVBoxLayout(left)
        lv.addWidget(g_runs, 2); lv.addWidget(g_tr); lv.addWidget(g_sp)
        lv.addLayout(self._row(b_reset, b_copy)); lv.addLayout(self._row(b_exp_s, b_exp_c))
        lv.addWidget(self.table, 2)
        left.setMinimumWidth(330); left.setMaximumWidth(430)

        # ---------------------------------------------------------------- plots
        mono = QFont("Consolas", 9)
        self.head_c = QLabel(" "); self.head_c.setFont(mono)
        self.head_s = QLabel(" "); self.head_s.setFont(mono)
        self.cplot = pg.PlotWidget(background="w")
        self.splot = pg.PlotWidget(background="w")
        for p, xl in ((self.cplot, "Time (min)"), (self.splot, "m/z")):
            p.setLabel("bottom", xl)
            p.setLabel("left", "Relative Abundance")
            p.showGrid(x=False, y=False)
            p.getAxis("left").setPen("k"); p.getAxis("bottom").setPen("k")
            p.getAxis("left").setTextPen("k"); p.getAxis("bottom").setTextPen("k")
            vb = p.getViewBox()
            vb.setMouseMode(pg.ViewBox.RectMode)
            vb.setMouseEnabled(x=True, y=False)
            vb.disableAutoRange(pg.ViewBox.YAxis)
            p.setMenuEnabled(True)
        self.cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen("#C0392B", width=1))
        self.cplot.addItem(self.cursor, ignoreBounds=True)
        self.region = pg.LinearRegionItem(brush=QColor(46, 158, 91, 50))
        self.bgregion = pg.LinearRegionItem(brush=QColor(230, 126, 34, 50))
        for r in (self.region, self.bgregion):
            r.setVisible(False); self.cplot.addItem(r, ignoreBounds=True)
            r.sigRegionChangeFinished.connect(self.update_spectrum)
        self.stick = self.splot.plot([], [], pen=pg.mkPen("k", width=1), connect="pairs")
        self.prof = self.splot.plot([], [], pen=pg.mkPen("k", width=1))
        self.citems: list = []
        self.hint = QLabel("Click: spectrum at that time | drag: zoom time | right-click > View All or 'Reset zoom' | "
                           "Left/Right arrow: previous / next scan | double-click a spectrum peak: its XIC")
        self.hint.setStyleSheet("color:#555")
        right = QWidget(); rv = QVBoxLayout(right)
        sp = QSplitter(Qt.Vertical)
        wc = QWidget(); a = QVBoxLayout(wc); a.setContentsMargins(0, 0, 0, 0); a.addWidget(self.head_c); a.addWidget(self.cplot)
        ws = QWidget(); b = QVBoxLayout(ws); b.setContentsMargins(0, 0, 0, 0); b.addWidget(self.head_s); b.addWidget(self.splot)
        sp.addWidget(wc); sp.addWidget(ws); sp.setSizes([450, 400])
        rv.addWidget(sp, 1); rv.addWidget(self.hint)
        self.status = QLabel(" "); rv.addWidget(self.status)
        main = QSplitter(); main.addWidget(left); main.addWidget(right); main.setSizes([360, 1040])
        QVBoxLayout(self).addWidget(main)

        # ---------------------------------------------------------------- signals
        self._tc = QTimer(self, singleShot=True, interval=80); self._tc.timeout.connect(self._rescale_chrom)
        self._ts = QTimer(self, singleShot=True, interval=80); self._ts.timeout.connect(self._rescale_spec)
        self.cplot.getViewBox().sigXRangeChanged.connect(lambda *_: self._tc.start())
        self.splot.getViewBox().sigXRangeChanged.connect(lambda *_: self._ts.start())
        self.cplot.scene().sigMouseClicked.connect(self._chrom_clicked)
        self.splot.scene().sigMouseClicked.connect(self._spec_clicked)
        for w in (self.trace, self.mag):
            w.currentIndexChanged.connect(self.redraw)
        for w in (self.tol, self.lo, self.hi, self.smooth, self.lab_c):
            w.valueChanged.connect(self.redraw)
        self.mzs.editingFinished.connect(self.redraw)
        for w in (self.overlay, self.relative):
            w.toggled.connect(self.redraw)
        self.avg.toggled.connect(lambda on: (self.region.setVisible(on), self._place_regions(), self.update_spectrum()))
        self.bg.toggled.connect(lambda on: (self.bgregion.setVisible(on), self._place_regions(), self.update_spectrum()))
        for w in (self.lab_s, self.dec):
            w.valueChanged.connect(self.update_spectrum)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.step(-1))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.step(1))
        for p in paths or []:
            self.add_path(p)
        if self.list.count():
            self.list.setCurrentRow(0)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _row(*ws):
        h = QHBoxLayout(); h.setContentsMargins(0, 0, 0, 0)
        for w in ws:
            h.addWidget(w)
        return h

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        for u in ev.mimeData().urls():
            if u.isLocalFile():
                self.add_path(u.toLocalFile())
        ev.acceptProposedAction()
        if self.list.currentRow() < 0 and self.list.count():
            self.list.setCurrentRow(0)

    def add_path(self, p):
        from ..gcms.convert import is_vendor
        p = Path(p)
        files = gcms.find_gcms_files(p) if p.is_dir() and not is_vendor(p) else [p]
        for f in files:
            if is_vendor(f):
                self.status.setText(f"{f.name}: vendor raw file - convert it first with the MS File Converter.")
                continue
            sid, base, i = f.stem, f.stem, 2
            while sid in self.paths and self.paths[sid] != str(f):
                sid = f"{base}_{i}"; i += 1
            if sid in self.paths:
                continue
            self.paths[sid] = str(f)
            it = QListWidgetItem(sid); it.setToolTip(str(f)); self.list.addItem(it)

    def open_files(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "Open GC-MS runs", self.settings.value("viewer_dir", ""), OPEN_FILTER)
        if fs:
            self.settings.setValue("viewer_dir", str(Path(fs[0]).parent))
        for f in fs:
            self.add_path(f)
        if self.list.currentRow() < 0 and self.list.count():
            self.list.setCurrentRow(0)

    def remove_selected(self):
        for it in self.list.selectedItems():
            sid = it.text()
            self.paths.pop(sid, None); self.runs.pop(sid, None); self.traces.pop(sid, None)
            self.list.takeItem(self.list.row(it))
        self.redraw()

    def _selected(self) -> list[str]:
        sel = [it.text() for it in self.list.selectedItems()]
        if not sel and self.list.currentItem() is not None:
            sel = [self.list.currentItem().text()]
        return sel

    # ------------------------------------------------------------------ loading
    def _ensure(self, sids, then):
        need = [s for s in sids if s not in self.runs and s not in self.loading]
        if not need:
            if all(s in self.runs for s in sids):
                then()
            return
        self.loading.update(need)
        self.status.setText("Loading " + ", ".join(need) + " ...")

        def work(progress=None):
            out = {}
            for s in need:
                c = gcms.read_gcms(self.paths[s], sample_id=s)
                out[s] = RunArrays.from_chromatogram(c, self.paths[s])
                del c
            return out

        def done(out):
            for s, r in out.items():
                self.runs[s] = r
                self.loading.discard(s)
            keep = set(self._selected())
            while len(self.runs) > max(MAX_LOADED, len(keep)):
                old = next((k for k in self.runs if k not in keep), None)
                if old is None:
                    break
                self.runs.pop(old); self.traces.pop(old, None)
            self.status.setText(" ")
            then()

        w = run_async(self, work, on_done=done, busy_text="Loading runs...")
        w.signals.error.connect(lambda *_: (self.loading.difference_update(need), self.status.setText("load failed")))

    def _selection_changed(self):
        sel = self._selected()
        if not sel:
            return
        first = sel[0]
        if first != self.current:
            self.current = first
            self.scan = 0
        self._ensure(sel if self.overlay.isChecked() else [first], self.redraw_full)

    # ------------------------------------------------------------------ chromatogram
    def _trace_of(self, r: RunArrays) -> np.ndarray:
        t = self.trace.currentText()
        if t == "Base peak":
            y = r.bpc()
        elif t == "Mass range":
            y = r.tic(self.lo.value(), self.hi.value())
        elif t.startswith("XIC"):
            ms = self._mz_list()
            y = r.xic(ms, self.tol.value()) if ms else r.tic()
        else:
            y = r.tic()
        return _boxcar(y, self.smooth.value())

    def _mz_list(self):
        out = []
        for tok in self.mzs.text().replace(";", ",").split(","):
            try:
                out.append(float(tok))
            except ValueError:
                pass
        return out

    def redraw_full(self):
        self.redraw(reset=True)

    def redraw(self, *_, reset=False):
        sel = self._selected()
        sids = sel if self.overlay.isChecked() else sel[:1]
        sids = [s for s in sids if s in self.runs]
        missing = [s for s in (sel if self.overlay.isChecked() else sel[:1]) if s not in self.runs]
        if missing:
            self._ensure(missing, self.redraw)
        for it in self.citems:
            self.cplot.removeItem(it)
        self.citems, self.traces = [], {}
        for i, s in enumerate(sids):
            r = self.runs[s]
            y = self._trace_of(r)
            self.traces[s] = (r.rt_min, y)
            item = self.cplot.plot(r.rt_min, y, pen=pg.mkPen(TRACE_COLORS[i % len(TRACE_COLORS)], width=1),
                                   antialias=False)
            item.setDownsampling(auto=True, method="peak")     # every peak top kept at any zoom
            item.setClipToView(True)
            self.citems.append(item)
        if reset or not sids:
            self.reset_zoom()
        else:
            self._rescale_chrom()
        if self.current in self.runs:
            self._place_regions(only_if_unset=True)
            self.update_spectrum()

    def reset_zoom(self):
        xs = [x for x, _ in self.traces.values() if x.size]
        if xs:
            self.cplot.setXRange(min(float(x[0]) for x in xs), max(float(x[-1]) for x in xs), padding=0.01)
        sx, _ = self.spec
        if sx.size:
            self.splot.setXRange(max(0.0, float(sx.min()) - 5), float(sx.max()) + 5, padding=0)
        self._rescale_chrom(); self._rescale_spec()

    def _mag(self) -> float:
        return float(self.mag.currentText()[1:])

    def _rescale_chrom(self):
        for lab in self._labels_c:
            self.cplot.removeItem(lab)
        self._labels_c = []
        if not self.traces:
            self.head_c.setText(" ")
            return
        x0, x1 = self.cplot.getViewBox().viewRange()[0]
        rel = self.relative.isChecked()
        nls = []
        for item, (s, (x, y)) in zip(self.citems, self.traces.items()):
            k = (x >= x0) & (x <= x1)
            vmax = float(y[k].max()) if k.any() else float(y.max() if y.size else 1)
            vmax = vmax if vmax > 0 else 1.0
            nls.append((s, vmax))
            item.setData(x, y * 100.0 / vmax if rel else y)
        top = 100.0 if rel else max(v for _, v in nls)
        self.cplot.setYRange(0, top * 1.08 / self._mag(), padding=0)
        self.cplot.setLabel("left", "Relative Abundance" if rel else "Intensity")
        if self.lab_c.value() and self.traces:
            s0 = next(iter(self.traces))
            x, y = self.traces[s0]
            vmax = dict(nls)[s0]
            ys = y * 100.0 / vmax if rel else y
            for i in chromatogram_labels(x, y, x0, x1, self.lab_c.value(), 0.02 / self._mag()):
                t = pg.TextItem(f"{x[i]:.2f}", color="k", anchor=(0.5, 1.0))
                t.setFont(QFont("Arial", 8))
                t.setPos(float(x[i]), float(min(ys[i], top * 1.0 / self._mag())))
                self.cplot.addItem(t, ignoreBounds=True)
                self._labels_c.append(t)
        name = self.trace.currentText()
        if name.startswith("XIC") and self._mz_list():
            name = "m/z " + ", ".join(f"{m:g}" for m in self._mz_list()) + f" +-{self.tol.value():g}"
        elif name == "Mass range":
            name = f"m/z {self.lo.value():g}-{self.hi.value():g}"
        parts = [f"RT: {x0:.2f} - {x1:.2f}"] + [f"{s}  NL: {_sci(v)}  {name}" for s, v in nls[:4]]
        self.head_c.setText("   |   ".join(parts))

    def _place_regions(self, only_if_unset=False):
        r = self.runs.get(self.current)
        if r is None or r.n_scans == 0:
            return
        t = float(r.rt_min[min(self.scan, r.n_scans - 1)])
        if not only_if_unset or self.region.getRegion() == (0, 1):
            self.region.setRegion((t - 0.03, t + 0.03))
        if not only_if_unset or self.bgregion.getRegion() == (0, 1):
            self.bgregion.setRegion((t - 0.25, t - 0.15))

    def _chrom_clicked(self, ev):
        if ev.button() != Qt.LeftButton or self.current not in self.runs:
            return
        vb = self.cplot.getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        t = vb.mapSceneToView(ev.scenePos()).x()
        self.scan = self.runs[self.current].scan_at(t)
        if self.avg.isChecked():
            w = (self.region.getRegion()[1] - self.region.getRegion()[0]) / 2
            self.region.setRegion((t - w, t + w))
        self.update_spectrum()

    def step(self, d):
        r = self.runs.get(self.current)
        if r is None:
            return
        self.scan = int(np.clip(self.scan + d, 0, r.n_scans - 1))
        self.update_spectrum()

    # ------------------------------------------------------------------ spectrum
    def update_spectrum(self, *_):
        r = self.runs.get(self.current)
        if r is None or r.n_scans == 0:
            return
        dec = self.dec.value()
        if self.avg.isChecked():
            a, b = (r.scan_at(v) for v in self.region.getRegion())
            bg = tuple(r.scan_at(v) for v in self.bgregion.getRegion()) if self.bg.isChecked() else None
            m, y = r.average(a, b, bg, decimals=max(dec, 1) if not r.profile else 3)
            t0, t1 = r.rt_min[a], r.rt_min[b]
            what = f"{self.current}  RT: {t0:.3f}-{t1:.3f} min  AV: {b - a + 1} scans" + \
                   ("  (background subtracted)" if bg else "")
            self.cursor.setValue((t0 + t1) / 2)
        else:
            m, y = r.spectrum(self.scan)
            if self.bg.isChecked():
                bg = tuple(r.scan_at(v) for v in self.bgregion.getRegion())
                m, y = r.average(self.scan, self.scan, bg, decimals=max(dec, 1) if not r.profile else 3)
            what = f"{self.current}  RT: {r.rt_min[self.scan]:.3f} min  #{self.scan + 1}" + \
                   ("  (background subtracted)" if self.bg.isChecked() else "")
            self.cursor.setValue(float(r.rt_min[self.scan]))
        first = self.spec[0].size == 0
        self.spec = (np.asarray(m, float), np.asarray(y, float))
        self._spec_what = what
        if first and m.size:
            self.splot.setXRange(max(0.0, float(m.min()) - 5), float(m.max()) + 5, padding=0)
        self._rescale_spec()
        self._fill_table()

    def _rescale_spec(self):
        for lab in self._labels_s:
            self.splot.removeItem(lab)
        self._labels_s = []
        m, y = self.spec
        r = self.runs.get(self.current)
        if m.size == 0:
            self.stick.setData([], []); self.prof.setData([], [])
            self.head_s.setText(getattr(self, "_spec_what", " "))
            return
        x0, x1 = self.splot.getViewBox().viewRange()[0]
        k = (m >= x0) & (m <= x1)
        vmax = float(y[k].max()) if k.any() else float(y.max())
        vmax = vmax if vmax > 0 else 1.0
        rel = self.relative.isChecked()
        ys = y * 100.0 / vmax if rel else y
        if r is not None and r.profile and not self.avg.isChecked():
            self.stick.setData([], []); self.prof.setData(m, ys)
        else:
            self.prof.setData([], [])
            self.stick.setData(np.repeat(m, 2), np.column_stack([np.zeros_like(ys), ys]).ravel())
        top = 100.0 if rel else vmax
        self.splot.setYRange(0, top * 1.1 / self._mag(), padding=0)
        self.splot.setLabel("left", "Relative Abundance" if rel else "Intensity")
        dec = self.dec.value()
        for i in spectrum_labels(m, y, x0, x1, self.lab_s.value(), 0.03 / self._mag()):
            t = pg.TextItem(f"{m[i]:.{dec}f}", color="k", anchor=(0.5, 1.0))
            t.setFont(QFont("Arial", 8))
            t.setPos(float(m[i]), float(min(ys[i], top / self._mag())))
            self.splot.addItem(t, ignoreBounds=True)
            self._labels_s.append(t)
        self.head_s.setText(f"{getattr(self, '_spec_what', '')}   NL: {_sci(vmax)}")

    def _fill_table(self):
        m, y = self.spec
        o = np.argsort(y)[::-1][:300]
        top = float(y.max()) if y.size else 1.0
        dec = self.dec.value()
        self.table.setRowCount(len(o))
        for row, i in enumerate(o):
            for c, txt in enumerate((f"{m[i]:.{dec}f}", f"{y[i]:.4g}", f"{100 * y[i] / top:.1f}")):
                self.table.setItem(row, c, QTableWidgetItem(txt))

    def _spec_clicked(self, ev):
        m, y = self.spec
        vb = self.splot.getViewBox()
        if not ev.double() or m.size == 0 or not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        x = vb.mapSceneToView(ev.scenePos()).x()
        x0, x1 = vb.viewRange()[0]
        near = np.where(np.abs(m - x) <= max((x1 - x0) * 0.01, 0.5))[0]
        if near.size == 0:
            return
        i = near[np.argmax(y[near])]
        self.mzs.setText(f"{m[i]:.{max(self.dec.value(), 1)}f}")
        self.trace.setCurrentText("XIC (m/z)")
        self.redraw()

    # ------------------------------------------------------------------ export
    def _spec_frame(self):
        m, y = self.spec
        top = float(y.max()) if y.size else 1.0
        return pd.DataFrame({"mz": m, "intensity": y, "relative": 100 * y / top})

    def export_spectrum(self):
        if self.spec[0].size:
            save_table(self, self._spec_frame(), f"{self.current}_spectrum.csv")

    def export_chromatogram(self):
        if not self.traces:
            return
        df = pd.DataFrame({"rt_min": next(iter(self.traces.values()))[0]})
        for s, (x, y) in self.traces.items():
            df[s] = np.interp(df["rt_min"], x, y)
        save_table(self, df, "chromatogram.csv")

    def copy_spectrum(self):
        if self.spec[0].size:
            QApplication.clipboard().setText(self._spec_frame().to_csv(sep="\t", index=False))
            self.status.setText("Spectrum copied (tab-separated) - paste into Excel or NIST MS Search.")
