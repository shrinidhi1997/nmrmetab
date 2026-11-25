"""2D tab: process (raw ser) or load (pdata 2rr) HSQC / TOCSY / COSY / NOESY,
contour display with level control, 2D peak picking and library matching."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QScrollArea, QSplitter, QTabWidget, QVBoxLayout, QWidget

from .. import viz
from ..core import io as nio
from ..core.process2d import contour_levels, noise_2d, pick_peaks_2d, process_2d
from ..identify import match_hsqc, match_tocsy
from ..identify.twod import library_hsqc_overlay
from .common import (MplCanvas, PandasModel, button, check, combo, dspin, error_box, group, ispin, label,
                     make_table, run_async, save_table)
from .tab_identify import LibraryOptions, all_libraries, get_library


class TwoDTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.current = None
        self.peaks = pd.DataFrame()
        self.exp = combo([], tooltip="2D experiments found in the Samples list")
        self.use_pdata = check("Use TopSpin-processed 2rr (recommended)", True)
        self.apod = combo(["sine_squared", "sine", "exponential", "gaussian"], "sine_squared")
        self.off = dspin(0.5, 0, 1, 0.05, 2, "sine bell shift (0.5 = cosine)")
        self.p0f2 = dspin(0, -360, 360, 1, 1, suffix=" °"); self.p1f2 = dspin(0, -720, 720, 1, 1, suffix=" °")
        self.p0f1 = dspin(0, -360, 360, 1, 1, suffix=" °"); self.p1f1 = dspin(0, -720, 720, 1, 1, suffix=" °")
        self.lvl_start = dspin(6, 0.5, 1000, 1, 1, "lowest contour (x noise)")
        self.lvl_factor = dspin(1.4, 1.05, 4, 0.05, 2, "contour multiplier")
        self.lvl_n = ispin(12, 2, 40)
        self.neg = check("show negative contours", True)
        self.thr = dspin(8, 1, 1000, 1, 1, "peak picking threshold (x noise)")
        self.edited = check("multiplicity-edited HSQC (CH2 negative)", False)
        self.auto_ref = check("auto-reference 1H/13C to the library", True,
                              "finds the global offset of uncalibrated axes before matching")
        self.magnitude = check("phase-insensitive peak picking", False,
                               "use when the processed 2D spectrum is not perfectly phased (+/- lobes)")
        self.tol_h = dspin(0.03, 0.005, 0.2, 0.005, 3, suffix=" ppm")
        self.tol_c = dspin(0.5, 0.05, 5, 0.1, 2, suffix=" ppm")
        self.scope = LibraryOptions()
        self.f2lo = dspin(0.5, -2, 15, 0.1, 2); self.f2hi = dspin(9.5, -2, 15, 0.1, 2)
        self.f1lo = dspin(0, -10, 250, 1, 1); self.f1hi = dspin(160, -10, 250, 1, 1)
        self.canvas = MplCanvas(size=(7, 7))
        self.canvas.publish_as = "2D NMR"
        self.pk_model = PandasModel(); self.match_model = PandasModel()
        mv = make_table(self.match_model); mv.clicked.connect(self._overlay)
        self.info = label("")
        form = QWidget(); fl = QVBoxLayout(form)
        fl.addWidget(group("Experiment", [("2D data", self.exp), self.use_pdata,
                                          ("apodization", self.apod), ("sine shift", self.off),
                                          ("F2 p0/p1", self.p0f2), ("", self.p1f2), ("F1 p0/p1", self.p0f1),
                                          ("", self.p1f1), button("Load / process", self.load)]))
        fl.addWidget(group("Display", [("start level", self.lvl_start), ("factor", self.lvl_factor),
                                       ("levels", self.lvl_n), self.neg, ("F2 from", self.f2lo), ("F2 to", self.f2hi),
                                       ("F1 from", self.f1lo), ("F1 to", self.f1hi), button("Redraw", self.draw)]))
        fl.addWidget(group("Peaks & matching", [("threshold", self.thr), self.magnitude, button("Pick peaks", self.pick),
                                                self.edited, self.auto_ref, ("tol 1H", self.tol_h), ("tol F1", self.tol_c),
                                                self.scope, button("Match library", self.match),
                                                button("Export matches...", lambda: save_table(self, self.match_model.frame, "2d_matches.csv")),
                                                button("Export labelled 2D plot...", self.export_labelled)]))
        fl.addStretch(1)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(form); scroll.setMinimumWidth(320)
        tabs = QTabWidget(); tabs.addTab(mv, "Matches"); tabs.addTab(make_table(self.pk_model), "Peaks")
        rsp = QSplitter(Qt.Vertical); rsp.addWidget(self.canvas); rsp.addWidget(tabs); rsp.setStretchFactor(0, 3)
        right = QWidget(); rl = QVBoxLayout(right); rl.addWidget(rsp, 1); rl.addWidget(self.info)
        sp = QSplitter(); sp.addWidget(scroll); sp.addWidget(right); sp.setStretchFactor(1, 1)
        QHBoxLayout(self).addWidget(sp)
        state.signals.experiments_changed.connect(self._fill)

    def _fill(self):
        e = self.state.experiments
        items = [] if e.empty else [f"{r.sample_id} | {r.experiment}" for r in e[e["ndim"].astype(int) == 2].itertuples()]
        cur = self.exp.currentText()
        self.exp.clear(); self.exp.addItems(items)
        if cur in items:
            self.exp.setCurrentText(cur)

    def select_sample(self, sid):
        """Called when a 2D sample is clicked in the Samples list."""
        self._fill()
        for i in range(self.exp.count()):
            if self.exp.itemText(i).split(" | ")[0] == sid:
                self.exp.setCurrentIndex(i)
                if sid in self.state.spectra2d:
                    self.current = self.state.spectra2d[sid]
                    self.draw()
                else:
                    self.load()
                return

    def load(self):
        txt = self.exp.currentText()
        if not txt:
            error_box(self, "No 2D experiments loaded (open a folder that contains HSQC/TOCSY/COSY data).")
            return
        sid = txt.split(" | ")[0]
        path = self.state.path_of(sid)
        opts = dict(use_pdata=self.use_pdata.isChecked(), apod=self.apod.currentText(), off=self.off.value(),
                    p=(self.p0f2.value(), self.p1f2.value(), self.p0f1.value(), self.p1f1.value()))

        def work():
            if opts["use_pdata"]:
                try:
                    s = nio.read(path, processed=True, sample_id=sid)
                    if s.domain == "freq":
                        return s
                except Exception:
                    pass
            s = nio.read(path, sample_id=sid)
            p0f2, p1f2, p0f1, p1f1 = opts["p"]
            return process_2d(s, apod_f2=opts["apod"], apod_f1=opts["apod"], off_f2=opts["off"],
                              off_f1=opts["off"], p0_f2=p0f2, p1_f2=p1f2, p0_f1=p0f1, p1_f1=p1f1)

        def done(s):
            self.current = s
            self.state.spectra2d[sid] = s
            exp = s.experiment_type
            if exp in ("HSQC", "HMQC", "HMBC"):
                self.f1lo.setValue(0); self.f1hi.setValue(160 if exp != "HMBC" else 200)
            else:
                self.f1lo.setValue(self.f2lo.value()); self.f1hi.setValue(self.f2hi.value())
            self.edited.setChecked("ed" in str(s.params.get("pulprog", "")).lower())
            self.peaks = pd.DataFrame()
            self.draw()
            self.info.setText(f"{sid}: {exp}, {s.data.shape[0]}×{s.data.shape[1]}, pulprog "
                              f"{s.params.get('pulprog', '')}, noise SD {noise_2d(s.real):.3g}")

        run_async(self, work, on_done=done, busy_text=f"Loading {sid}...")

    def draw(self, overlay=None):
        s = self.current
        if s is None:
            return
        lv = contour_levels(s.real, self.lvl_n.value(), self.lvl_start.value(), self.lvl_factor.value())
        viz.spectrum_2d(s, levels=lv, peaks=self.peaks if len(self.peaks) else None, overlay=overlay,
                        region_f2=(self.f2lo.value(), self.f2hi.value()),
                        region_f1=(self.f1lo.value(), self.f1hi.value()),
                        fig=self.canvas.figure, negative=self.neg.isChecked())
        self.canvas.canvas.draw_idle()
        self.canvas.publish(f"2D {self.current}", f"2D spectrum - {self.current}")

    def pick(self):
        if self.current is None:
            error_box(self, "Load a 2D spectrum first.")
            return
        self.peaks = pick_peaks_2d(self.current, self.thr.value(),
                                   region_f2=(self.f2lo.value(), self.f2hi.value()),
                                   region_f1=(self.f1lo.value(), self.f1hi.value()),
                                   mode="magnitude" if self.magnitude.isChecked() else "real")
        self.pk_model.set_frame(self.peaks.round(4))
        self.draw()
        self.info.setText(f"{len(self.peaks)} peaks above {self.thr.value():g} x noise")

    def match(self):
        if self.current is None or self.peaks.empty:
            error_box(self, "Load a 2D spectrum and pick peaks first.")
            return
        lib = get_library(self.state, self.scope.options())
        exp = self.current.experiment_type
        if exp in ("HSQC", "HMQC"):
            res = match_hsqc(self.peaks, lib, self.tol_h.value(), self.tol_c.value(), edited=self.edited.isChecked(),
                             auto_reference=self.auto_ref.isChecked())
            self._offset = (res.attrs.get("offset_h", 0.0), res.attrs.get("offset_c", 0.0)) if not res.empty else (0, 0)
        elif exp in ("TOCSY", "COSY", "NOESY", "ROESY"):
            res = match_tocsy(self.peaks, lib, self.tol_h.value(), kind="cosy" if exp == "COSY" else "tocsy")
        else:
            error_box(self, f"No library matching for {exp}.")
            return
        self.match_model.set_frame(res.round(4) if not res.empty else res)
        self.state.identifications.setdefault(self.current.sample_id, {})[exp.lower()] = res
        off = getattr(self, "_offset", (0, 0)) if exp in ("HSQC", "HMQC") else (0, 0)
        self.info.setText(f"{len(res)} candidate compounds (axis offset applied: 1H {off[0]:+.3f}, "
                          f"13C {off[1]:+.2f} ppm). Click a row to overlay its expected peaks.")

    def _overlay(self, idx):
        row = self.match_model.frame.iloc[idx.row()]
        if self.current is None or self.current.experiment_type not in ("HSQC", "HMQC"):
            return
        lib = all_libraries(self.state)
        ov = library_hsqc_overlay(lib, [row["compound_id"]])
        dh, dc = getattr(self, "_offset", (0, 0)) if self.auto_ref.isChecked() else (0, 0)
        if not ov.empty:  # show expected peaks on the experimental (uncorrected) axes
            ov["h_ppm"] -= dh
            ov["c_ppm"] -= dc
        self.draw(overlay=ov)


    def export_labelled(self):
        from PySide6.QtWidgets import QFileDialog, QInputDialog
        from .. import viz
        if self.current is None or self.match_model.frame.empty:
            error_box(self, "Load a 2D spectrum, pick peaks and match the library first.")
            return
        n, ok = QInputDialog.getInt(self, "Labelled 2D plot", "Number of top compounds to label:", 12, 1, 100)
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save", f"{self.current.sample_id}_{self.current.experiment_type}_labelled.png",
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;TIFF (*.tiff)")
        if not path:
            return
        lv = contour_levels(self.current.real, self.lvl_n.value(), self.lvl_start.value(), self.lvl_factor.value())
        off = getattr(self, "_offset", (0, 0)) if self.auto_ref.isChecked() else (0, 0)
        fig = viz.labelled_hsqc(self.current, self.match_model.frame.head(n), all_libraries(self.state), off,
                                levels=lv, region_f2=(self.f2lo.value(), self.f2hi.value()),
                                region_f1=(self.f1lo.value(), self.f1hi.value()))
        fig.set_size_inches(10, 9)
        fig.savefig(path, dpi=300)
        self.info.setText(f"Saved {path}")
