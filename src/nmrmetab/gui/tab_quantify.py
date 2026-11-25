"""Quantification tab: region integration (absolute via internal standard),
lineshape deconvolution of a region, and calibration curves with LOD/LOQ."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QScrollArea, QSplitter, QTabWidget, QVBoxLayout, QWidget

from .. import viz
from ..quantify import calibration_curve, fit_region, integrate_regions
from .common import (MplCanvas, PandasModel, SpectrumPlot, button, check, combo, dspin, error_box,
                     group, ispin, label, make_table, save_table)

DEFAULT_REGIONS = pd.DataFrame({
    "label": ["lactate CH3", "alanine CH3", "acetate", "succinate", "glucose H1a", "formate"],
    "lo": [1.30, 1.45, 1.89, 2.38, 5.21, 8.43], "hi": [1.35, 1.50, 1.93, 2.42, 5.25, 8.48],
    "nH": [3, 3, 3, 4, 1, 1]})


class QuantifyTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.reg_model = PandasModel(DEFAULT_REGIONS.copy(), editable_cols={"label", "lo", "hi", "nH"})
        self.reg_view = make_table(self.reg_model, sortable=False)
        self.method = combo(["sum", "simpson"], "sum")
        self.local_bl = check("local linear baseline", True)
        self.use_std = check("absolute (internal standard)", False)
        self.std_lo = dspin(-0.03, -2, 15, 0.01, 3, suffix=" ppm")
        self.std_hi = dspin(0.03, -2, 15, 0.01, 3, suffix=" ppm")
        self.std_nh = dspin(9, 1, 100, 1, 0)
        self.std_mM = dspin(0.5, 0, 1000, 0.1, 4, suffix=" mM")
        self.shape = combo(["lorentzian", "gaussian", "voigt"], "lorentzian")
        self.npk = ispin(0, 0, 30, "number of lines (0 = from peak picking)")
        self.fwhm = dspin(1.2, 0.1, 20, 0.1, 2, suffix=" Hz")
        self.plot = SpectrumPlot()
        self.plot.show_region(1.30, 1.36)
        self.out_model = PandasModel()
        self.fit_model = PandasModel()
        self.canvas = MplCanvas()
        self.canvas.publish_as = "Quantification"
        self.cal_table = combo(["integrals", "concentrations", "bins"], "integrals")
        self.cal_feature = combo([])
        self.cal_conc = combo([], tooltip="metadata column holding the known concentration (e.g. time/batch or a custom column)")
        self.cal_weight = combo(["none", "1/x", "1/x2"], "none")
        self.cal_origin = check("through origin", False)
        self.cal_table.currentTextChanged.connect(self._fill_features)
        self.info = label("")
        form = QWidget(); fl = QVBoxLayout(form)
        fl.addWidget(group("Integration regions (editable)", [self.reg_view,
                       button("Add region from plot selection", self.add_region),
                       button("Remove selected region", self.remove_region)], form=False))
        fl.addWidget(group("Integration", [("method", self.method), self.local_bl, self.use_std,
                                           ("standard from", self.std_lo), ("standard to", self.std_hi),
                                           ("standard protons", self.std_nh), ("standard conc.", self.std_mM),
                                           button("Integrate all processed samples", self.integrate)]))
        fl.addWidget(group("Deconvolution (selected sample, plot region)",
                           [("line shape", self.shape), ("lines", self.npk), ("start FWHM", self.fwhm),
                            button("Fit region", self.fit)]))
        fl.addWidget(group("Calibration curve", [("table", self.cal_table), ("feature", self.cal_feature),
                                                 ("known conc. column", self.cal_conc), ("weighting", self.cal_weight),
                                                 self.cal_origin, button("Fit calibration", self.calibrate)]))
        fl.addWidget(button("Export integrals...", lambda: save_table(self, self.state.tables.get("integrals"), "integrals.csv")))
        fl.addStretch(1)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(form); scroll.setMinimumWidth(360)
        tabs = QTabWidget()
        tabs.addTab(make_table(self.out_model), "Integrals")
        tabs.addTab(make_table(self.fit_model), "Fitted lines")
        tabs.addTab(self.canvas, "Calibration")
        rsp = QSplitter(Qt.Vertical); rsp.addWidget(self.plot); rsp.addWidget(tabs)
        right = QWidget(); rl = QVBoxLayout(right); rl.addWidget(rsp, 1); rl.addWidget(self.info)
        sp = QSplitter(); sp.addWidget(scroll); sp.addWidget(right); sp.setStretchFactor(1, 1)
        QHBoxLayout(self).addWidget(sp)
        state.signals.selection_changed.connect(self.on_select)
        state.signals.tables_changed.connect(self._fill_features)
        state.signals.experiments_changed.connect(self._fill_meta)

    def on_select(self, sid):
        s = self.state.processed.get(sid)
        if s is None:
            return
        self.plot.clear_curves()
        self.plot.plot_curve(s.ppm, s.data, "k", sid, 0.8)
        self.plot.robust_yrange(s.ppm, s.data)

    def _fill_features(self):
        t = self.state.tables.get(self.cal_table.currentText())
        self.cal_feature.clear()
        if t is not None:
            self.cal_feature.addItems([str(c) for c in t.columns])

    def _fill_meta(self):
        self.cal_conc.clear()
        self.cal_conc.addItems([c for c in self.state.experiments.columns
                                if c not in ("path", "include", "status", "ndim", "pulprog", "has_pdata")])

    def add_region(self):
        lo, hi = self.plot.region_values()
        df = self.reg_model.frame.copy()
        df.loc[len(df)] = [f"region {len(df) + 1}", round(lo, 4), round(hi, 4), 1]
        self.reg_model.set_frame(df)

    def remove_region(self):
        rows = sorted({i.row() for i in self.reg_view.selectionModel().selectedRows()})
        if rows:
            self.reg_model.set_frame(self.reg_model.frame.drop(self.reg_model.frame.index[rows]).reset_index(drop=True))

    def _regions(self):
        df = self.reg_model.frame
        return [(float(r.lo), float(r.hi), str(r.label)) for r in df.itertuples()], df

    def integrate(self):
        spectra = [self.state.processed[s] for s in self.state.included_ids(1) if s in self.state.processed]
        if not spectra:
            error_box(self, "Process spectra first.")
            return
        regions, df = self._regions()
        tbl = integrate_regions(spectra, regions, self.method.currentText(), self.local_bl.isChecked())
        if self.use_std.isChecked():
            ref = integrate_regions(spectra, [(self.std_lo.value(), self.std_hi.value(), "std")],
                                    self.method.currentText(), self.local_bl.isChecked())["std"]
            for r in df.itertuples():
                tbl[f"{r.label} [mM]"] = (tbl[r.label] / float(r.nH)) / (ref / self.std_nh.value()) * self.std_mM.value()
        tbl.index.name = "sample_id"
        self.state.tables["integrals"] = tbl
        self.out_model.set_frame(tbl.reset_index())
        self.state.signals.tables_changed.emit()
        self.info.setText(f"Integrated {len(regions)} regions in {len(spectra)} samples (table 'integrals').")

    def fit(self):
        s = self.state.processed.get(self.state.current)
        if s is None:
            error_box(self, "Select a processed sample.")
            return
        lo, hi = self.plot.region_values()
        r = fit_region(s, lo, hi, n_peaks=self.npk.value() or None, shape=self.shape.currentText(),
                       fwhm_hz=self.fwhm.value())
        self.fit_model.set_frame(r.params.round(6))
        self.plot.clear_curves()
        m = s.region_mask(lo - 0.05, hi + 0.05)
        self.plot.plot_curve(s.ppm[m], s.data[m], "k", s.sample_id, 1)
        self.plot.plot_curve(r.x, r.model, "#e4572e", f"fit R²={r.r2:.4f}", 1.2)
        for i, c in enumerate(r.components):
            self.plot.plot_curve(r.x, c, "#2a6fdb", None, 0.8)
        self.info.setText(f"{len(r.params)} lines; total area {r.params['area'].sum():.4g}; R² = {r.r2:.4f}")

    def calibrate(self):
        t = self.state.tables.get(self.cal_table.currentText())
        feat, col = self.cal_feature.currentText(), self.cal_conc.currentText()
        if t is None or not feat or not col:
            error_box(self, "Choose a table, feature and the metadata column with known concentrations.")
            return
        meta = self.state.experiments.set_index("sample_id")
        conc = pd.to_numeric(meta[col].reindex(t.index), errors="coerce")
        ok = conc.notna()
        if ok.sum() < 3:
            error_box(self, "Need at least 3 samples with numeric concentrations.")
            return
        cal = calibration_curve(conc[ok], t.loc[ok, feat], self.cal_weight.currentText(),
                                self.cal_origin.isChecked())
        self.canvas.draw_with(viz.calibration_plot, cal, conc[ok], t.loc[ok, feat], title=feat)
        self.info.setText(f"slope {cal.slope:.4g}, intercept {cal.intercept:.4g}, R² {cal.r2:.4f}, "
                          f"LOD {cal.lod:.4g}, LOQ {cal.loq:.4g} (n={cal.n})")
