"""Dataset tab: overlay/stack viewer, exclusion regions, alignment,
normalisation and binning -> feature table."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtWidgets import QHBoxLayout, QScrollArea, QSplitter, QTabWidget, QVBoxLayout, QWidget

from ..core.alignment import ALIGN_METHODS, align
from ..core.binning import BIN_METHODS, bin_spectra
from ..core.dataset import Dataset
from ..core.normalization import NORM_METHODS, normalize
from .common import (GROUP_COLORS, LineEditRegions, MplCanvas, PandasModel, SpectrumPlot, button, check, combo,
                     dspin, error_box, group, ispin, label, make_table, run_async, save_table)


class DatasetTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        d = state.config.dataset
        self.view_mode = combo(["overlay", "stack"], "overlay")
        self.color_by = combo(["group", "time", "batch", "sample"], "group")
        self.offset = dspin(0.1, 0, 5, 0.05, 2, "stack offset (fraction of max)")
        self.show_dataset = check("show aligned/normalised dataset", False)
        self.ppm_min = dspin(d.ppm_min, -5, 20, 0.1, 2, suffix=" ppm")
        self.ppm_max = dspin(d.ppm_max, -5, 20, 0.1, 2, suffix=" ppm")
        self.excl = LineEditRegions(state.exclusions)
        self.align_m = combo(ALIGN_METHODS, d.align_method)
        self.align_t = combo(["median", "mean", "max_corr"], d.align_target)
        self.align_shift = dspin(d.align_max_shift_ppm, 0.001, 0.5, 0.005, 3, suffix=" ppm")
        self.align_seg = dspin(d.align_segment_width_ppm, 0.01, 1, 0.01, 3, "icoshift auto-segment width", " ppm")
        self.align_ref = LineEditRegions([(1.40, 1.55)], "peak alignment: region of the reference signal")
        self.norm = combo(NORM_METHODS, d.normalization)
        self.norm_ref = LineEditRegions([(-0.05, 0.05)], "reference region for 'reference' normalisation")
        self.norm_weight = combo(["(none)"], "(none)", "meta column with sample weight / OD for 'weight'")
        self.bin_m = combo(BIN_METHODS, d.binning)
        self.bin_w = dspin(d.bin_width, 0.0005, 1, 0.005, 4, suffix=" ppm")
        self.bin_slack = dspin(d.bin_slack, 0, 1, 0.1, 2, "slack/split threshold (optimized / intelligent)")
        self.bin_res = dspin(0.005, 0.0005, 0.1, 0.001, 4, "minimum bucket size (intelligent)", " ppm")
        self.custom_bins = LineEditRegions([], "custom bucket regions")
        self.plot = SpectrumPlot()
        from .. import viz as _viz
        self.r_mode = combo(list(_viz.STACK_MODES), "ridge", "R/ggplot2-style layout of the spectra")
        self.r_norm = check("normalise each spectrum", True)
        self.r_region = LineEditRegions([(0.5, 9.5)], "ppm range of the figure")
        self.r_canvas = MplCanvas(size=(9, 6))
        self.r_canvas.publish_as = "NMR"
        self.model = PandasModel()
        self.table = make_table(self.model)
        self.bins_model = PandasModel()
        self.summary = label("")
        form = QWidget()
        fl = QVBoxLayout(form)
        fl.addWidget(group("View", [("mode", self.view_mode), ("colour by", self.color_by),
                                    ("stack offset", self.offset), self.show_dataset,
                                    button("Redraw", self.redraw),
                                    button("Add zoomed range to exclusions", self.add_view_excl)]))
        fl.addWidget(group("Range / exclusions", [("ppm min", self.ppm_min), ("ppm max", self.ppm_max),
                                                  ("exclude", self.excl)]))
        fl.addWidget(group("Alignment", [("method", self.align_m), ("target", self.align_t),
                                         ("max shift", self.align_shift), ("segment width", self.align_seg),
                                         ("peak region", self.align_ref)]))
        fl.addWidget(group("Normalisation", [("method", self.norm), ("reference region", self.norm_ref),
                                             ("weight column", self.norm_weight)]))
        fl.addWidget(group("Binning", [("method", self.bin_m), ("width", self.bin_w),
                                       ("slack", self.bin_slack), ("min size", self.bin_res),
                                       ("custom regions", self.custom_bins)]))
        fl.addWidget(button("Build dataset + table", self.build,
                            "interpolate, align, exclude, normalise and bin all processed spectra"))
        fl.addWidget(button("Export binned table...", lambda: save_table(self, self.state.tables.get("bins"), "binned.csv")))
        fl.addWidget(button("Export MetaboAnalyst CSV...", self.export_ma))
        fl.addWidget(button("Export full-resolution matrix...", self.export_matrix))
        fl.addStretch(1)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(form); scroll.setMinimumWidth(330)
        tabs = QTabWidget()
        tabs.addTab(self.plot, "Spectra")
        tabs.addTab(self.table, "Feature table")
        tabs.addTab(make_table(self.bins_model), "Buckets")
        rw = QWidget(); rv = QVBoxLayout(rw)
        rh = QHBoxLayout()
        for w_ in (label("layout"), self.r_mode, label("ppm"), self.r_region, self.r_norm,
                   button("Draw", self.draw_r), button("Save figure...", lambda: self.r_canvas.save(self))):
            rh.addWidget(w_)
        rh.addStretch(1)
        rv.addLayout(rh); rv.addWidget(self.r_canvas, 1)
        tabs.addTab(rw, "Stacked figure (R style)")
        right = QWidget(); rl = QVBoxLayout(right); rl.addWidget(tabs, 1); rl.addWidget(self.summary)
        sp = QSplitter(); sp.addWidget(scroll); sp.addWidget(right); sp.setStretchFactor(1, 1)
        QHBoxLayout(self).addWidget(sp)
        for w in (self.view_mode, self.color_by):
            w.currentTextChanged.connect(self.redraw)
        state.signals.spectra_changed.connect(self.redraw)
        state.signals.experiments_changed.connect(self._meta_cols)

    def _meta_cols(self):
        cols = [c for c in self.state.experiments.columns if c not in ("path", "include", "status", "ndim")]
        self.norm_weight.clear(); self.norm_weight.addItems(["(none)"] + cols)

    # ---------------------------------------------------------------- drawing
    def _colors(self, ids):
        meta = self.state.meta()
        key = self.color_by.currentText()
        if key == "sample" or meta.empty or key not in meta:
            return {s: GROUP_COLORS[i % len(GROUP_COLORS)] for i, s in enumerate(ids)}, None
        vals = meta[key].reindex(ids).astype(str)
        levels = list(dict.fromkeys(vals))
        from .common import GROUP_OVERRIDES
        cmap = {lv: GROUP_OVERRIDES.get(lv, GROUP_COLORS[i % len(GROUP_COLORS)]) for i, lv in enumerate(levels)}
        return {s: cmap[v] for s, v in vals.items()}, cmap

    def redraw(self):
        self.plot.clear_curves()
        ds = self.state.dataset if self.show_dataset.isChecked() else None
        if ds is not None:
            curves = [(sid, ds.ppm, ds.X[i]) for i, sid in enumerate(ds.sample_ids)]
        else:
            curves = [(sid, s.ppm, np.real(s.data)) for sid, s in self.state.processed.items()]
        if not curves:
            return
        colors, cmap = self._colors([c[0] for c in curves])
        stack = self.view_mode.currentText() == "stack"
        def top(x, y):
            m = ~(((x > 4.4) & (x < 5.2)) | ((x > -0.3) & (x < 0.3)))
            return float(np.percentile(np.abs(y[m]), 99.95)) if m.any() else float(np.max(np.abs(y)))
        ymax = max(top(x, y) for _, x, y in curves)
        legend_done = set()
        for i, (sid, x, y) in enumerate(curves):
            off = i * self.offset.value() * ymax if stack else 0
            c = colors[sid]
            name = None
            if cmap:
                lv = [k for k, v in cmap.items() if v == c][0]
                if lv not in legend_done:
                    name, _ = lv, legend_done.add(lv)
            elif len(curves) <= 15:
                name = sid
            self.plot.plot_curve(x, y + off, c, name, 0.8)
        self.plot.setYRange(-0.05 * ymax, ymax * (1 + (len(curves) * self.offset.value() if stack else 0.1)))

    def draw_r(self):
        from .. import viz
        ds = self.state.dataset if self.show_dataset.isChecked() else None
        items = ds if ds is not None else list(self.state.processed.values())
        if items is None or (not hasattr(items, "X") and not items):
            error_box(self, "Process some spectra first.")
            return
        regs = self.r_region.regions()
        meta, key = self.state.meta(), self.color_by.currentText()
        groups = meta[key].astype(str) if key != "sample" and not meta.empty and key in meta else None
        self.r_canvas.draw_with(viz.stacked_spectra, items, mode=self.r_mode.currentText(),
                                region=regs[0] if regs else None, groups=groups,
                                normalize=self.r_norm.isChecked())

    def add_view_excl(self):
        lo, hi = self.plot.view_range_ppm()
        regs = self.excl.regions() + [(round(lo, 3), round(hi, 3))]
        self.excl.set_regions(regs)

    # ---------------------------------------------------------------- build
    def build(self):
        spectra = [self.state.processed[s] for s in self.state.included_ids(1) if s in self.state.processed]
        if len(spectra) < 1:
            error_box(self, "Process spectra first (Processing tab → Process all).")
            return
        meta = self.state.meta()
        opts = dict(ppm_range=(self.ppm_min.value(), self.ppm_max.value()), excl=self.excl.regions(),
                    align=self.align_m.currentText(), target=self.align_t.currentText(),
                    shift=self.align_shift.value(), seg=self.align_seg.value(),
                    align_ref=(self.align_ref.regions() or [None])[0], norm=self.norm.currentText(),
                    norm_ref=(self.norm_ref.regions() or [None])[0], weight=self.norm_weight.currentText(),
                    bin=self.bin_m.currentText(), width=self.bin_w.value(), slack=self.bin_slack.value(),
                    res=self.bin_res.value(), custom=self.custom_bins.regions())
        self.state.exclusions = [list(r) for r in opts["excl"]]

        def work():
            ds = Dataset.from_spectra(spectra, ppm_range=opts["ppm_range"], meta=meta)
            if opts["align"] != "none" and ds.n_samples > 1:
                ds = align(ds, opts["align"], opts["target"], opts["shift"],
                           segment_width_ppm=opts["seg"], reference_region=opts["align_ref"])
            if opts["excl"]:
                ds = ds.exclude(opts["excl"])
            if opts["norm"] != "none":
                w = None
                if opts["norm"] == "weight" and opts["weight"] in ds.meta:
                    w = pd.to_numeric(ds.meta[opts["weight"]], errors="coerce").fillna(1).values
                ds.X, f = normalize(ds.X, opts["norm"], ppm=ds.ppm, reference_region=opts["norm_ref"],
                                    weights=w, return_factors=True)
                ds.meta["norm_factor"] = f
            kw = {"width": opts["width"], "slack": opts["slack"], "resolution_ppm": opts["res"]}
            if opts["bin"] == "custom":
                kw["regions"] = opts["custom"]
            table, bins = bin_spectra(ds, opts["bin"], **kw)
            return ds, table, bins

        def done(res):
            ds, table, bins = res
            self.state.dataset = ds
            self.state.tables["bins"] = table
            self.state.tables["bin_info"] = bins
            self.model.set_frame(table.round(6).reset_index())
            self.bins_model.set_frame(bins)
            self.summary.setText(f"Dataset: {ds.n_samples} samples × {ds.ppm.size} points; "
                                 f"{table.shape[1]} buckets ({opts['bin']}), normalisation {opts['norm']}, "
                                 f"alignment {opts['align']}.")
            self.show_dataset.setChecked(True)
            self.redraw()
            self.state.signals.dataset_changed.emit()
            self.state.signals.tables_changed.emit()

        run_async(self, work, on_done=done, busy_text="Building dataset...")

    def export_ma(self):
        t = self.state.tables.get("bins")
        if t is None:
            error_box(self, "Build the dataset first.")
            return
        g = self.state.meta()["group"].reindex(t.index) if not self.state.meta().empty else pd.Series("", index=t.index)
        out = t.copy()
        out.insert(0, "Label", g.values)
        save_table(self, out.reset_index().rename(columns={"sample_id": "Sample"}), "metaboanalyst.csv")

    def export_matrix(self):
        ds = self.state.dataset
        if ds is None:
            error_box(self, "Build the dataset first.")
            return
        save_table(self, pd.concat([ds.meta, ds.to_frame()], axis=1), "spectra_matrix.csv")
