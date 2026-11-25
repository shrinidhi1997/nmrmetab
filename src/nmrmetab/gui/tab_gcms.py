"""GC-MS tab: open runs (netCDF/AIA, mzML, mzXML), detect + deconvolve peaks,
retention indices from an alkane ladder, library search (MoNA FiehnLib /
MoNA GC-MS / MassBank / HMDB / NIST-export MSP), cross-sample alignment and
an area table for the Statistics tab."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLineEdit, QScrollArea, QSplitter, QTabWidget,
                               QVBoxLayout, QWidget)

from .. import gcms, viz
from .common import (GROUP_COLORS, MplCanvas, PandasModel, button, check, combo, dspin, error_box, group,
                     ispin, label, make_table, run_async)


class GCMSTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.paths: dict = {}          # sample -> path
        self.chroms: dict = {}
        self.peaks: dict = {}
        self.idents: dict = {}
        self.result = None
        self.library = None
        self.index = None
        self.alkanes = None
        g0 = gcms.GCMSConfig()
        m0 = gcms.MatchConfig()
        # files
        self.files = PandasModel(pd.DataFrame(columns=["sample", "group", "peaks", "identified"]),
                                 editable_cols={"group"})
        self.file_view = make_table(self.files, sortable=False)
        self.file_view.setMinimumHeight(140)
        self.file_view.clicked.connect(lambda idx: self.show_sample(self.files.frame.iloc[idx.row()]["sample"]))
        # library
        self.source = combo([f"{k} - {v['label']}" for k, v in gcms.SOURCES.items()], None)
        self.lib_info = label("")
        self.use_pred = check("include predicted spectra", False)
        # processing
        self.smooth = ispin(g0.smooth_points, 0, 51, "Savitzky-Golay window in scans (0 = off)")
        self.baseline = combo(["tophat", "median", "none"], g0.baseline)
        self.bwin = dspin(g0.baseline_window_s, 2, 600, 5, 1, "baseline window", " s")
        self.snr = dspin(g0.min_snr, 2, 1000, 1, 1, "minimum peak height / noise on the TIC")
        self.minw = dspin(g0.min_width_s, 0.05, 60, 0.1, 2, "minimum peak width", " s")
        self.decon = check("Deconvolve co-eluting peaks", g0.deconvolve)
        self.corr = dspin(g0.min_shape_corr, 0, 1, 0.05, 2, "ion profiles must correlate with the model ion")
        self.excl = QLineEdit("")
        self.excl.setPlaceholderText("e.g. 73, 147, 207, 281 (bleed / TMS ions to ignore)")
        self.rtwin = QLineEdit("")
        self.rtwin.setPlaceholderText("e.g. 4-25 (minutes; empty = whole run)")
        # RI
        self.ri_sys = combo(["kovats", "fiehn"], "kovats", "kovats = n-alkane ladder; fiehn = FAME-based Fiehn RI")
        self.first_c = ispin(10, 5, 40, "carbon number of the first detected alkane")
        self.alk_info = label("no alkane ladder: retention indices off")
        # matching
        self.min_match = ispin(m0.min_match, 0, 999, "lowest match factor reported as an identification")
        self.ri_win = dspin(m0.ri_window, 0, 500, 5, 1, "RI tolerance before the score is penalised")
        self.use_ri = check("Use retention index in scoring", True)
        self.conf = dspin(0.5, 0, 1, 0.05, 2, "minimum confidence for a named feature in the area table")
        self.norm = combo(["none", "total", "internal_standard"], "none")
        self.istd = QLineEdit("ribitol")
        self.ident_only = check("Identified compounds only in the area table", False)
        # plots
        self.tic = pg.PlotWidget()
        self.tic.setLabel("bottom", "retention time (min)")
        self.tic.setLabel("left", "TIC")
        self.tic.addLegend(offset=(-10, 10))
        self.markers = pg.ScatterPlotItem(size=9, brush=pg.mkBrush("#E8710A"), pen=pg.mkPen("w"))
        self.markers.sigClicked.connect(self._marker_clicked)
        self.peak_model = PandasModel()
        self.peak_view = make_table(self.peak_model)
        self.peak_view.clicked.connect(self._row_clicked)
        self.mirror = MplCanvas(size=(7, 3.5))
        self.mirror.publish_as = "GC-MS"
        self.table_model = PandasModel()
        self.overview = MplCanvas(size=(9, 4))
        self.overview.publish_as = "GC-MS"
        self.info = label("Open GC-MS runs (AIA/netCDF .cdf, mzML, mzXML). Vendor raw files: export to "
                          "netCDF from the instrument software or convert with ProteoWizard msconvert.")
        self._build()
        self._lib_status()

    # ------------------------------------------------------------- layout
    def _build(self):
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(group("Runs", [self.file_view,
                                    _row(button("Open files...", self.open_files),
                                         button("Open folder...", self.open_folder),
                                         button("Remove", self.remove_selected))], form=False))
        lv.addWidget(group("Spectral library", [self.source,
                                                _row(button("Download", self.download,
                                                            "download the selected public library (once)"),
                                                     button("Import MSP...", self.import_msp,
                                                            "NIST MS Search export (lib2nist -> MSP), Golm, "
                                                            "in-house ..."),
                                                     button("Import HMDB...", self.import_hmdb,
                                                            "browser-downloaded HMDB GC-MS spectra zip")),
                                                self.use_pred, self.lib_info], form=False))
        lv.addWidget(group("Peak detection", [("smoothing (scans)", self.smooth), ("baseline", self.baseline),
                                              ("baseline window", self.bwin), ("min S/N", self.snr),
                                              ("min width", self.minw), self.decon, ("min ion correlation", self.corr),
                                              ("ignore m/z", self.excl), ("RT window", self.rtwin)]))
        lv.addWidget(group("Retention index", [("RI system", self.ri_sys), ("first alkane C", self.first_c),
                                               _row(button("Detect alkanes in run", self.detect_alkanes),
                                                    button("Load ladder CSV...", self.load_alkanes),
                                                    button("Clear", self.clear_alkanes)),
                                               self.alk_info]))
        lv.addWidget(group("Identification and table", [("min match factor", self.min_match),
                                                        ("RI window", self.ri_win), self.use_ri,
                                                        ("min confidence", self.conf), ("normalise areas", self.norm),
                                                        ("internal standard", self.istd), self.ident_only]))
        run = button("▶  Quick batch: analyse all runs", self.analyse_all,
                     "detect, identify and align every run with the settings above, then build the area table")
        run.setMinimumHeight(36)
        from .common import RUN_BUTTON_STYLE
        run.setStyleSheet(RUN_BUTTON_STYLE)
        lv.addWidget(run)
        lv.addLayout(_row(button("Analyse selected", self.analyse_selected),
                          button("Send table to Statistics", self.to_stats),
                          button("Export...", self.export)))
        lv.addWidget(self.info)
        lv.addStretch(1)
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(left); sc.setMinimumWidth(390)
        right = QTabWidget()
        w1 = QWidget(); l1 = QVBoxLayout(w1); l1.setContentsMargins(0, 0, 0, 0)
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(self.tic); sp.addWidget(self.peak_view); sp.addWidget(self.mirror)
        sp.setSizes([320, 260, 300])
        l1.addWidget(sp)
        right.addTab(w1, "Chromatogram && hits")
        w2 = QWidget(); l2 = QVBoxLayout(w2)
        l2.addWidget(make_table(self.table_model))
        right.addTab(w2, "Aligned area table")
        w3 = QWidget(); l3 = QVBoxLayout(w3)
        l3.addLayout(_row(button("Draw labelled TIC", self.draw_overview),
                          button("Save figure...", lambda: self.overview.save(self))))
        l3.addWidget(self.overview)
        right.addTab(w3, "Labelled TIC figure")
        split = QSplitter(Qt.Horizontal)
        split.addWidget(sc); split.addWidget(right)
        split.setSizes([420, 1000])
        QVBoxLayout(self).addWidget(split)

    # ------------------------------------------------------------- configs
    def gcfg(self) -> gcms.GCMSConfig:
        excl = [int(float(x)) for x in self.excl.text().replace(";", ",").split(",") if x.strip()]
        rtw = None
        t = self.rtwin.text().strip()
        if t:
            from .common import parse_regions
            r = parse_regions(t)
            if r:
                rtw = [r[0][0] * 60, r[0][1] * 60]
        return gcms.GCMSConfig(smooth_points=self.smooth.value(), baseline=self.baseline.currentText(),
                               baseline_window_s=self.bwin.value(), min_snr=self.snr.value(),
                               min_width_s=self.minw.value(), deconvolve=self.decon.isChecked(),
                               min_shape_corr=self.corr.value(), exclude_mz=excl, rt_window=rtw)

    def mcfg(self) -> gcms.MatchConfig:
        return gcms.MatchConfig(min_match=self.min_match.value(), ri_window=self.ri_win.value(),
                                use_ri=self.use_ri.isChecked(), include_predicted=self.use_pred.isChecked())

    # ------------------------------------------------------------- library
    def _lib_status(self):
        files = gcms.library.library_files()
        if not files:
            self.lib_info.setText("<b>No GC-MS library yet.</b> Choose a source and click Download "
                                  "(FiehnLib: TMS metabolites with RI, ~1 MB) or import an MSP file.")
        else:
            self.lib_info.setText("Installed: " + ", ".join(f.name.split(".")[0] for f in files) +
                                  "<br><small>NIST/Wiley are commercial: import your own MSP export.</small>")
        self.library = None
        self.index = None

    def _get_index(self):
        if self.index is None:
            if self.library is None:
                self.library = gcms.load_gcms_libraries()
            self.index = gcms.LibraryIndex(self.library, self.mcfg()) if len(self.library) else None
        return self.index

    def download(self):
        key = self.source.currentText().split(" - ")[0]
        run_async(self, gcms.fetch_library, key, progress=True, busy_text=f"Downloading {key}...",
                  on_done=lambda p: (self._lib_status(), self.info.setText(f"Library saved: {p}")))

    def import_msp(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import MSP library", "", "MSP library (*.msp *.txt *.gz *.zip)")
        if path:
            run_async(self, gcms.import_library, path, busy_text="Importing library...",
                      on_done=lambda p: (self._lib_status(), self.info.setText(f"Imported to {p}")))

    def import_hmdb(self):
        path, _ = QFileDialog.getOpenFileName(self, "HMDB GC-MS spectra (zip of XML)", "", "Zip / XML (*.zip *.xml)")
        if path:
            run_async(self, gcms.import_hmdb_spectra, path, busy_text="Importing HMDB spectra...",
                      on_done=lambda p: (self._lib_status(), self.info.setText(f"Imported to {p}")))

    # ------------------------------------------------------------- files
    def _add_paths(self, paths):
        df = self.files.frame.copy()
        for p in paths:
            from pathlib import Path
            sid = Path(p).parent.stem if Path(p).parent.suffix.lower() == ".d" else Path(p).stem
            base, i = sid, 2
            while sid in self.paths and self.paths[sid] != str(p):
                sid = f"{base}_{i}"; i += 1
            if sid in self.paths:
                continue
            self.paths[sid] = str(p)
            df.loc[len(df)] = [sid, "", "", ""]
        self.files.set_frame(df)
        self.info.setText(f"{len(self.paths)} GC-MS runs loaded. Set groups (double-click), then Analyse.")

    def open_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "GC-MS runs", "", "GC-MS (*.cdf *.CDF *.nc *.mzML *.mzXML *.csv)")
        if paths:
            self._add_paths(paths)

    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with GC-MS runs")
        if d:
            files = gcms.find_gcms_files(d)
            if not files:
                error_box(self, "No .cdf / .mzML / .mzXML files found. Vendor raw folders (.D, .raw) must be "
                                "exported to netCDF/AIA or converted with msconvert first.")
                return
            self._add_paths([str(f) for f in files])

    def remove_selected(self):
        rows = sorted({i.row() for i in self.file_view.selectionModel().selectedRows()}, reverse=True)
        df = self.files.frame
        for r in rows:
            sid = df.iloc[r]["sample"]
            for d in (self.paths, self.chroms, self.peaks, self.idents):
                d.pop(sid, None)
        self.files.set_frame(df.drop(df.index[rows]).reset_index(drop=True))

    def _groups(self) -> pd.Series:
        df = self.files.frame
        g = {r.sample: (str(r.group).strip() or r.sample) for r in df.itertuples()}
        return pd.Series(g, dtype=object)

    # ------------------------------------------------------------- RI
    def detect_alkanes(self):
        sid = self._current()
        if sid is None or sid not in self.peaks:
            error_box(self, "Analyse the alkane-standard run first (select it and click 'Analyse selected').")
            return
        lad = gcms.find_alkanes(self.chroms[sid], self.peaks[sid], self.first_c.value())
        if len(lad) < 2:
            error_box(self, "Fewer than 2 alkane-like peaks found (m/z 57/71/85 series). Load a ladder CSV instead.")
            return
        self.alkanes = lad
        self.alk_info.setText(f"ladder: C{lad['carbon'].min()}-C{lad['carbon'].max()} from {sid}")

    def load_alkanes(self):
        path, _ = QFileDialog.getOpenFileName(self, "Alkane ladder (carbon, rt_min or rt_s)", "", "CSV (*.csv)")
        if path:
            self.alkanes = pd.read_csv(path)
            self.alk_info.setText(f"ladder: {len(self.alkanes)} alkanes from {path.split('/')[-1]}")

    def clear_alkanes(self):
        self.alkanes = None
        self.alk_info.setText("no alkane ladder: retention indices off")

    # ------------------------------------------------------------- analysis
    def _current(self):
        idx = self.file_view.currentIndex()
        if not idx.isValid():
            return None
        return self.files.frame.iloc[idx.row()]["sample"]

    def _work(self, sids, progress=None):
        index = self._get_index()
        gc, mc = self.gcfg(), self.mcfg()
        if index is not None:
            index.cfg = mc
        out = {}
        for k, sid in enumerate(sids):
            if progress:
                progress(k, len(sids), sid)
            out[sid] = gcms.analyse_one(self.chroms.get(sid) or self.paths[sid], index, gc, mc, self.alkanes,
                                        self.ri_sys.currentText(), sample_id=sid)
        return out

    def _store(self, out):
        for sid, (c, peaks, ident) in out.items():
            self.chroms[sid], self.peaks[sid], self.idents[sid] = c, peaks, ident
        df = self.files.frame.copy()
        for i, r in df.iterrows():
            idf = self.idents.get(r["sample"])
            if idf is not None:
                df.at[i, "peaks"] = str(len(idf))
                df.at[i, "identified"] = str(int((idf.get("confidence", pd.Series(dtype=float)) >= self.conf.value()).sum()))
        self.files.set_frame(df)
        if self.index is None:
            self.info.setText("Peaks detected. No spectral library installed - download or import one to name them.")

    def analyse_selected(self):
        sid = self._current()
        if sid is None:
            error_box(self, "Click a run in the list first.")
            return
        run_async(self, self._work, [sid], busy_text=f"Analysing {sid}...",
                  on_done=lambda out: (self._store(out), self.show_sample(sid)))

    def analyse_all(self):
        if not self.paths:
            error_box(self, "Open GC-MS runs first.")
            return
        sids = list(self.files.frame["sample"])

        def done(out):
            self._store(out)
            self._align()
            self.show_sample(sids[0])
            self.draw_overview()

        run_async(self, self._work, sids, progress=True, busy_text="Analysing GC-MS runs...", on_done=done)

    def _align(self):
        peaks = {s: self.peaks[s] for s in self.files.frame["sample"] if s in self.peaks}
        if not peaks:
            return
        table, ann = gcms.align_samples(peaks, self.idents, min_confidence=self.conf.value())
        if self.ident_only.isChecked():
            keep = ann.loc[ann["identified"], "feature"]
            table, ann = table[keep], ann[ann["identified"]]
        try:
            table = gcms.batch.normalise_areas(table, self.norm.currentText(), self.istd.text().strip())
        except ValueError as exc:
            error_box(self, str(exc))
        self.result = (table, ann)
        self.table_model.set_frame(table.T.reset_index().rename(columns={"index": "feature"})
                                   .merge(ann, on="feature", how="left"))
        n_id = int(ann["identified"].sum()) if not ann.empty else 0
        self.info.setText(f"{table.shape[0]} runs, {table.shape[1]} aligned features ({n_id} identified). "
                          "'Send table to Statistics' for PCA / volcano / heatmap / boxplots.")

    # ------------------------------------------------------------- display
    def show_sample(self, sid):
        c = self.chroms.get(sid)
        self.tic.clear()
        self.tic.addItem(self.markers)
        if c is None:
            try:
                c = gcms.read_gcms(self.paths[sid], sample_id=sid)
                self.chroms[sid] = c
            except Exception as exc:
                error_box(self, f"Could not read {sid}: {exc}")
                return
        self.tic.plot(c.rt_min, c.tic(), pen=pg.mkPen(GROUP_COLORS[0], width=1.2), name=sid)
        idf = self.idents.get(sid)
        self._shown = sid
        if idf is not None and not idf.empty:
            tic = c.tic()
            ks = [int(np.argmin(np.abs(c.rt_min - t))) for t in idf["rt_min"]]
            brushes = [pg.mkBrush("#2E9E5B" if cf >= 0.8 else "#F3A712" if cf >= 0.5 else "#C0392B")
                       for cf in idf["confidence"].fillna(0)]
            self.markers.setData(idf["rt_min"].to_numpy(), tic[ks], brush=brushes, data=list(range(len(idf))))
            cols = [c_ for c_ in ("peak", "rt_min", "ri", "name", "confidence", "category", "match_factor",
                                  "reverse_match", "probability", "delta_ri", "msi_level", "area", "snr",
                                  "top_ions", "alternatives") if c_ in idf]
            self.peak_model.set_frame(idf[cols])
        else:
            self.markers.setData([], [])
            self.peak_model.set_frame(pd.DataFrame())

    def _marker_clicked(self, _item, points, *a):
        if points:
            i = int(points[0].data())
            self.peak_view.selectRow(i)
            self._show_hit(i)

    def _row_clicked(self, idx):
        peak_no = self.peak_model.frame.iloc[idx.row()].get("peak")
        idf = self.idents.get(getattr(self, "_shown", None))
        if idf is None:
            return
        i = int(np.nonzero(idf["peak"].to_numpy() == peak_no)[0][0]) if peak_no is not None else idx.row()
        self._show_hit(i)

    def _show_hit(self, i):
        sid = getattr(self, "_shown", None)
        if sid not in self.peaks:
            return
        p = self.peaks[sid][i]
        r = self.idents[sid].iloc[i]
        lm = li = None
        lib_name = "no library hit"
        if r.get("lib_index") is not None and not pd.isna(r.get("lib_index")) and self.index is not None:
            e = self.index.entries[int(r["lib_index"])]
            lm, li, lib_name = e.mz, e.intensity, f"{e.name} ({e.source})"
        title = f"{sid}  RT {p.rt / 60:.3f} min" + (f"  RI {p.ri:.0f}" if p.ri else "")
        if r.get("match_factor") is not None and not pd.isna(r.get("match_factor")):
            title += f"  MF {r['match_factor']:.0f} / RMF {r['reverse_match']:.0f}"
        self.mirror.draw_with(viz.mirror_spectrum, p.mz, p.intensity, lm, li, title=title,
                              query_label="measured (deconvolved)", library_label=lib_name)

    def draw_overview(self):
        sids = [s for s in self.files.frame["sample"] if s in self.chroms]
        if not sids:
            error_box(self, "Analyse the runs first.")
            return
        first = getattr(self, "_shown", sids[0])
        idf = self.idents.get(first)
        lab = idf[idf["confidence"] >= self.conf.value()] if idf is not None else None
        items = [self.chroms[first]] + [self.chroms[s] for s in sids if s != first][:7]
        self.overview.draw_with(viz.chromatogram, items, labels=lab, groups=self._groups(),
                                title=f"TIC - identified compounds labelled ({first})")

    # ------------------------------------------------------------- export / stats
    def to_stats(self):
        if self.result is None:
            self._align()
        if self.result is None:
            error_box(self, "Analyse the runs first.")
            return
        table, _ = self.result
        w = self.window()
        if hasattr(w, "stats"):
            w.stats.extra_tables["GC-MS areas"] = table
            w.stats.extra_tables["GC-MS areas:labels"] = pd.DataFrame({"Label": self._groups().reindex(table.index)})
            w.stats._refresh_meta()
            w.stats.source.setCurrentText("GC-MS areas")
            w.tabs.setCurrentWidget(w.stats)

    def export(self):
        if self.result is None and not self.idents:
            error_box(self, "Nothing to export yet.")
            return
        d = QFileDialog.getExistingDirectory(self, "Export GC-MS results to folder")
        if not d:
            return
        from pathlib import Path
        out = Path(d)
        for sid, idf in self.idents.items():
            idf.to_csv(out / f"{sid}_gcms_peaks.csv", index=False)
        if self.result is not None:
            self.result[0].to_csv(out / "gcms_area_table.csv")
            self.result[1].to_csv(out / "gcms_features.csv", index=False)
        self.info.setText(f"Exported GC-MS results to {out}")


def _row(*widgets):
    h = QHBoxLayout()
    for w in widgets:
        h.addWidget(w)
    h.addStretch(1)
    return h

