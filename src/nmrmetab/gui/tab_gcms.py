"""GC-MS tab: open runs (netCDF/AIA, mzML, mzXML), detect + deconvolve peaks,
retention indices from an alkane ladder, library search (MoNA FiehnLib /
MoNA GC-MS / MassBank / HMDB / NIST-export MSP), cross-sample alignment and
an area table for the Statistics tab."""
from __future__ import annotations

from pathlib import Path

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
        self.alkanes = None
        self.standards = None
        self.reference = None          # authentic standards measured with the same method
        self.hits: dict = {}           # sample -> {lib_index: (m/z, intensity, name, source)}
        self.runner = None
        g0 = gcms.GCMSConfig()
        from ..library.online import ORGANISMS
        c0 = gcms.ContaminantConfig()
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
        # library scope (like the NMR sample-type / organism libraries)
        self.data_type = combo([f"{k} - {v}" for k, v in gcms.DATA_TYPES.items()], None,
                               "derivatisation chemistry of the samples; other chemistries are penalised/skipped")
        self.sample_type = combo(["(any)"] + list(gcms.GC_PANELS), "(any)",
                                 "compound classes and metabolites expected in this sample type")
        self.organism = combo(["(any)"] + [f"{k} - {v}" for k, v in ORGANISMS.items()], "(any)",
                              "compounds of the organism's KEGG metabolic network (downloaded once, then cached)")
        self.scope_mode = combo(["prefer", "restrict", "off"], "prefer",
                                "prefer: out-of-scope hits lose score points; restrict: they are not searched")
        self.scope_pen = dspin(60, 0, 500, 10, 0, "score points subtracted from out-of-scope hits (prefer mode)")
        self.keep_unmapped = check("keep compounds without a KEGG id (organism filter)", True)
        self.scope_info = label("")
        # contaminants
        self.cont_on = check("Detect contaminants / artefacts", True)
        self.cont_action = combo(["flag", "remove"], "flag", "flag: keep and mark; remove: delist from tables")
        self.cont_cats = {k: check(k, True, v) for k, v in gcms.CATEGORIES.items()}
        self.cont_user = QLineEdit("")
        self.cont_user.setPlaceholderText("extra names, comma separated (e.g. squalene, DEHP)")
        self.blank_grp = QLineEdit(c0.blank_group)
        self.blank_ratio = dspin(c0.blank_ratio, 1, 100, 0.5, 1, "feature is a blank contaminant if sample/blank area < this")
        self.recover = check("Recover small peaks under contaminant peaks", c0.recover)
        self.rec_snr = dspin(c0.recover_snr, 2, 100, 1, 1, "minimum S/N of a recovered peak on the residual")
        self.clean_ms = check("Strict spectra (drop sparse library records, MW check)", False)
        # retention alignment
        self.align_mode = combo(["none", "alkanes", "fames", "standards"], "none",
                                "warp every run onto a reference run through markers present in all runs")
        self.std_info = label("")
        self.ref_info = label("no standard run: names come from the library only")
        self.gapfill = check("Fill gaps from raw data", True,
                             "features missed in some runs are re-integrated from the raw data (quant ion at the "
                             "expected time; MZmine / MS-DIAL gap filling)")
        self.merge_der = check("Merge derivative forms of a metabolite", False,
                               "sum MeOX syn/anti isomers and different TMS derivatives of the same metabolite "
                               "into one feature")
        # stacked figure
        self.stack_mode = combo(list(viz.STACK_MODES), "offset")
        self.stack_ion = QLineEdit("")
        self.stack_ion.setPlaceholderText("TIC (or m/z for an EIC)")
        self.stack_norm = check("normalise", True)
        self.stack_lab = check("label identified peaks", False)
        self.stack_canvas = MplCanvas(size=(10, 6))
        self.stack_canvas.publish_as = "GC-MS"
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
                                         button("Remove", self.remove_selected)),
                                    _row(button("MS File Converter (raw -> mzML)...", self.convert_files,
                                                "separate window: vendor raw (Thermo .raw, Agilent/Bruker .d, Sciex "
                                                ".wiff) -> mzML / mzXML / netCDF / CSV saved where you choose"),
                                         button("Spectrum viewer...", lambda: self.view_spectra(),
                                                "Thermo-style raw chromatogram + mass spectrum viewer (no smoothing)"))],
                            form=False))
        lv.addWidget(group("Spectral library", [self.source,
                                                _row(button("Download", self.download,
                                                            "download the selected public library (once)"),
                                                     button("Import MSP...", self.import_msp,
                                                            "NIST MS Search export (lib2nist -> MSP), Golm, "
                                                            "in-house ..."),
                                                     button("Import HMDB...", self.import_hmdb,
                                                            "browser-downloaded HMDB GC-MS spectra zip")),
                                                _row(button("Download all open", self.download_all,
                                                            "FiehnLib, MoNA GC-MS, volatile and GC-HRMS libraries"),
                                                     button("Other libraries (GMD, NIST, Cayman)...",
                                                            self.manual_sources)),
                                                self.use_pred, self.lib_info], form=False))
        lv.addWidget(group("Library scope (sample type / organism)",
                           [("data type", self.data_type), ("sample type", self.sample_type),
                            ("organism", self.organism), ("mode", self.scope_mode),
                            ("out-of-scope penalty", self.scope_pen), self.keep_unmapped,
                            _row(button("Check scope", self.check_scope)), self.scope_info]))
        lv.addWidget(group("Contaminants and artefacts",
                           [self.cont_on, ("action", self.cont_action)] + list(self.cont_cats.values()) +
                           [("own list", self.cont_user), ("blank group", self.blank_grp),
                            ("blank ratio", self.blank_ratio), self.recover, ("recovery S/N", self.rec_snr),
                            self.clean_ms]))
        lv.addWidget(group("Peak detection", [("smoothing (scans)", self.smooth), ("baseline", self.baseline),
                                              ("baseline window", self.bwin), ("min S/N", self.snr),
                                              ("min width", self.minw), self.decon, ("min ion correlation", self.corr),
                                              ("ignore m/z", self.excl), ("RT window", self.rtwin)]))
        lv.addWidget(group("Retention index", [("RI system", self.ri_sys), ("first alkane C", self.first_c),
                                               _row(button("Detect alkanes in run", self.detect_alkanes),
                                                    button("Load ladder CSV...", self.load_alkanes),
                                                    button("Clear", self.clear_alkanes)),
                                               self.alk_info,
                                               ("RT alignment", self.align_mode),
                                               _row(button("Detect FAMEs in run", self.detect_fames,
                                                           "FAME markers (m/z 74/87 + M+) -> Fiehn RI ladder"),
                                                    button("Load standards CSV...", self.load_standards,
                                                           "columns name, rt_min (e.g. ribitol, spiked FAMEs, "
                                                           "d27-myristic acid)")),
                                               self.std_info, self.gapfill, self.merge_der]))
        lv.addWidget(group("Authentic standard (same GC method)",
                           [_row(button("Use selected run (37-FAME mix)", self.reference_from_run,
                                        "finds the components of the Supelco 37-component FAME mix in the selected run "
                                        "(chain-length ladder + molecular ions); samples that agree in retention time "
                                        "AND spectrum are then named with MSI level 1"),),
                            _row(button("Load...", self.load_reference), button("Save...", self.save_reference),
                                 button("Clear", self.clear_reference)), self.ref_info], form=False))
        lv.addWidget(group("Identification and table", [("min match factor", self.min_match),
                                                        ("RI window", self.ri_win), self.use_ri,
                                                        ("min confidence", self.conf), ("normalise areas", self.norm),
                                                        ("internal standard", self.istd), self.ident_only]))
        run = button("▶  Quick batch: analyse all runs", self.analyse_all,
                     "detect, identify and align every run with the settings above, then build the area table")
        run.setMinimumHeight(36)
        from .common import RUN_BUTTON_STYLE
        run.setStyleSheet(RUN_BUTTON_STYLE)
        self.run_btn = run
        lv.addWidget(run)
        self.stop_btn = button("■  Stop analysis", self.stop, "stop the running batch; earlier results are kept")
        self.stop_btn.setMinimumHeight(32)
        self.stop_btn.hide()
        lv.addWidget(self.stop_btn)
        self.left = left
        lv.addLayout(_row(button("Analyse selected", self.analyse_selected),
                          button("Send table to Statistics", self.to_stats),
                          button("Export...", self.export)))
        lv.addWidget(self.info)
        lv.addStretch(1)
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(left); sc.setMinimumWidth(450)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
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
        w4 = QWidget(); l4 = QVBoxLayout(w4)
        l4.addLayout(_row(label("layout"), self.stack_mode, label("trace"), self.stack_ion, self.stack_norm,
                          self.stack_lab, button("Draw", self.draw_stacked),
                          button("Save figure...", lambda: self.stack_canvas.save(self))))
        l4.addWidget(self.stack_canvas, 1)
        right.addTab(w4, "Stacked runs (R style)")
        self.cont_model = PandasModel()
        w5 = QWidget(); l5 = QVBoxLayout(w5); l5.addWidget(make_table(self.cont_model))
        right.addTab(w5, "Contaminants")
        split = QSplitter(Qt.Horizontal)
        split.addWidget(sc); split.addWidget(right)
        split.setSizes([470, 950])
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
        strict = self.clean_ms.isChecked()
        return gcms.MatchConfig(min_match=self.min_match.value(), ri_window=self.ri_win.value(),
                                use_ri=self.use_ri.isChecked(), include_predicted=self.use_pred.isChecked(),
                                min_library_ions=5 if strict else 0, mw_check=strict)

    def scope(self) -> gcms.LibraryScope:
        st = self.sample_type.currentText()
        org = self.organism.currentText()
        return gcms.LibraryScope(data_type=self.data_type.currentText().split(" - ")[0],
                                 sample_type=None if st == "(any)" else st,
                                 organism=None if org == "(any)" else org.split(" - ")[0],
                                 mode=self.scope_mode.currentText(), penalty=self.scope_pen.value(),
                                 keep_unmapped=self.keep_unmapped.isChecked(),
                                 extra_names=tuple(x for x in [self.istd.text().strip()] if x))

    def ccfg(self):
        if not self.cont_on.isChecked():
            return None
        return gcms.ContaminantConfig(
            categories=tuple(k for k, c in self.cont_cats.items() if c.isChecked()),
            action=self.cont_action.currentText(),
            user_names=tuple(x.strip() for x in self.cont_user.text().split(",") if x.strip()),
            blank_group=self.blank_grp.text().strip(), blank_ratio=self.blank_ratio.value(),
            recover=self.recover.isChecked(), recover_snr=self.rec_snr.value())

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

    def check_scope(self):
        scope = self.scope()

        def work():
            if self.library is None:
                self.library = gcms.load_gcms_libraries()
            return gcms.scope_summary(self.library, scope)

        run_async(self, work, busy_text="Classifying library spectra...",
                  on_done=lambda d: self.scope_info.setText(
                      f"{d['in_scope']:,} of {d['entries']:,} spectra in scope<br><small>data types: " +
                      ", ".join(f"{k} {v:,}" for k, v in d["data_types"].items()) +
                      (f"; KEGG-mapped {d['kegg_mapped']:,}" if d["kegg_mapped"] else "") + "</small>"))

    def download_all(self):
        run_async(self, gcms.fetch_all, progress=True, busy_text="Downloading open GC-MS libraries...",
                  on_done=lambda d: (self._lib_status(), self.info.setText(
                      "; ".join(f"{k}: {'ok' if not str(v).startswith('failed') else v}" for k, v in d.items()))))

    def manual_sources(self):
        from PySide6.QtWidgets import QMessageBox
        txt = "".join(f"<p><b>{v['label']}</b><br>{v['where']}<br><i>({v['why']})</i></p>"
                      for v in gcms.MANUAL_SOURCES.values())
        QMessageBox.information(self, "Libraries to download yourself",
                                txt + "<p>Then use <b>Import MSP...</b>. Imported files are kept in "
                                f"{gcms.GCMS_LIB_DIR}.</p>")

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
    def _running(self) -> bool:
        """True (with a hint) while a batch runs - the run list must not change under it."""
        if self.runner is None:
            return False
        self.info.setText("<b>The batch is still running.</b> Wait until it has finished or press Stop analysis.")
        return True

    def _add_paths(self, paths):
        if self._running():
            return
        from ..gcms.convert import is_vendor
        vendor = [str(p) for p in paths if is_vendor(p)]
        paths = [p for p in paths if not is_vendor(p)]
        if vendor:
            self.convert_files(vendor)
            self.info.setText(f"{len(vendor)} vendor raw file(s) sent to the MS File Converter - convert them to "
                              "mzML / netCDF first, then open the converted files here.")
        if not paths:
            return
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
        paths, _ = QFileDialog.getOpenFileNames(
            self, "GC-MS runs (converted: mzML / mzXML / netCDF)", "",
            "GC-MS runs (*.cdf *.CDF *.nc *.mzML *.mzXML *.csv);;netCDF / AIA (*.cdf *.CDF *.nc);;"
            "mzML / mzXML (*.mzML *.mzXML);;All files (*)")
        if paths:
            self._add_paths(paths)

    def convert_files(self, paths=None):
        """Open the separate MS File Converter window (vendor raw -> mzML ...)."""
        from .converter_window import ConverterWindow
        win = getattr(self, "_converter", None)
        if win is None or not win.isVisible():
            win = ConverterWindow(None, paths=paths or [], on_open=self._add_paths, on_view=self.view_spectra)
            self._converter = win
        else:
            for p in paths or []:
                win.add_path(p)
        win.show(); win.raise_(); win.activateWindow()

    def view_spectra(self, paths=None):
        """Open the Thermo-style chromatogram / spectrum viewer window."""
        from .spectrum_viewer import SpectrumViewer
        if paths is None:
            sid = self._current()
            paths = [self.paths[sid]] if sid in self.paths else list(self.paths.values())
        v = SpectrumViewer(None, paths=paths)
        self._viewers = [w for w in getattr(self, "_viewers", []) if w.isVisible()] + [v]
        v.show()

    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with GC-MS runs")
        if d:
            files = gcms.find_gcms_files(d)
            if not files:
                error_box(self, "No GC-MS runs found (.raw, .d, .wiff, .cdf, .mzML, .mzXML).")
                return
            self._add_paths([str(f) for f in files])

    def remove_selected(self):
        if self._running():
            return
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

    def detect_fames(self):
        sid = self._current()
        if sid is None or sid not in self.peaks:
            error_box(self, "Analyse the FAME-marker run first (select it and click 'Analyse selected').")
            return
        lad = gcms.find_fames(self.peaks[sid])
        if len(lad) < 2:
            error_box(self, "Fewer than 2 FAME markers found (m/z 74 base peak, m/z 87, molecular ion).")
            return
        self.alkanes = lad[["carbon", "rt_s", "ri"]]
        self.ri_sys.setCurrentText("fiehn")
        self.alk_info.setText(f"FAME ladder C{lad['carbon'].min()}-C{lad['carbon'].max()} from {sid} (Fiehn RI)")

    def load_standards(self):
        path, _ = QFileDialog.getOpenFileName(self, "Retention standards (name, rt_min)", "", "CSV (*.csv)")
        if path:
            df = pd.read_csv(path)
            df.columns = [c.lower().strip() for c in df.columns]
            if not {"name", "rt_min"} <= set(df.columns):
                error_box(self, "The CSV needs the columns name and rt_min.")
                return
            self.standards = df
            self.align_mode.setCurrentText("standards")
            self.std_info.setText(f"{len(df)} retention standards: " + ", ".join(df["name"].astype(str)[:6]))

    def clear_alkanes(self):
        self.alkanes = None
        self.alk_info.setText("no alkane ladder: retention indices off")

    # ------------------------------------------------------------- analysis
    def _current(self):
        idx = self.file_view.currentIndex()
        if not idx.isValid():
            return None
        return self.files.frame.iloc[idx.row()]["sample"]

    def _job(self, sids, **kw) -> gcms.BatchJob:
        """Every setting, read once on the user-interface thread."""
        src = [(s, self.paths[s] if Path(self.paths.get(s, "")).exists() and self.paths.get(s) else self.chroms.get(s))
               for s in sids]
        return gcms.BatchJob(runs=src, gcfg=self.gcfg(), mcfg=self.mcfg(), scope=self.scope(),
                             contaminants=self.ccfg(), alkanes=self.alkanes, ri_system=self.ri_sys.currentText(),
                             reference=self.reference, groups=self._groups(), alignment=self.align_mode.currentText(),
                             standards=self.standards, min_confidence=self.conf.value(),
                             merge_derivatives=self.merge_der.isChecked(), normalisation=self.norm.currentText(),
                             internal_standard=self.istd.text().strip(), **kw)

    def _run_job(self, job, on_done):
        """Start ``job`` in its own process with the settings locked."""
        from .process_runner import Lock, ProcessRunner
        if self._running():
            return
        self.info.setText(f"<b>Analysing {len(job.runs)} run(s) in the background.</b> The settings are locked until "
                          "it has finished; everything else in the program can be used.")
        lock = Lock(self.left, keep=(self.stop_btn,))
        self.run_btn.hide()
        self.stop_btn.show()

        def end(state):
            lock.release()
            self.run_btn.show()
            self.stop_btn.hide()
            self.runner = None
            if state != "done":
                self.info.setText("Analysis stopped - earlier results are unchanged." if state == "cancelled" else
                                  "The analysis failed - see Help > Error log for the cause.")
        self.runner = ProcessRunner(self, gcms.run_batch_job, job, operation="GC-MS batch analysis",
                                    on_done=on_done, on_end=end)

    def stop(self):
        if self.runner is not None:
            self.runner.cancel()

    def _store(self, out: gcms.BatchOutput):
        for sid in out.chromatograms:
            self.chroms[sid], self.peaks[sid], self.idents[sid] = \
                out.chromatograms[sid], out.peaks[sid], out.identifications[sid]
            self.hits[sid] = out.hits      # library numbering depends on the scope used for this run
        failed = {r.get("item", "") for r in out.failures}
        df = self.files.frame.copy()
        for i, r in df.iterrows():
            idf = self.idents.get(r["sample"])
            if idf is not None:
                df.at[i, "peaks"] = str(len(idf))
            if str(self.paths.get(r["sample"], r["sample"])) in failed or r["sample"] in failed:
                df.at[i, "peaks"], df.at[i, "identified"] = "FAILED", "see error log"
            elif idf is not None:
                df.at[i, "identified"] = str(int((idf.get("confidence", pd.Series(dtype=float)) >= self.conf.value()).sum()))
        self.files.set_frame(df)
        if not out.has_library:
            self.info.setText("Peaks detected. No spectral library installed - download or import one to name them.")

    def analyse_selected(self):
        sid = self._current()
        if sid is None:
            error_box(self, "Click a run in the list first.")
            return
        self._run_job(self._job([sid], gap_fill=False),
                      on_done=lambda out: (self._store(out), self._report(out, 1), self.show_sample(sid)))

    def _report(self, out, n):
        """Summary line, with the runs that failed."""
        txt = ""
        if len(out.failures):
            txt = (f"<br><b style='color:#B3261E'>{len(out.failures)} of {n} runs could not be analysed</b> (" +
                   "; ".join(f"{Path(str(r.get('item', ''))).name}: {r.get('message', '')[:80]}"
                             for r in out.failures[:4]) + ") - details in Help &gt; Error log.")
        if n == 1 and out.has_library:
            idf = next(iter(out.identifications.values()))
            self.info.setText(f"{len(idf)} peaks, {int((idf['confidence'] >= self.conf.value()).sum())} identified.")
        if txt:
            self.info.setText(self.info.text() + txt)

    # ------------------------------------------------------------- authentic standards
    def reference_from_run(self):
        sid = self._current()
        if sid is None or sid not in self.peaks:
            error_box(self, "Analyse the standard run first (select it and click 'Analyse selected').")
            return
        try:
            self.reference = gcms.Reference.from_fame37(self.peaks[sid], name=f"37 FAME mix ({sid})")
        except ValueError as exc:
            error_box(self, str(exc))
            return
        self._ref_status()

    def _ref_status(self):
        r = self.reference
        self.ref_info.setText("no standard run: names come from the library only" if r is None else
                              f"<b>{r.name}</b>: {len(r)} compounds<br><small>" +
                              ", ".join(e.get("lipid") or e["name"] for e in r.entries) + "</small>")

    def load_reference(self):
        path, _ = QFileDialog.getOpenFileName(self, "Authentic standards", "", "nmrmetab reference (*.json)")
        if path:
            try:
                self.reference = gcms.Reference.load(path)
            except (ValueError, KeyError, OSError) as exc:
                error_box(self, f"Could not read this reference file: {exc}")
                return
            self._ref_status()

    def save_reference(self):
        if self.reference is None:
            error_box(self, "Nothing to save: use a standard run first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save authentic standards", "gcms_standards.json",
                                              "nmrmetab reference (*.json)")
        if path:
            self.reference.save(path)

    def clear_reference(self):
        self.reference = None
        self._ref_status()

    def analyse_all(self):
        if not self.paths:
            error_box(self, "Open GC-MS runs first.")
            return
        sids = list(self.files.frame["sample"])

        def done(out):
            self._store(out)
            self._show_table(out.table, out.aligned, out.contaminants, out.notes)
            self._report(out, len(sids))
            self.show_sample(next(iter(out.chromatograms)))
            self.draw_overview()

        self._run_job(self._job(sids, gap_fill=self.gapfill.isChecked(), identified_only=self.ident_only.isChecked()),
                      on_done=done)

    def _show_table(self, table, ann, contaminants, notes):
        self.cont_model.set_frame(contaminants if contaminants is not None else pd.DataFrame())
        self.result = (table, ann)
        self.table_model.set_frame(table.T.reset_index().rename(columns={"index": "feature"})
                                   .merge(ann, on="feature", how="left"))
        n_id = int(ann["identified"].sum()) if not ann.empty else 0
        n_c = 0 if contaminants is None else len(contaminants)
        self.info.setText(f"{table.shape[0]} runs, {table.shape[1]} aligned features ({n_id} identified, "
                          f"{n_c} contaminant entries). " + " ".join(notes) +
                          " 'Send table to Statistics' for PCA / volcano / heatmap / boxplots.")

    # ------------------------------------------------------------- display
    def show_sample(self, sid):
        c = self.chroms.get(sid)
        self.tic.clear()
        self.tic.addItem(self.markers)
        if c is None:
            if sid not in self.paths:
                return

            def loaded(c, sid=sid):
                self.chroms[sid] = c
                self.show_sample(sid)
            run_async(self, lambda: gcms.read_gcms(self.paths[sid], sample_id=sid).light(), on_done=loaded,
                      busy_text=f"Reading {sid}...")
            return
        item = self.tic.plot(c.rt_min, c.tic(), pen=pg.mkPen(GROUP_COLORS[0], width=1), name=sid)
        item.setDownsampling(auto=True, method="peak")     # keeps every peak top, no visual smoothing
        item.setClipToView(True)
        idf = self.idents.get(sid)
        self._shown = sid
        if idf is not None and not idf.empty:
            tic = c.tic()
            ks = [int(np.argmin(np.abs(c.rt_min - t))) for t in idf["rt_min"]]
            brushes = [pg.mkBrush("#2E9E5B" if cf >= 0.8 else "#F3A712" if cf >= 0.5 else "#C0392B")
                       for cf in idf["confidence"].fillna(0)]
            self.markers.setData(idf["rt_min"].to_numpy(), tic[ks], brush=brushes, data=list(range(len(idf))))
            cols = [c_ for c_ in ("peak", "rt_min", "rt_aligned_min", "ri", "name", "confidence", "category",
                                  "contaminant", "recovered", "marker", "in_scope", "match_factor",
                                  "reverse_match", "probability", "delta_ri", "msi_level", "reference_similarity", "source", "area", "snr",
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
        ref = next((e for e in self.reference.entries if e["name"] == r["name"]), None) \
            if self.reference is not None and str(r.get("source", "")).startswith("standard:") else None
        if ref is not None:
            lm, li, lib_name = np.asarray(ref["mz"]), np.asarray(ref["intensity"]), f"{ref['name']} (your standard)"
        elif r.get("lib_index") is not None and not pd.isna(r.get("lib_index")) and int(r["lib_index"]) in self.hits.get(sid, {}):
            lm, li, nm, src = self.hits[sid][int(r["lib_index"])]
            lib_name = f"{nm} ({src})"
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

    def draw_stacked(self):
        sids = [s for s in self.files.frame["sample"] if s in self.chroms or s in self.paths]
        if not sids:
            error_box(self, "Open GC-MS runs first.")
            return
        todo = [s for s in sids if s not in self.chroms]
        if todo:
            def work(progress=None):
                out = {}
                for i, s in enumerate(todo):
                    if progress:
                        progress(i, len(todo), f"reading {s}")
                    out[s] = gcms.read_gcms(self.paths[s], sample_id=s).light()
                return out
            run_async(self, work, progress=True, busy_text="Reading runs...",
                      on_done=lambda out: (self.chroms.update(out), self.draw_stacked()))
            return
        t = self.stack_ion.text().strip()
        ion = float(t) if t.replace(".", "", 1).isdigit() else None
        labels = None
        if self.stack_lab.isChecked():
            labels = {s: d[d["confidence"] >= self.conf.value()] for s, d in self.idents.items() if s in sids}
        g = self._groups()
        self.stack_canvas.draw_with(viz.stacked_chromatograms, [self.chroms[s] for s in sids],
                                    mode=self.stack_mode.currentText(), groups=g if g.nunique() < len(g) else None,
                                    ion=ion, labels=labels, normalize=self.stack_norm.isChecked(),
                                    exclude_mz=self.gcfg().exclude_mz or None,
                                    rt_window=self.gcfg().rt_window and [x / 60 for x in self.gcfg().rt_window],
                                    title="TIC" if ion is None else f"EIC m/z {ion:g}")

    # ------------------------------------------------------------- export / stats
    def to_stats(self):
        if self.result is None:
            error_box(self, "Run 'Quick batch: analyse all runs' first - it builds the area table.")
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
        if len(self.cont_model.frame):
            self.cont_model.frame.to_csv(out / "gcms_contaminants.csv", index=False)
        self.info.setText(f"Exported GC-MS results to {out}")


def _row(*widgets):
    h = QHBoxLayout()
    for w in widgets:
        h.addWidget(w)
    h.addStretch(1)
    return h

