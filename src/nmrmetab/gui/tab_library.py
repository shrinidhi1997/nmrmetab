"""Library tab: browse/search the reference library, view simulated spectra,
add in-house standards from measured spectra, import peak tables."""
from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QInputDialog, QLineEdit, QSplitter,
                               QVBoxLayout, QWidget)

from ..library import Library, compound_spectrum, load_default_library, user_library_dir
from ..library.inhouse import compound_from_spectrum, import_peak_table
from .common import (run_async, combo, PandasModel, SpectrumPlot, button, check, dspin, error_box, group, label,
                     make_table, parse_regions)


class LibraryTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.search = QLineEdit(); self.search.setPlaceholderText("search name / BMRB id / KEGG id")
        self.search.textChanged.connect(self.refresh)
        self.ecoli = check("E. coli only", False); self.ecoli.toggled.connect(self.refresh)
        self.inhouse = check("in-house only", False); self.inhouse.toggled.connect(self.refresh)
        self.hsqc_only = check("with HSQC data", False); self.hsqc_only.toggled.connect(self.refresh)
        from .tab_identify import LibraryOptions
        from ..library.online import ORGANISMS
        self.opts = LibraryOptions()
        self.use_filters = check("apply organism / sample-type / solvent filters", False)
        self.use_filters.toggled.connect(self.refresh)
        for w in (self.opts.org, self.opts.panel, self.opts.solvent):
            w.currentTextChanged.connect(self.refresh)
        self.org_code = combo([f"{k} - {v}" for k, v in ORGANISMS.items()], "eco - Escherichia coli K-12 MG1655",
                              "any KEGG organism code can be typed, e.g. 'pfa', 'eco', 'kpn'")
        self.org_code.setEditable(True)
        self.field = dspin(600, 40, 1200, 50, 1, suffix=" MHz")
        self.lw = dspin(1.0, 0.1, 10, 0.1, 2, suffix=" Hz")
        self.model = PandasModel()
        self.view = make_table(self.model)
        self.view.clicked.connect(self.show_compound)
        self.cl_model = PandasModel()
        self.plot = SpectrumPlot()
        self.info = label("")
        left = QWidget(); ll = QVBoxLayout(left)
        ll.addWidget(self.search)
        ll.addLayout(self._row(self.ecoli, self.inhouse, self.hsqc_only))
        ll.addWidget(self.view, 1)
        ll.addWidget(group("Simulation", [("field", self.field), ("line width", self.lw)]))
        ll.addWidget(group("Filter like the Identification tab", [self.use_filters, self.opts], form=False))
        ll.addWidget(group("Online libraries", [
            label("Organism metabolism (KEGG): tags every compound found in that organism's enzymatic "
                  "reactions; cached for offline use."),
            self.org_code,
            button("Fetch selected organism from KEGG", lambda: self.fetch_organism(False)),
            button("Fetch all listed organisms", lambda: self.fetch_organism(True)),
            button("Update BMRB library from the internet...", self.update_bmrb,
                   "download new BMRB metabolomics entries and rebuild the library (1D + HSQC)"),
            button("Get GISSMO spin systems...", self.get_gissmo,
                   "exact multiplets of ~600 BMRB compounds, fitted to measured spectra; they replace the peak-table "
                   "entries of the same compounds. About 20-30 minutes the first time, resumes when interrupted"),
            button("Import HMDB NMR peak lists (zip)...", self.import_hmdb,
                   "HMDB blocks automated download: get the 'NMR peak lists' archive from hmdb.ca in a browser"),
            button("Import long-format peak table (CSV)...", self.import_long_csv)], form=False))
        ll.addWidget(button("Add in-house standard from selected sample...", self.add_standard,
                            "turn a measured standard into a library entry (MSI level 1)"))
        ll.addWidget(button("Import peak table CSV...", self.import_csv,
                            "columns: compound_name, ppm [, nH, multiplicity, c_ppm, compound_id]"))
        ll.addWidget(button("Open user library...", self.open_user))
        ll.addWidget(button("Export library peak table...", self.export))
        from PySide6.QtWidgets import QScrollArea
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(left); scroll.setMinimumWidth(420)
        left = scroll
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.plot); right.addWidget(make_table(self.cl_model))
        sp = QSplitter(); sp.addWidget(left); sp.addWidget(right); sp.setStretchFactor(1, 1)
        lay = QVBoxLayout(self); lay.addWidget(sp, 1); lay.addWidget(self.info)
        state.signals.library_changed.connect(lambda: self.refresh() if self._loaded else None)
        self._loaded = False   # the library is loaded when the tab is first shown (faster start-up)

    def showEvent(self, ev):
        super().showEvent(ev)
        if not self._loaded:
            self._loaded = True
            self.refresh()

    @staticmethod
    def _row(*w):
        h = QHBoxLayout()
        for x in w:
            h.addWidget(x)
        h.addStretch(1)
        return h

    def library(self) -> Library:
        from .tab_identify import all_libraries
        return all_libraries(self.state)

    def refresh(self):
        self._loaded = True
        from .tab_identify import get_library
        full = self.library()
        lib = get_library(self.state, self.opts.options()) if self.use_filters.isChecked() else full
        txt = self.search.text().strip()
        comps = lib.search(txt) if txt else list(lib)
        if self.ecoli.isChecked():
            comps = [c for c in comps if c.ecoli or "eco" in c.organisms]
        if self.inhouse.isChecked():
            comps = [c for c in comps if "in-house" in c.tags]
        if self.hsqc_only.isChecked():
            comps = [c for c in comps if c.hsqc_peaks()]
        df = pd.DataFrame([{"id": c.id, "name": c.name, "clusters": len(c.visible_clusters()),
                            "HSQC peaks": len(c.hsqc_peaks()), "protons": c.total_protons,
                            "formula": c.formula, "kegg": c.kegg, "solvent": c.solvent,
                            "organisms": ",".join(c.organisms[:6]) + ("..." if len(c.organisms) > 6 else ""),
                            "source": c.source, "tags": ",".join(c.tags)} for c in comps[:5000]])
        self.model.set_frame(df)
        srcs = pd.Series([c.source.split()[0] for c in full]).value_counts().to_dict()
        self.info.setText(f"{len(full)} compounds loaded ({', '.join(f'{k}: {v}' for k, v in srcs.items())}); "
                          f"showing {len(df)}.")

    # ------------------------------------------------------------ online sources
    def _bump(self):
        self.state.library_version = getattr(self.state, "library_version", 0) + 1
        self.state.signals.library_changed.emit()

    def fetch_organism(self, all_common=False):
        from ..library.online import ORGANISMS, annotate_organisms
        if all_common:
            orgs = list(ORGANISMS)
        else:
            code = self.org_code.currentText().split(" - ")[0].strip().lower()
            if not code:
                return
            orgs = [code]
        lib = self.library()
        run_async(self, annotate_organisms, lib, orgs, progress=True,
                  on_done=lambda counts: (self._bump(), self.info.setText(
                      "KEGG organism data cached: " + ", ".join(f"{k}: {v} compounds" for k, v in counts.items()))),
                  busy_text="Downloading organism metabolism from KEGG...")

    def update_bmrb(self):
        from ..library.bmrb import build_from_cache
        from ..library.online import default_bmrb_cache, update_bmrb
        d = QFileDialog.getExistingDirectory(self, "BMRB cache folder (existing downloads are reused)",
                                             str(default_bmrb_cache()))
        if not d:
            return

        def work(progress=None):
            n = update_bmrb(d, progress=progress)
            lib = build_from_cache(d)
            out = user_library_dir() / "bmrb_library.json.gz"
            lib.save(out)
            return n, len(lib), out

        run_async(self, work, progress=True, busy_text="Downloading BMRB metabolomics entries...",
                  on_done=lambda r: (self._bump(), self.info.setText(
                      f"Downloaded {r[0]} new BMRB entries; library rebuilt with {r[1]} compounds -> {r[2]}")))

    def get_gissmo(self):
        from ..library.online import install_gissmo
        run_async(self, install_gissmo, progress=True, busy_text="Downloading GISSMO spin systems...",
                  on_done=lambda r: (self._bump(), self.info.setText(f"GISSMO: {r[0]} compounds -> {r[1]}")))

    def import_hmdb(self):
        from ..library.online import hmdb_names_from_library, import_hmdb_peaklists
        path, _ = QFileDialog.getOpenFileName(
            self, "HMDB NMR peak lists (zip from hmdb.ca > Downloads, or any file inside the unzipped folder)",
            "", "HMDB peak lists (*.zip *.txt)")
        if not path:
            return
        src = path if path.lower().endswith(".zip") else str(__import__("pathlib").Path(path).parent)
        names = hmdb_names_from_library(self.library())

        def work(progress=None):
            lib = import_hmdb_peaklists(src, names, progress)
            out = user_library_dir() / "hmdb_peaklists.json.gz"
            lib.save(out)
            return len(lib), out

        run_async(self, work, progress=True, busy_text="Importing HMDB peak lists...",
                  on_done=lambda r: (self._bump(), self.info.setText(f"Imported {r[0]} HMDB compounds -> {r[1]}")))

    def import_long_csv(self):
        from ..library.online import hmdb_names_from_library, import_peak_csv_library
        path, _ = QFileDialog.getOpenFileName(self, "Long-format peak table (compound_id, shift_ppm, intensity...)",
                                              "", "CSV (*.csv)")
        if not path:
            return
        lib = import_peak_csv_library(path, hmdb_names_from_library(self.library()), "HMDB")
        from pathlib import Path
        out = user_library_dir() / f"{Path(path).stem}.json.gz"
        lib.save(out)
        self._bump()
        self.info.setText(f"Imported {len(lib)} compounds -> {out}")

    def show_compound(self, idx):
        cid = self.model.frame.iloc[idx.row()]["id"]
        c = self.library()[cid]
        import numpy as np
        hs = c.hsqc_peaks()
        if not c.clusters:
            self.plot.clear_curves()
            self.cl_model.set_frame(pd.DataFrame([{"1H ppm": h, "13C ppm": cc, "nH": nh, "type": t}
                                                  for h, cc, nh, t, _ in hs]))
            self.info.setText(f"{c.name}: 2D (HSQC) data only - {len(hs)} peaks")
            return
        lo = min(cl.ppm for cl in c.clusters) - 0.3
        hi = max(cl.ppm for cl in c.clusters) + 0.3
        ppm = np.linspace(hi, lo, 20000)
        y = compound_spectrum(ppm, c, self.field.value(), self.lw.value())
        self.plot.clear_curves()
        self.plot.plot_curve(ppm, y, "#2a6fdb", c.name, 1.0)
        self.cl_model.set_frame(pd.DataFrame([{"ppm": cl.ppm, "nH": cl.nH, "mult": cl.mult,
                                               "lines": len(cl.lines), "13C ppm": cl.c_ppm, "type": cl.ch_type,
                                               "tolerance": cl.tol, "pH-sensitive": cl.ph_sensitive,
                                               "exchangeable": cl.exch} for cl in c.clusters]))

    def _user_lib(self) -> tuple[Library, str]:
        path = self.state.user_library_path or str(user_library_dir() / "user_library.json.gz")
        try:
            lib = Library.load(path)
        except Exception:
            lib = Library(meta={"source": "user"})
        return lib, path

    def add_standard(self):
        s = self.state.processed.get(self.state.current)
        if s is None:
            error_box(self, "Select a processed spectrum of the pure standard first.")
            return
        name, ok = QInputDialog.getText(self, "In-house standard", "Compound name:")
        if not ok or not name:
            return
        txt, ok = QInputDialog.getText(self, "Multiplets",
                                       "Regions with proton counts, e.g. '1.44-1.50:3, 3.74-3.81:1'")
        if not ok:
            return
        regions = []
        for part in txt.split(","):
            rng, nh = part.rsplit(":", 1)
            (lo, hi), = parse_regions(rng)
            regions.append((lo, hi, float(nh)))
        try:
            c = compound_from_spectrum(s, name, regions)
        except Exception as exc:
            error_box(self, str(exc))
            return
        lib, path = self._user_lib()
        lib.add(c)
        lib.save(path)
        self.state.user_library_path = path
        self._bump()
        self.info.setText(f"Added '{name}' ({len(c.clusters)} multiplets) to {path}")

    def import_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Peak table", "", "CSV (*.csv)")
        if not path:
            return
        try:
            new = import_peak_table(path)
        except Exception as exc:
            error_box(self, str(exc))
            return
        lib, upath = self._user_lib()
        for c in new:
            lib.add(c)
        lib.save(upath)
        self.state.user_library_path = upath
        self._bump()

    def open_user(self):
        path, _ = QFileDialog.getOpenFileName(self, "User library", str(user_library_dir()),
                                              "nmrmetab library (*.json.gz *.json)")
        if path:
            self.state.user_library_path = path
            self._bump()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export", "library_peaks.csv", "CSV (*.csv)")
        if path:
            self.library().to_peak_table().to_csv(path, index=False)
