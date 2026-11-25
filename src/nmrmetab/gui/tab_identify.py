"""Peak picking + compound identification tab (peak matching, Chenomx-style
profiling, evidence fusion, confidence threshold, compound overlays)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QScrollArea, QSlider, QSplitter, QTabWidget,
                               QVBoxLayout, QWidget)

from ..core.peaks import pick_peaks
from ..identify import fuse, match_peaks, profile
from ..library import Library, load_default_library
from ..library.simulate import compound_spectrum
from .common import (GROUP_COLORS, LineEditRegions, PandasModel, SpectrumPlot, button, check, combo,
                     dspin, error_box, group, ispin, label, make_table, run_async, save_table)


_LIB_CACHE: dict = {}


def all_libraries(state) -> Library:
    """Bundled BMRB + user libraries (HMDB import, standards, ...) + organisms; cached."""
    from ..library import load_all_libraries
    key = (state.user_library_path, getattr(state, "library_version", 0))
    if key not in _LIB_CACHE:
        _LIB_CACHE.clear()
        extra = [state.user_library_path] if state.user_library_path else None
        _LIB_CACHE[key] = load_all_libraries(extra=extra)
    return _LIB_CACHE[key]


def get_library(state, scope) -> Library:
    """``scope``: options dict from :class:`LibraryOptions` (or a legacy string)."""
    lib = all_libraries(state)
    if isinstance(scope, str):
        scope = {"organism": "eco" if "coli" in scope else None,
                 "inhouse": "in-house" in scope}
    if scope.get("inhouse"):
        return lib.filter(tags=["in-house"], solvent=None)
    sources = scope.get("sources")
    if sources:
        lib = Library([c for c in lib if (c.source.split()[0] in sources) or "in-house" in c.tags], lib.meta)
    return lib.filter(dedupe=True, organism=scope.get("organism") or None,
                      panel=scope.get("panel") or None, solvent=scope.get("solvent", "aqueous"),
                      include_predicted=scope.get("predicted", True))


class LibraryOptions(QWidget):
    """Library selector: organism (KEGG), sample-type panel, solvent, sources."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QFormLayout
        from ..library.online import ORGANISMS
        from ..library.panels import PANELS
        self.org = combo(["any organism"] + [f"{k} - {v}" for k, v in ORGANISMS.items()], "any organism",
                         "restrict to compounds in this organism's metabolism (KEGG); other codes: type them")
        self.org.setEditable(True)
        self.panel = combo(["any sample type"] + list(PANELS), "any sample type",
                           "restrict to metabolites typically seen in this sample type")
        self.solvent = combo(["aqueous (D2O/H2O)", "any solvent", "DMSO", "CDCl3", "CD3OD"], "aqueous (D2O/H2O)")
        self.bmrb = check("BMRB", True)
        self.hmdb = check("HMDB / imported", True)
        self.inhouse = check("in-house standards only", False)
        self.predicted = check("include predicted (DFT) entries", True)
        lay = QFormLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        from .common import with_help
        from .helptext import help_for
        lay.addRow("organism", with_help(self.org, "organism", help_for("Library", "organism")))
        lay.addRow("sample type", with_help(self.panel, "sample type", help_for("Library", "sample type")))
        lay.addRow("solvent", with_help(self.solvent, "solvent", help_for("Library", "solvent")))
        row = QHBoxLayout(); row.addWidget(self.bmrb); row.addWidget(self.hmdb); row.addStretch(1)
        lay.addRow("sources", row)
        lay.addRow(with_help(self.inhouse, "in-house", help_for(None, "in-house standards only")))
        lay.addRow(with_help(self.predicted, "predicted", help_for(None, "include predicted (DFT) entries")))

    def options(self) -> dict:
        org = self.org.currentText().split(" - ")[0].strip()
        sv = self.solvent.currentText()
        sources = []
        if self.bmrb.isChecked():
            sources += ["BMRB"]
        if self.hmdb.isChecked():
            sources += ["HMDB", "user", "in-house"]
        return {"organism": None if org.startswith("any") or not org else org.lower(),
                "panel": None if self.panel.currentText().startswith("any") else self.panel.currentText(),
                "solvent": "aqueous" if sv.startswith("aqueous") else (None if sv.startswith("any") else sv),
                "sources": sources, "inhouse": self.inhouse.isChecked(),
                "predicted": self.predicted.isChecked()}

    def currentText(self):  # backwards compatibility
        return self.options()


class IdentifyTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.results: dict = {}
        # peak picking
        self.thr_mode = combo(["snr", "relative", "absolute"], "snr")
        self.thr = dspin(8.0, 0, 1e12, 1, 3, "threshold (x noise SD for snr; fraction of max for relative)")
        self.min_dist = dspin(0.5, 0, 50, 0.1, 2, "minimum distance between peaks", " Hz")
        self.prom = dspin(3.0, 0, 1000, 0.5, 1, "minimum prominence (x noise)")
        self.smooth = ispin(0, 0, 51, "Savitzky-Golay smoothing window (0 = off)")
        self.pick_m = combo(["threshold", "derivative"], "threshold", "derivative also finds shoulders")
        self.p_excl = LineEditRegions([(4.4, 5.2), (-0.3, 0.3)])
        # identification
        self.use_match = check("Peak-list matching", True)
        self.use_shape = check("Spectral-shape correlation", True)
        self.use_prof = check("Targeted profiling (full-spectrum fit, Chenomx-like)", True)
        self.fusion = combo(["calibrated", "noisy-OR"], "calibrated")
        self.scope = LibraryOptions()
        self.tol = dspin(1.0, 0.2, 5, 0.1, 2, "scales every cluster's shift tolerance")
        self.line_tol = dspin(0.004, 0.0005, 0.05, 0.001, 4, "line match tolerance", " ppm")
        self.min_cov = dspin(0.5, 0, 1, 0.05, 2, "minimum fraction of protons whose multiplets are found")
        self.top = ispin(120, 5, 1500, "candidates passed from matching to profiling")
        self.info_base = dspin(0.7, 0.0, 0.95, 0.05, 2,
                               "singlet penalty: confidence x (1 - b^information); lower = favour singlet compounds more")
        self.prof_mode = combo(["stepwise", "nnls"], "stepwise",
                               "stepwise = forward selection with upper-bounded amplitudes (fewer false positives)")
        self.lw = dspin(0.0, 0, 10, 0.1, 2, "line width for templates (0 = estimate from DSS / peaks)", " Hz")
        self.elim = check("Eliminate unsupported compounds", True)
        self.min_unique = dspin(0.2, 0, 1, 0.05, 2, "minimum fraction of a compound's protons in clusters it dominates")
        self.ref_mM = dspin(0.0, 0, 1000, 0.1, 4, "internal standard concentration (0 = relative units)", " mM")
        self.ref_nh = dspin(9, 1, 100, 1, 0, "protons of the reference signal (DSS/TSP = 9)")
        self.ref_ppm = dspin(0.0, -1, 15, 0.01, 3, suffix=" ppm")
        self.conf = QSlider(Qt.Horizontal); self.conf.setRange(0, 100); self.conf.setValue(50)
        self.conf_lab = label("confidence ≥ 0.50")
        self.conf.valueChanged.connect(self._filter)
        # views
        self.plot = SpectrumPlot()
        self.cons_model = PandasModel(); self.match_model = PandasModel()
        self.prof_model = PandasModel(); self.peak_model = PandasModel()
        self.cons_view = make_table(self.cons_model)
        self.cons_view.clicked.connect(lambda i: self._overlay(self.cons_model, i))
        mv = make_table(self.match_model); mv.clicked.connect(lambda i: self._overlay(self.match_model, i))
        pv = make_table(self.prof_model); pv.clicked.connect(lambda i: self._overlay(self.prof_model, i))
        self.info = label("")
        form = QWidget(); fl = QVBoxLayout(form)
        fl.addWidget(group("Peak picking", [("method", self.pick_m), ("threshold mode", self.thr_mode),
                                            ("threshold", self.thr), ("min distance", self.min_dist),
                                            ("prominence", self.prom), ("smoothing", self.smooth),
                                            ("exclude", self.p_excl), button("Pick peaks", self.pick)]))
        fl.addWidget(group("Library", [self.scope], form=False))
        fl.addWidget(button("Restore recommended defaults", self.restore_defaults,
                            "reset every identification setting to the tested defaults"))
        fl.addWidget(group("Methods", [self.use_match, self.use_shape, self.use_prof,
                                       ("evidence fusion", self.fusion),
                                       button("Load extra library (.json.gz)...", self.load_lib)]))
        fl.addWidget(group("Matching / tuning", [("tolerance scale", self.tol), ("line tolerance", self.line_tol),
                                                 ("min coverage", self.min_cov), ("candidates", self.top),
                                                 ("singlet penalty", self.info_base)]))
        fl.addWidget(group("Profiling", [("mode", self.prof_mode), ("line width", self.lw), self.elim,
                                         ("min unique evidence", self.min_unique)]))
        fl.addWidget(group("Quantitative reference", [("conc.", self.ref_mM), ("protons", self.ref_nh),
                                                      ("position", self.ref_ppm)]))
        from .common import with_help as _wh
        from .helptext import help_for as _hf
        fl.addWidget(group("Report", [self.conf_lab, _wh(self.conf, "confidence", _hf("Report", "confidence"))]))
        fl.addWidget(button("Identify selected sample", self.run_current))
        fl.addWidget(button("Profile all processed samples", self.run_all,
                            "concentration / confidence tables for statistics"))
        fl.addWidget(button("Export results...", self.export))
        fl.addWidget(button("Export labelled spectrum...", self.export_labelled,
                            "spectrum with every identified metabolite labelled on its peaks (PNG/PDF/SVG/TIFF)"))
        fl.addStretch(1)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(form); scroll.setMinimumWidth(340)
        tabs = QTabWidget()
        tabs.addTab(self.cons_view, "Consensus")
        tabs.addTab(mv, "Peak matching")
        tabs.addTab(pv, "Profiling")
        tabs.addTab(make_table(self.peak_model), "Peaks")
        rsp = QSplitter(Qt.Vertical); rsp.addWidget(self.plot); rsp.addWidget(tabs)
        right = QWidget(); rl = QVBoxLayout(right); rl.addWidget(rsp, 1); rl.addWidget(self.info)
        sp = QSplitter(); sp.addWidget(scroll); sp.addWidget(right); sp.setStretchFactor(1, 1)
        QHBoxLayout(self).addWidget(sp)
        state.signals.selection_changed.connect(self.on_select)

    # ---------------------------------------------------------------- helpers
    def _spectrum(self):
        sid = self.state.current
        s = self.state.processed.get(sid) if sid else None
        if s is None:
            error_box(self, "Select a processed sample (process it in the Processing tab first).")
        return s

    def on_select(self, sid):
        s = self.state.processed.get(sid)
        if s is None:
            return
        self.plot.clear_curves()
        self.plot.plot_curve(s.ppm, s.data, "k", sid, 0.8)
        self.plot.robust_yrange(s.ppm, s.data)
        res = self.state.identifications.get(sid)
        if res:
            self._show(res)

    def _peak_kw(self):
        return dict(method=self.pick_m.currentText(), threshold_mode=self.thr_mode.currentText(),
                    threshold=self.thr.value(), min_distance_hz=self.min_dist.value(),
                    prominence_snr=self.prom.value() or None, smooth_points=self.smooth.value(),
                    exclude=self.p_excl.regions())

    def pick(self):
        s = self._spectrum()
        if s is None:
            return
        pk = pick_peaks(s, **self._peak_kw())
        self.peak_model.set_frame(pk.round(5))
        self.plot.clear_curves()
        self.plot.plot_curve(s.ppm, s.data, "k", s.sample_id, 0.8)
        sc = pg.ScatterPlotItem(pk["ppm"], pk["height"], symbol="t", size=7, brush="#e4572e", pen=None)
        self.plot.addItem(sc)
        self.info.setText(f"{len(pk)} peaks; noise SD {pk.attrs.get('noise_sd', 0):.3g}, "
                          f"threshold {pk.attrs.get('threshold', 0):.3g}")

    def load_lib(self):
        path, _ = QFileDialog.getOpenFileName(self, "Library", "", "nmrmetab library (*.json.gz *.json)")
        if path:
            self.state.user_library_path = path
            self.state.library_version = getattr(self.state, "library_version", 0) + 1
            self.state.signals.library_changed.emit()

    def _params(self):
        ref = None
        if self.ref_mM.value() > 0:
            ref = {"ppm": self.ref_ppm.value(), "nH": self.ref_nh.value(), "conc_mM": self.ref_mM.value()}
        return dict(peak_kw=self._peak_kw(), scope=self.scope.options(), match=self.use_match.isChecked(),
                    prof=self.use_prof.isChecked(), shape=self.use_shape.isChecked(),
                    fusion="calibrated" if self.fusion.currentText() == "calibrated" else "noisy_or",
                    tol=self.tol.value(), line_tol=self.line_tol.value(),
                    min_cov=self.min_cov.value(), top=self.top.value(), mode=self.prof_mode.currentText(),
                    info_base=self.info_base.value(),
                    lw=self.lw.value() or None, elim=self.elim.isChecked(), min_unique=self.min_unique.value(),
                    ref=ref)

    @staticmethod
    def _identify(s, lib, p):
        pk = pick_peaks(s, **p["peak_kw"])
        out = {"peaks": pk}
        mm = match_peaks(pk, lib, s.sf, tol_scale=p["tol"], line_tol=p["line_tol"], min_coverage=p["min_cov"],
                         info_base=p["info_base"])
        if p["match"]:
            out["match"] = mm
        if p["prof"]:
            ids = list(mm["compound_id"].head(p["top"])) if not mm.empty else []
            res = profile(s, Library([lib[i] for i in ids]), linewidth_hz=p["lw"], tol_scale=p["tol"],
                          prior=dict(zip(mm["compound_id"], mm["confidence"])) if not mm.empty else None,
                          eliminate=p["elim"], min_unique=p["min_unique"], reference=p["ref"], mode=p["mode"])
            out["profile"] = res.table
            out["profile_result"] = res
        if p.get("shape", True):
            from ..identify.shape import shape_scores
            out["shape"] = shape_scores(s, lib, linewidth_hz=p["lw"], tol_scale=p["tol"],
                                        info_base=p["info_base"])
        out["consensus"] = fuse({k: v for k, v in out.items() if k in ("match", "shape", "profile")},
                                method=p.get("fusion", "calibrated"))
        return out

    # ---------------------------------------------------------------- defaults
    DEFAULTS = dict(pick_m="threshold", thr_mode="snr", thr=8.0, min_dist=0.5, prom=3.0, smooth=0,
                    tol=1.0, line_tol=0.004, min_cov=0.5, top=120, info_base=0.7, prof_mode="stepwise",
                    lw=0.0, min_unique=0.2, conf=50)

    def restore_defaults(self):
        d = self.DEFAULTS
        self.pick_m.setCurrentText(d["pick_m"]); self.thr_mode.setCurrentText(d["thr_mode"])
        for name in ("thr", "min_dist", "prom", "tol", "line_tol", "min_cov", "info_base", "lw", "min_unique"):
            getattr(self, name).setValue(d[name])
        self.smooth.setValue(d["smooth"]); self.top.setValue(d["top"])
        self.prof_mode.setCurrentText(d["prof_mode"]); self.conf.setValue(d["conf"])
        self.p_excl.set_regions([(4.4, 5.2), (-0.3, 0.3)])
        for c in (self.use_match, self.use_shape, self.use_prof, self.elim):
            c.setChecked(True)
        self.fusion.setCurrentText("calibrated")
        self.info.setText("Recommended defaults restored.")

    # ---------------------------------------------------------------- labelled export
    def export_labelled(self):
        from PySide6.QtWidgets import QFileDialog
        from .. import viz
        sid = self.state.current
        res = self.state.identifications.get(sid)
        s = self.state.processed.get(sid)
        if not res or s is None:
            error_box(self, "Identify a sample first.")
            return
        dlg = LabelDialog(self)
        if not dlg.exec():
            return
        o = dlg.options()
        path, _ = QFileDialog.getSaveFileName(self, "Save labelled spectrum", f"{sid}_identified.png",
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;TIFF (*.tiff)")
        if not path:
            return
        cons = res["consensus"]
        cons = cons[cons["confidence"] >= o["min_conf"]].head(o["top"])
        fig = viz.labelled_spectrum(s, cons, all_libraries(self.state), res.get("profile_result"),
                                    region=o["region"], palette=o["palette"], show_fit=o["fit"],
                                    label_mode=o["mode"], title=o["title"] or sid, split=o["split"])
        fig.savefig(path, dpi=o["dpi"])
        from .common import results_hub
        results_hub().publish("Identification", f"labelled {sid}", fig, f"Identified metabolites - {sid}")
        cons.to_csv(path.rsplit(".", 1)[0] + "_labels.csv", index=False)
        self.info.setText(f"Saved {path} with {len(cons)} labelled metabolites (+ _labels.csv).")

    def run_current(self):
        s = self._spectrum()
        if s is None:
            return
        p = self._params()
        lib = get_library(self.state, p["scope"])

        def done(res):
            self.state.identifications[s.sample_id] = res
            self._show(res)

        run_async(self, self._identify, s, lib, p, on_done=done, busy_text=f"Identifying {s.sample_id}...")

    def run_all(self):
        ids = [i for i in self.state.included_ids(1) if i in self.state.processed]
        if not ids:
            error_box(self, "No processed samples.")
            return
        p = self._params()
        lib = get_library(self.state, p["scope"])
        spectra = [self.state.processed[i] for i in ids]

        def work(progress=None):
            allres = {}
            for k, s in enumerate(spectra):
                if progress:
                    progress(k, len(spectra), s.sample_id)
                allres[s.sample_id] = self._identify(s, lib, p)
            return allres

        def done(allres):
            self.state.identifications.update(allres)
            conc, conf = {}, {}
            for sid, r in allres.items():
                t = r.get("profile", pd.DataFrame())
                if t is None or t.empty:
                    continue
                col = "conc_mM" if "conc_mM" in t else "amplitude_per_H"
                conc[sid] = dict(zip(t["compound"], t[col]))
                conf[sid] = dict(zip(t["compound"], t["confidence"]))
            C = pd.DataFrame.from_dict(conc, orient="index").fillna(0.0)
            K = pd.DataFrame.from_dict(conf, orient="index").fillna(0.0)
            # keep compounds confidently found in at least one sample
            thr = self.conf.value() / 100
            keep = K.columns[(K >= thr).any()] if not K.empty else []
            self.state.tables["concentrations"] = C[keep] if len(keep) else C
            self.state.tables["confidences"] = K
            self.state.index_name = "sample_id"
            self.state.signals.tables_changed.emit()
            self.info.setText(f"Profiled {len(allres)} samples; {len(keep)} compounds with confidence ≥ {thr:.2f} "
                              f"in at least one sample → 'concentrations' table (Statistics tab).")
            if self.state.current in allres:
                self._show(allres[self.state.current])

        run_async(self, work, on_done=done, progress=True, busy_text="Profiling all samples...")

    # ---------------------------------------------------------------- display
    def _filter(self):
        thr = self.conf.value() / 100
        self.conf_lab.setText(f"confidence ≥ {thr:.2f}")
        res = self.state.identifications.get(self.state.current)
        if res:
            self._show(res)

    def _show(self, res):
        thr = self.conf.value() / 100

        def f(df):
            if df is None or df.empty or "confidence" not in df:
                return df if df is not None else pd.DataFrame()
            return df[df["confidence"] >= thr]

        cons = f(res.get("consensus"))
        self.cons_model.set_frame(cons.round(4) if cons is not None else pd.DataFrame())
        self.match_model.set_frame(f(res.get("match")).round(4) if res.get("match") is not None else pd.DataFrame())
        self.prof_model.set_frame(f(res.get("profile")).round(5) if res.get("profile") is not None else pd.DataFrame())
        self.peak_model.set_frame(res["peaks"].round(5))
        pr = res.get("profile_result")
        s = self.state.processed.get(self.state.current)
        self.plot.clear_curves()
        if s is not None:
            self.plot.plot_curve(s.ppm, s.data, "k", s.sample_id, 0.8)
        if pr is not None:
            self.plot.plot_curve(pr.ppm, pr.model, "#e4572e", "fit", 0.8)
        if s is not None:
            self.plot.robust_yrange(s.ppm, s.data)
        n = len(cons) if cons is not None else 0
        self.info.setText(f"{n} compounds with confidence ≥ {thr:.2f}. Click a row to overlay it. "
                          + (f"Line width {pr.params['linewidth_hz']:.2f} Hz." if pr is not None else ""))

    def _overlay(self, model, idx):
        row = model.frame.iloc[idx.row()]
        res = self.state.identifications.get(self.state.current, {})
        s = self.state.processed.get(self.state.current)
        if s is None:
            return
        pr = res.get("profile_result")
        self._show(res)
        cid = row.get("compound_id", "")
        if pr is not None and cid in pr.components:
            self.plot.plot_curve(pr.ppm, pr.components[cid], "#2a6fdb", row["compound"], 1.2,
                                 fill=(42, 111, 219, 80))
            return
        lib = all_libraries(self.state)
        try:
            comp = lib[cid] if cid else lib.search(row["compound"])[0]
        except Exception:
            return
        sim = compound_spectrum(s.ppm, comp, s.sf, 1.2)
        k = float(np.max(s.data)) * 0.3 / max(sim.max(), 1e-30)
        self.plot.plot_curve(s.ppm, -sim * k, "#2a6fdb", f"{comp.name} (template)", 1.0)

    def export(self):
        res = self.state.identifications.get(self.state.current)
        if not res:
            error_box(self, "Run identification first.")
            return
        save_table(self, res["consensus"], f"{self.state.current}_identification.csv")


class LabelDialog(__import__("PySide6.QtWidgets", fromlist=["QDialog"]).QDialog):
    """Options for the labelled-spectrum export."""

    def __init__(self, parent=None):
        from PySide6.QtWidgets import QDialogButtonBox, QFormLayout, QLineEdit
        from .. import viz
        super().__init__(parent)
        self.setWindowTitle("Export labelled spectrum")
        lay = QFormLayout(self)
        self.min_conf = dspin(0.8, 0, 1, 0.05, 2, "only label compounds with at least this confidence")
        self.top = ispin(15, 1, 200, "maximum number of labelled compounds")
        self.lo = dspin(0.5, -1, 12, 0.1, 2, suffix=" ppm")
        self.hi = dspin(9.5, -1, 12, 0.1, 2, suffix=" ppm")
        self.split = check("split into aliphatic / aromatic panels", True)
        self.palette = combo(list(viz.PALETTES), viz.current_palette_name())
        self.mode = combo(["name at each multiplet", "name once (strongest multiplet)", "numbers + legend"],
                          "name at each multiplet")
        self.fit = check("shade fitted compound signals", True)
        self.title = QLineEdit()
        self.dpi = ispin(300, 72, 1200)
        for lab, w in (("min confidence", self.min_conf), ("max compounds", self.top), ("from", self.hi),
                       ("to", self.lo), ("", self.split), ("colours", self.palette), ("labels", self.mode),
                       ("", self.fit), ("title", self.title), ("dpi", self.dpi)):
            lay.addRow(lab, w)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self):
        m = self.mode.currentText()
        return {"min_conf": self.min_conf.value(), "top": self.top.value(),
                "region": (self.lo.value(), self.hi.value()), "split": self.split.isChecked(),
                "palette": self.palette.currentText(), "fit": self.fit.isChecked(),
                "mode": "each" if m.startswith("name at") else ("once" if "once" in m else "numbers"),
                "title": self.title.text().strip(), "dpi": self.dpi.value()}
