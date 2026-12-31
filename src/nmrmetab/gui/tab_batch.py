"""Quick batch tab: pick samples, set groups, choose a preset, click Run.

Processing, dataset/binning, identification + quantification and the
statistics all run with the preset's settings (the recommended defaults
unless changed); the standard graphs appear on the right and every title /
axis label can be edited. Presets (all settings) can be saved and reloaded.
"""
from __future__ import annotations

import copy
import json
from dataclasses import fields, is_dataclass

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
                               QInputDialog, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QScrollArea,
                               QSplitter, QTabWidget, QVBoxLayout, QWidget)

from .. import batch as B
from .. import viz
from .common import (PandasModel, button, check, combo, dspin, error_box, group, ispin, label, make_table,
                     run_async, save_table, with_help)

DEFAULT_NAME = "Recommended defaults"

# choices for the settings editor (field name -> list); other str fields are free text
CHOICES = {
    "phase_mode": ["topspin", "auto", "manual", "magnitude", "none"],
    "align_method": ["icoshift", "global", "peak", "none"],
    "align_target": ["median", "mean", "max_corr"],
    "normalization": ["pqn", "total", "reference", "vector", "max", "median", "quantile", "none"],
    "binning": ["uniform", "intelligent", "optimized", "peaks"],
    "features": ["compounds", "bins"],
    "test": ["welch", "student", "mannwhitney", "paired", "wilcoxon"],
    "correction": ["fdr_bh", "bonferroni", "holm", "fdr_by", "none"],
    "scaling": ["auto", "pareto", "none"],
}

FIELD_HELP = {
    "use_processed": "Read TopSpin's processed spectrum (pdata/1/1r) instead of processing the FID here.",
    "phase_mode": "topspin = reuse TopSpin's PHC0/PHC1 (exact, recommended); auto = automatic phasing.",
    "lb_hz": "Exponential line broadening. 0.3 Hz is a good compromise between resolution and noise.",
    "baseline_method": "arPLS (default) removes rolling baselines without eating broad peaks.",
    "reference_compound": "Chemical-shift reference set to 0 ppm (DSS by default; falls back to TopSpin).",
    "normalization": "PQN (default) corrects dilution differences between samples.",
    "bin_width": "Bucket width for the binned table (ppm).",
    "align_method": "icoshift aligns small peak shifts (pH, ionic strength) segment by segment.",
    "enabled": "Identify and quantify metabolites in every sample (needed for compound boxplots).",
    "methods": "Identification methods fused into one confidence: match, shape, profile.",
    "organism": "KEGG organism code (eco, sce, hsa, ...) to restrict the library; empty = any.",
    "panel": "Sample-type panel (urine, serum, cell extract, ...); empty = any.",
    "min_confidence": "Compounds are kept if this fused confidence is reached in at least one sample.",
    "reference_conc_mM": "Concentration of DSS/TSP added to the samples; 0 = relative units.",
    "features": "compounds = metabolite concentrations; bins = spectral buckets (untargeted).",
    "group_a": "Reference group for fold changes (empty = first group).",
    "group_b": "Comparison group (empty = second group). Fold change = b / a.",
    "test": "Welch t-test (default) does not assume equal variances.",
    "fc_threshold": "|log2 fold change| needed to call a feature changed (1 = two-fold).",
    "p_threshold": "p (or FDR-adjusted p) needed to call a feature significant.",
    "log_transform": "log2 before PCA / heatmap (concentrations are usually log-normal).",
    "scaling": "Unit-variance (auto) scaling gives every compound equal weight in the PCA.",
    "n_boxplots": "Number of compounds (most significant first) drawn as boxplots / bars.",
    "theme": "Look of every graph: ggplot2 grey panel, theme_bw, minimal, dark ...",
    "palette": "Group colours. ggplot2 (hue) reproduces R's default colours.",
    "formats": "File formats written when saving figures, e.g. [\"png\", \"pdf\", \"svg\"].",
}


# ----------------------------------------------------------------- settings editor
class SettingsDialog(QDialog):
    """Generic editor for every field of a BatchConfig (one tab per section)."""

    SECTIONS = (("processing", "Processing"), ("dataset", "Dataset & binning"), ("identify", "Identification"),
                ("stats", "Statistics"), ("plots", "Graphs"))

    def __init__(self, cfg: B.BatchConfig, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Batch settings - {cfg.name}")
        self.resize(620, 640)
        self.cfg = copy.deepcopy(cfg)
        self.widgets = {}
        lay = QVBoxLayout(self)
        tabs = QTabWidget()
        for key, title in self.SECTIONS:
            obj = getattr(self.cfg, key)
            w = QWidget()
            f = QFormLayout(w)
            for fd in fields(obj):
                if fd.name == "labels":
                    continue
                ed = self._editor(fd.name, getattr(obj, fd.name))
                self.widgets[(key, fd.name)] = ed
                txt = FIELD_HELP.get(fd.name)
                f.addRow(fd.name.replace("_", " "), with_help(ed, fd.name, txt) if txt else ed)
            sc = QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(w)
            tabs.addTab(sc, title)
        lay.addWidget(tabs)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bb.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._defaults)
        lay.addWidget(bb)

    def _editor(self, name, v):
        if name == "theme":
            return combo(list(viz.THEMES), v)
        if name == "palette":
            return combo(list(viz.PALETTES), v)
        if isinstance(v, bool):
            return check("", v)
        if isinstance(v, int):
            return ispin(v, -10 ** 6, 10 ** 9)
        if isinstance(v, float):
            return dspin(v, -1e12, 1e12, 0.1 if abs(v) < 100 else 10 ** max(len(str(int(abs(v)))) - 2, 0),
                         4 if abs(v) < 10 else 1)
        if name in CHOICES and (v is None or isinstance(v, str)):
            c = combo(CHOICES[name], v)
            return c
        e = QLineEdit(json.dumps(v) if isinstance(v, (list, dict)) or v is None else str(v))
        e.setProperty("json", isinstance(v, (list, dict)) or v is None)
        return e

    @staticmethod
    def _value(w, old):
        from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QSpinBox
        if isinstance(w, QCheckBox):
            return w.isChecked()
        if isinstance(w, QSpinBox):
            return int(w.value())
        if isinstance(w, QDoubleSpinBox):
            return float(w.value())
        if isinstance(w, QComboBox):
            return w.currentText()
        t = w.text().strip()
        if w.property("json"):
            if t in ("", "null", "None"):
                return None
            try:
                return json.loads(t)
            except ValueError:
                return t
        return t if t else (None if old is None else t)

    def _defaults(self):
        d = B.BatchConfig()
        for (sec, name), w in self.widgets.items():
            v = getattr(getattr(d, sec), name)
            new = self._editor(name, v)
            # copy value into existing widget
            self._set(w, v, new)

    @staticmethod
    def _set(w, v, template):
        from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QSpinBox
        if isinstance(w, QCheckBox):
            w.setChecked(bool(v))
        elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
            w.setValue(v)
        elif isinstance(w, QComboBox):
            w.setCurrentText(str(v))
        else:
            w.setText(template.text())

    def result_config(self) -> B.BatchConfig:
        for (sec, name), w in self.widgets.items():
            obj = getattr(self.cfg, sec)
            setattr(obj, name, self._value(w, getattr(obj, name)))
        return self.cfg


# ----------------------------------------------------------------- labels editor
class LabelsDialog(QDialog):
    """Edit the title and axis labels of every batch graph."""

    def __init__(self, labels: dict, font_size: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Graph titles and axis labels")
        self.resize(760, 360)
        lay = QVBoxLayout(self)
        lay.addWidget(label("Leave a field empty to keep the automatic text. Applies to the batch graphs and "
                            "to the saved figures."))
        grid = QGridLayout()
        for j, h in enumerate(("graph", "title", "x-axis label", "y-axis label")):
            grid.addWidget(label(h, bold=True), 0, j)
        self.edits = {}
        for i, (k, (t, x, y)) in enumerate(B.PLOTS.items(), start=1):
            cur = labels.get(k, {})
            grid.addWidget(QLabel(k), i, 0)
            row = []
            for j, (fld, default) in enumerate((("title", t), ("xlabel", x), ("ylabel", y)), start=1):
                e = QLineEdit(cur.get(fld, ""))
                e.setPlaceholderText(default or "(automatic)")
                grid.addWidget(e, i, j)
                row.append(e)
            self.edits[k] = row
        lay.addLayout(grid)
        self.font = dspin(font_size, 5, 30, 1, 1, "font size for all graph text")
        f = QFormLayout(); f.addRow("font size", self.font)
        lay.addLayout(f)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.Reset)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bb.button(QDialogButtonBox.Reset).clicked.connect(lambda: [e.clear() for r in self.edits.values() for e in r])
        lay.addWidget(bb)

    def labels(self) -> dict:
        out = {}
        for k, (t, x, y) in self.edits.items():
            d = {f: e.text().strip() for f, e in (("title", t), ("xlabel", x), ("ylabel", y)) if e.text().strip()}
            if d:
                out[k] = d
        return out


# ----------------------------------------------------------------- figure pane
class FigurePane(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.canvas = self.toolbar = None
        self.figure = None
        self.lay.addWidget(label("Run the batch analysis to see this graph."))

    def set_figure(self, fig):
        while self.lay.count():
            w = self.lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.figure = fig
        self.canvas = FigureCanvasQTAgg(fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.lay.addWidget(self.toolbar)
        self.lay.addWidget(self.canvas)
        self.canvas.draw_idle()


# ----------------------------------------------------------------- the tab
class BatchTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.cfg = B.BatchConfig()
        self.result = None
        self.figs = {}
        # step 1: samples + groups
        self.samples = PandasModel(pd.DataFrame(columns=["sample_id", "group"]), editable_cols={"group"})
        self.sample_view = make_table(self.samples, sortable=False)
        self.sample_view.setMinimumHeight(170)
        b_refresh = button("Use included samples", self.refresh_samples,
                           "take all included 1D samples from the Samples list on the left")
        b_guess = button("Guess groups from names", self.guess_groups,
                         "ctrl_1, ctrl_2, treat_1 ... -> groups ctrl, treat")
        b_open = button("Open folder...", self._open_folder)
        # step 2: preset
        self.preset = combo([DEFAULT_NAME] + B.list_presets(), DEFAULT_NAME)
        self.preset.currentTextChanged.connect(self.load_named_preset)
        self.preset_info = label("")
        b_edit = button("Edit settings...", self.edit_settings, "change any processing / identification / "
                        "statistics / graph setting for this batch")
        b_tabs = button("Take settings from tabs", self.from_tabs,
                        "copy the current Processing, Dataset and Identification tab settings")
        b_save = button("Save preset...", self.save_preset)
        b_load = button("Load preset file...", self.load_preset_file)
        b_del = button("Delete preset", self.delete_preset)
        # quick options
        self.identify_on = check("Identify && quantify metabolites", True)
        self.dss = dspin(0.0, 0, 1000, 0.1, 3, "DSS/TSP concentration in the samples (0 = relative units)", " mM")
        self.features = combo(["compounds", "bins"], "compounds")
        self.out_dir = QLineEdit("")
        self.out_dir.setPlaceholderText("(optional) folder - results and figures are saved here automatically")
        b_out = button("...", self._pick_out)
        b_out.setFixedWidth(30)
        self.run_btn = button("▶  Run batch analysis", self.run)
        self.run_btn.setMinimumHeight(38)
        from .common import RUN_BUTTON_STYLE
        self.run_btn.setStyleSheet(RUN_BUTTON_STYLE)
        self.status = label("")
        left = QWidget()
        lv = QVBoxLayout(left)
        g1 = group("1. Samples and groups", [self.sample_view, _row(b_refresh, b_guess, b_open),
                                             label("Edit the 'group' column (double-click). Samples with the "
                                                   "same group are replicates.")], form=False)
        g2 = group("2. Settings preset", [_row(self.preset), self.preset_info,
                                          _row(b_edit, b_tabs), _row(b_save, b_load, b_del)], form=False)
        out_row = QHBoxLayout(); out_row.addWidget(self.out_dir, 1); out_row.addWidget(b_out)
        ow = QWidget(); ow.setLayout(out_row); out_row.setContentsMargins(0, 0, 0, 0)
        g3 = group("3. Quick options", [("", self.identify_on), ("DSS concentration", self.dss),
                                        ("statistics on", self.features), ("save to", ow)])
        lv.addWidget(g1); lv.addWidget(g2); lv.addWidget(g3)
        lv.addWidget(self.run_btn)
        lv.addWidget(self.status)
        lv.addStretch(1)
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(left); sc.setMinimumWidth(470)
        # right: graphs
        self.tabs = QTabWidget()
        self.panes = {}
        names = {"spectra": "Spectra", "boxplots": "Boxplots", "bars": "Bar chart", "pca": "PCA",
                 "volcano": "Volcano", "heatmap": "Heatmap"}
        for k in B.PLOTS:
            self.panes[k] = FigurePane()
            self.tabs.addTab(self.panes[k], names.get(k, k))
        self.summary = QPlainTextEdit(); self.summary.setReadOnly(True)
        self.tabs.addTab(self.summary, "Summary")
        self.table_model = PandasModel()
        self.table_pick = combo(["concentrations", "univariate", "anova", "confidences", "binned"], "concentrations")
        self.table_pick.currentTextChanged.connect(self._show_table)
        tw = QWidget(); tl = QVBoxLayout(tw)
        tl.addLayout(_row(QLabel("table"), self.table_pick,
                          button("Export...", lambda: save_table(self, self.table_model.frame,
                                                                 f"{self.table_pick.currentText()}.csv"))))
        tl.addWidget(make_table(self.table_model))
        self.tabs.addTab(tw, "Tables")
        rw = QWidget(); rl = QVBoxLayout(rw); rl.setContentsMargins(0, 0, 0, 0)
        rl.addLayout(_row(button("Edit titles && axis labels...", self.edit_labels),
                          button("Theme && colours...", self.edit_theme),
                          button("Save all results...", self.save_all),
                          button("Send tables to Statistics tab", self.to_stats)))
        rl.addWidget(self.tabs)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(sc); split.addWidget(rw)
        split.setSizes([500, 1000])
        QVBoxLayout(self).addWidget(split)
        state.signals.experiments_changed.connect(self.refresh_samples)
        self._show_cfg()

    # ------------------------------------------------------------- samples
    def _open_folder(self):
        w = self.window()
        if hasattr(w, "samples"):
            w.samples.open_folder()

    def refresh_samples(self):
        e = self.state.experiments
        ids = self.state.included_ids(1)
        old = dict(zip(self.samples.frame.get("sample_id", []), self.samples.frame.get("group", [])))
        rows = []
        for sid in ids:
            g = e.loc[e["sample_id"] == sid, "group"]
            gv = str(g.iloc[0]) if len(g) and str(g.iloc[0]) not in ("", "nan", "None") else old.get(sid, "")
            rows.append({"sample_id": sid, "group": gv})
        self.samples.set_frame(pd.DataFrame(rows, columns=["sample_id", "group"]))
        self.status.setText(f"{len(rows)} 1D samples ready." if rows else
                            "Open a data folder (left panel or button above) to add samples.")

    def guess_groups(self):
        df = self.samples.frame.copy()
        gg = B.guess_groups(df["sample_id"])
        if not gg:
            error_box(self, "Could not find replicate numbers in the sample names - type the groups instead.")
            return
        df["group"] = df["sample_id"].map(gg)
        self.samples.set_frame(df)
        self._push_groups()

    def _groups(self) -> dict:
        df = self.samples.frame
        return {r.sample_id: str(r.group).strip() for r in df.itertuples()
                if str(r.group).strip() not in ("", "nan", "None")}

    def _push_groups(self):
        """Write groups back to the Samples list so every tab sees them."""
        g = self._groups()
        e = self.state.experiments
        if e.empty:
            return
        e["group"] = e["group"].astype(object)
        for sid, gv in g.items():
            e.loc[e["sample_id"] == sid, "group"] = gv
        self.state.signals.experiments_changed.emit()

    # ------------------------------------------------------------- presets
    def _show_cfg(self):
        c = self.cfg
        p, i, s = c.processing, c.identify, c.stats
        self.preset_info.setText(
            f"<small><b>{c.name}</b>: {c.description}<br>phase {p.phase_mode}, LB {p.lb_hz} Hz, baseline "
            f"{p.baseline_method}, ref {p.reference_compound}; {c.dataset.normalization.upper()} normalisation, "
            f"{c.dataset.align_method} alignment, bins {c.dataset.bin_width} ppm<br>identification "
            f"{'+'.join(i.methods) if i.enabled else 'off'} (min confidence {i.min_confidence}); "
            f"{s.test} test, |log2FC| ≥ {s.fc_threshold}, p ≤ {s.p_threshold}; graphs: {c.plots.theme}</small>")
        self.identify_on.setChecked(i.enabled)
        self.dss.setValue(i.reference_conc_mM)
        self.features.setCurrentText(s.features)

    def _sync_quick(self):
        self.cfg.identify.enabled = self.identify_on.isChecked()
        self.cfg.identify.reference_conc_mM = self.dss.value()
        self.cfg.stats.features = self.features.currentText()

    def load_named_preset(self, name):
        try:
            self.cfg = B.BatchConfig() if name == DEFAULT_NAME else B.load_preset(name)
        except Exception as exc:
            error_box(self, f"Could not load preset {name}: {exc}")
            return
        self._show_cfg()

    def edit_settings(self):
        self._sync_quick()
        d = SettingsDialog(self.cfg, self)
        if d.exec():
            self.cfg = d.result_config()
            self._show_cfg()

    def from_tabs(self):
        w = self.window()
        if hasattr(w, "processing"):
            self.cfg.processing = w.processing.config()
        self.cfg.dataset = copy.deepcopy(self.state.config.dataset)
        if hasattr(w, "identify"):
            sc = w.identify.scope.options()
            ic = self.cfg.identify
            ic.organism, ic.panel, ic.solvent = sc.get("organism"), sc.get("panel"), sc.get("solvent")
            ic.include_predicted = sc.get("predicted", True)
            ic.min_confidence = w.identify.conf.value() / 100
            ic.methods = [m for m, c in (("match", w.identify.use_match), ("shape", w.identify.use_shape),
                                         ("profile", w.identify.use_prof)) if c.isChecked()] or ["match"]
            ic.reference_conc_mM = w.identify.ref_mM.value()
        self.cfg.description = "settings taken from the tabs"
        self._show_cfg()
        self.status.setText("Settings copied from the Processing / Dataset / Identification tabs. "
                            "Click 'Save preset...' to keep them.")

    def save_preset(self):
        self._sync_quick()
        name, ok = QInputDialog.getText(self, "Save preset", "Preset name:",
                                        text="" if self.cfg.name == "default" else self.cfg.name)
        if not ok or not name.strip():
            return
        desc, _ = QInputDialog.getText(self, "Save preset", "Short description (optional):",
                                       text=self.cfg.description if self.cfg.description != "Recommended defaults"
                                       else "")
        self.cfg.name, self.cfg.description = name.strip(), desc.strip() or "custom settings"
        path = B.save_preset(self.cfg)
        self.preset.blockSignals(True)
        self.preset.clear()
        self.preset.addItems([DEFAULT_NAME] + B.list_presets())
        self.preset.setCurrentText(path.stem)
        self.preset.blockSignals(False)
        self._show_cfg()
        self.status.setText(f"Preset saved: {path}")

    def load_preset_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load preset", str(B.PRESET_DIR), "Preset (*.json)")
        if not path:
            return
        try:
            self.cfg = B.BatchConfig.from_json(path)
        except Exception as exc:
            error_box(self, f"Not a valid preset: {exc}")
            return
        self._show_cfg()

    def delete_preset(self):
        name = self.preset.currentText()
        if name == DEFAULT_NAME:
            return
        if QMessageBox.question(self, "Delete preset", f"Delete preset '{name}'?") != QMessageBox.Yes:
            return
        B.delete_preset(name)
        self.preset.removeItem(self.preset.currentIndex())

    # ------------------------------------------------------------- run
    def _pick_out(self):
        d = QFileDialog.getExistingDirectory(self, "Folder for batch results")
        if d:
            self.out_dir.setText(d)

    def run(self):
        if self.samples.frame.empty:
            self.refresh_samples()
        df = self.samples.frame
        if len(df) < 2:
            error_box(self, "Select at least 2 samples (open a folder and tick 'include' in the Samples list).")
            return
        self._sync_quick()
        self._push_groups()
        ids = list(df["sample_id"])
        paths = [self.state.path_of(s) for s in ids]
        cfg = copy.deepcopy(self.cfg)
        lib = None
        if cfg.identify.enabled:
            from .tab_identify import all_libraries
            lib = all_libraries(self.state)
        from .process_runner import ProcessRunner
        if getattr(self, "runner", None) is not None:
            return
        self.run_btn.setEnabled(False)
        self.status.setText("Running in the background (identification takes ~10 s per sample) - the rest of the "
                            "program can be used; 'Stop analysis' is at the bottom right.")

        def done(res):
            self.result = res
            st = self.state
            for s in res.spectra:
                st.processed[s.sample_id] = s
            st.dataset = res.dataset
            st.tables["bins"] = res.bins
            st.tables["bin_info"] = res.bin_info
            if res.concentrations is not None and not res.concentrations.empty:
                st.tables["concentrations"] = res.concentrations
                st.tables["confidences"] = res.confidences
            st.identifications.update(res.identifications)
            st.signals.spectra_changed.emit()
            st.signals.dataset_changed.emit()
            st.signals.tables_changed.emit()
            self.redraw()
            self.summary.setPlainText(res.summary())
            self._show_table(self.table_pick.currentText())
            msg = "Done. " + res.summary().split("\n")[0]
            self.status.setText(msg)
            folder = self.out_dir.text().strip()
            if folder:
                run_async(self, B.save_batch, res, folder, self.figs, busy_text="Saving the batch results...",
                          on_done=lambda out: self.status.setText(f"{msg}  Saved to {out}"))

        def end(state):
            self.runner = None
            self.run_btn.setEnabled(True)
            if state != "done":
                self.status.setText("Stopped." if state == "cancelled" else "Failed - see Help > Error log.")

        self.runner = ProcessRunner(self, B.run_batch_job, paths, ids, self._groups(), cfg, library=lib,
                                    operation="NMR batch analysis", on_done=done, on_end=end)

    # ------------------------------------------------------------- figures
    def redraw(self):
        if self.result is None:
            return
        self.result.config.plots = copy.deepcopy(self.cfg.plots)
        self.result.config.stats.fc_threshold = self.cfg.stats.fc_threshold
        self.result.config.stats.p_threshold = self.cfg.stats.p_threshold
        self.figs = B.batch_figures(self.result)
        from .common import results_hub
        names = {"spectra": "Spectra", "boxplots": "Boxplots", "bars": "Bar chart", "pca": "PCA",
                 "volcano": "Volcano", "heatmap": "Heatmap"}
        for k, pane in self.panes.items():
            if k in self.figs:
                pane.set_figure(self.figs[k])
                results_hub().publish("Quick batch (1H)", k, self.figs[k],
                                      self.cfg.plots.labels.get(k, {}).get("title") or names.get(k, k))

    def edit_labels(self):
        d = LabelsDialog(self.cfg.plots.labels, self.cfg.plots.font_size, self)
        if d.exec():
            self.cfg.plots.labels = d.labels()
            self.cfg.plots.font_size = d.font.value()
            self.redraw()

    def edit_theme(self):
        d = QDialog(self)
        d.setWindowTitle("Graph theme and colours")
        f = QFormLayout(d)
        th = combo(list(viz.THEMES), self.cfg.plots.theme)
        pal = combo(list(viz.PALETTES), self.cfg.plots.palette)
        prev = QLabel()

        def upd(name):
            cols = viz.hue_pal(6) if name == "ggplot2 (hue)" else viz.PALETTES[name]
            prev.setText("".join(f'<span style="background:{c}">&nbsp;&nbsp;&nbsp;&nbsp;</span>&nbsp;'
                                 for c in cols))
        pal.currentTextChanged.connect(upd)
        upd(pal.currentText())
        fs = dspin(self.cfg.plots.font_size, 5, 30, 1, 1)
        f.addRow("theme", th); f.addRow("palette", pal); f.addRow("", prev); f.addRow("font size", fs)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept); bb.rejected.connect(d.reject)
        f.addRow(bb)
        if d.exec():
            self.cfg.plots.theme, self.cfg.plots.palette = th.currentText(), pal.currentText()
            self.cfg.plots.font_size = fs.value()
            self.redraw()

    def _show_table(self, name):
        r = self.result
        if r is None:
            return
        t = {"concentrations": r.concentrations, "univariate": r.univariate, "anova": r.anova,
             "confidences": r.confidences, "binned": r.bins}.get(name)
        df = pd.DataFrame() if t is None else t.reset_index()
        self.table_model.set_frame(df)

    def save_all(self):
        if self.result is None:
            error_box(self, "Run the batch analysis first.")
            return
        d = self.out_dir.text().strip() or QFileDialog.getExistingDirectory(self, "Folder for batch results")
        if not d:
            return
        out = B.save_batch(self.result, d, self.figs)
        self.status.setText(f"Saved tables, figures ({', '.join(self.result.config.plots.formats)}) and "
                            f"preset_used.json to {out}")

    def to_stats(self):
        if self.result is None:
            error_box(self, "Run the batch analysis first.")
            return
        self.state.signals.tables_changed.emit()
        w = self.window()
        if hasattr(w, "tabs") and hasattr(w, "stats"):
            w.tabs.setCurrentWidget(w.stats)


def _row(*widgets):
    h = QHBoxLayout()
    for w in widgets:
        h.addWidget(w)
    h.addStretch(1)
    return h
