"""Processing tab: apodization, FT, phasing (auto/manual with live sliders),
baseline, solvent filter, referencing -- preview one, apply to all."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QScrollArea, QSlider, QSplitter,
                               QVBoxLayout, QWidget)

from ..core import io as nio
from ..core import processing as P
from ..core.baseline import BASELINE_METHODS, correct_baseline
from ..core.pipeline import PipelineConfig, ProcessingConfig, process_spectrum, topspin_phases
from ..core.processing import APODIZATIONS, AUTOPHASE_METHODS, REFERENCE_COMPOUNDS
from .common import (LineEditRegions, SpectrumPlot, button, check, combo, dspin, error_box, group,
                     ispin, label, run_async)


def _process_many(items, cfg, progress=None):
    out, errors = {}, {}
    for i, (sid, path) in enumerate(items):
        if progress:
            progress(i, len(items), sid)
        try:
            out[sid] = process_spectrum(nio.read(path, processed=cfg.use_processed, sample_id=sid), cfg)
        except Exception as exc:
            errors[sid] = str(exc)
    return out, errors


class ProcessingTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self._ft = None  # complex FT of current sample before phasing
        c = state.config.processing
        # ---------------------------------------------------------- widgets
        self.use_processed = check("Use TopSpin-processed data (pdata 1r)", c.use_processed,
                                   "read the already processed spectrum instead of the raw FID")
        self.apod = combo(APODIZATIONS, c.apodization)
        self.lb = dspin(c.lb_hz, -10, 50, 0.1, 2, "line broadening (Hz); negative for Gaussian", " Hz")
        self.gb = dspin(c.gb, 0, 1, 0.05, 2, "Gaussian max position (fraction of AQ)")
        self.zf = ispin(c.zero_fill_factor, 1, 8, "zero filling: next power of two x factor")
        self.solvent = check("Time-domain water suppression", c.solvent_filter,
                             "convolution-difference filter, for spectra without presaturation")
        self.solvent_ppm = dspin(c.solvent_ppm, 0, 10, 0.01, 3, suffix=" ppm")
        self.solvent_w = dspin(c.solvent_width_hz, 5, 500, 5, 0, suffix=" Hz")
        self.phase_mode = combo(["topspin", "auto", "manual", "magnitude", "none"], c.phase_mode,
                                "topspin = use PHC0/PHC1 stored by TopSpin (falls back to auto)")
        self.ap_method = combo(AUTOPHASE_METHODS, c.autophase_method)
        self.p1max = dspin(c.p1_max, 0, 720, 5, 0, "bound on first-order phase for auto phasing", " °")
        self.phase_ex = LineEditRegions(c.phase_exclude)
        self.p0 = dspin(c.p0, -360, 360, 0.5, 2, suffix=" °")
        self.p1 = dspin(c.p1, -720, 720, 1, 2, suffix=" °")
        self.s0 = QSlider(Qt.Horizontal); self.s0.setRange(-1800, 1800)
        self.s1 = QSlider(Qt.Horizontal); self.s1.setRange(-3600, 3600)
        self.pivot = dspin(0.0, -5, 20, 0.1, 3, "pivot for first-order phase (ppm)", " ppm")
        self.use_pivot = check("use pivot", False)
        self.bl = combo(BASELINE_METHODS, c.baseline_method)
        self.lam = dspin(c.baseline_lam, 1, 1e12, 1e5, 0, "smoothness (Whittaker methods)")
        self.order = ispin(c.baseline_order, 1, 15, "polynomial order")
        self.ref = combo(["DSS", "TSP", "TMS", "alanine", "lactate", "glucose", "formate",
                          "creatinine", "topspin", "custom", "none"],
                         c.reference_compound or "none")
        self.ref_target = dspin(c.reference_target_ppm or 0.0, -5, 15, 0.001, 4, suffix=" ppm")
        self.ref_window = dspin(c.reference_window or 0.2, 0.005, 2, 0.01, 3, suffix=" ppm")
        self.plot = SpectrumPlot()
        self.show_base = check("show baseline", True)
        self.auto_show = check("Show spectrum when a sample is clicked", True,
                               "load and process a clicked sample immediately with these settings")
        self.info = label("")
        # live phase sliders
        self.s0.valueChanged.connect(lambda v: self._slider(self.p0, v / 10))
        self.s1.valueChanged.connect(lambda v: self._slider(self.p1, v / 10))
        self.p0.valueChanged.connect(self._live_phase)
        self.p1.valueChanged.connect(self._live_phase)
        form = QWidget()
        fl = QVBoxLayout(form)
        fl.addWidget(group("Input", [self.use_processed]))
        fl.addWidget(group("Apodization / FT", [("window", self.apod), ("LB", self.lb), ("GB", self.gb),
                                                ("zero fill x", self.zf)]))
        fl.addWidget(group("Solvent", [self.solvent, ("water at", self.solvent_ppm),
                                       ("filter width", self.solvent_w)]))
        fl.addWidget(group("Phase", [("mode", self.phase_mode), ("auto method", self.ap_method),
                                     ("|p1| max", self.p1max), ("ignore regions", self.phase_ex),
                                     ("p0", self.p0), ("", self.s0), ("p1", self.p1), ("", self.s1),
                                     (self.use_pivot, self.pivot),
                                     button("Auto-phase now", self.autophase_now),
                                     button("Load TopSpin phases", self.topspin_now)]))
        fl.addWidget(group("Baseline", [("method", self.bl), ("lambda", self.lam), ("poly order", self.order),
                                        self.show_base]))
        fl.addWidget(group("Referencing", [("compound", self.ref), ("custom target", self.ref_target),
                                           ("search window", self.ref_window)]))
        fl.addWidget(self.auto_show)
        fl.addWidget(button("Preview selected sample", self.preview))
        fl.addWidget(button("Process all included samples", self.process_all,
                            "apply these settings to every included 1D experiment"))
        fl.addLayout(QHBoxLayout())
        fl.addWidget(button("Save settings...", self.save_cfg))
        fl.addWidget(button("Load settings...", self.load_cfg))
        fl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(form)
        scroll.setMinimumWidth(330)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addWidget(self.plot, 1)
        rl.addWidget(self.info)
        sp = QSplitter()
        sp.addWidget(scroll)
        sp.addWidget(right)
        sp.setStretchFactor(1, 1)
        lay = QHBoxLayout(self)
        lay.addWidget(sp)
        state.signals.selection_changed.connect(self.on_select)

    # -------------------------------------------------------------- config
    def config(self) -> ProcessingConfig:
        ref = self.ref.currentText()
        return ProcessingConfig(
            use_processed=self.use_processed.isChecked(), solvent_filter=self.solvent.isChecked(),
            solvent_ppm=self.solvent_ppm.value(), solvent_width_hz=self.solvent_w.value(),
            apodization=self.apod.currentText(), lb_hz=self.lb.value(), gb=self.gb.value(),
            zero_fill_factor=self.zf.value(), phase_mode=self.phase_mode.currentText(),
            autophase_method=self.ap_method.currentText(), p0=self.p0.value(), p1=self.p1.value(),
            phase_exclude=[list(r) for r in self.phase_ex.regions()], p1_max=self.p1max.value(),
            baseline_method=self.bl.currentText(), baseline_lam=self.lam.value(),
            baseline_order=self.order.value(),
            reference_compound=None if ref in ("none", "custom") else ref,
            reference_target_ppm=self.ref_target.value() if ref == "custom" else None,
            reference_window=self.ref_window.value() if ref == "custom" else None)

    def save_cfg(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save settings", "nmrmetab_settings.json", "JSON (*.json)")
        if path:
            self.state.config.processing = self.config()
            self.state.config.to_json(path)

    def load_cfg(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load settings", "", "JSON (*.json)")
        if not path:
            return
        cfg = PipelineConfig.from_json(path)
        self.state.config = cfg
        c = cfg.processing
        self.apod.setCurrentText(c.apodization); self.lb.setValue(c.lb_hz); self.zf.setValue(c.zero_fill_factor)
        self.phase_mode.setCurrentText(c.phase_mode); self.ap_method.setCurrentText(c.autophase_method)
        self.p0.setValue(c.p0); self.p1.setValue(c.p1); self.bl.setCurrentText(c.baseline_method)
        self.lam.setValue(c.baseline_lam); self.ref.setCurrentText(c.reference_compound or "none")
        self.solvent.setChecked(c.solvent_filter); self.use_processed.setChecked(c.use_processed)

    # -------------------------------------------------------------- preview
    def on_select(self, sid):
        if getattr(self, "_ft_sid", None) != sid:
            self._ft = None
        e = self.state.experiments
        row = e[e["sample_id"] == sid]
        if len(row) and int(row["ndim"].iloc[0]) == 2:
            return  # 2D samples are shown in the 2D tab
        if sid in self.state.processed:
            s = self.state.processed[sid]
            self._draw(s, title=f"{sid} (processed)")
        elif self.auto_show.isChecked():
            self.preview()  # load + process with the current settings so the spectrum appears

    def _sample(self):
        sid = self.state.current
        if not sid:
            error_box(self, "Select a sample in the Samples list first.")
            return None, None
        return sid, self.state.path_of(sid)

    def preview(self):
        sid, path = self._sample()
        if not sid:
            return
        cfg = self.config()

        def work():
            s = nio.read(path, processed=cfg.use_processed, sample_id=sid)
            if getattr(s, "ndim", 1) == 2 or s.__class__.__name__ == "Spectrum2D":
                raise ValueError("this is a 2D experiment - use the 2D tab")
            out = process_spectrum(s, cfg)
            # complex FT before phasing, for live manual phasing
            x = s
            if x.domain == "time":
                if cfg.solvent_filter:
                    x = P.suppress_solvent(x, cfg.solvent_ppm, cfg.solvent_width_hz)
                if cfg.apodization != "none":
                    x = P.apodize(x, cfg.apodization, lb=cfg.lb_hz)
                x = P.fourier_transform(P.zero_fill(x, factor=cfg.zero_fill_factor))
            return out, x

        def done(res):
            out, ft = res
            self._ft = ft if np.iscomplexobj(ft.data) else None
            self.state.processed[sid] = out
            ph = [h for h in out.history if h[0] in ("phase", "autophase")]
            if ph:
                self.p0.blockSignals(True); self.p1.blockSignals(True)
                self.p0.setValue(out.params.get("phc0", 0.0)); self.p1.setValue(out.params.get("phc1", 0.0))
                self.p0.blockSignals(False); self.p1.blockSignals(False)
            self._ft_sid = sid
            self._draw(out, title=sid)
            e = self.state.experiments
            e.loc[e["sample_id"] == sid, "status"] = "processed"
            self.state.signals.spectra_changed.emit()
            if self.state.current == sid:
                self.state.signals.selection_changed.emit(sid)  # let the other tabs show it too

        run_async(self, work, on_done=done, busy_text=f"Loading and processing {sid}...")

    def _draw(self, s, title=""):
        self.plot.clear_curves()
        self.plot.plot_curve(s.ppm, np.real(s.data), "k", s.sample_id, 1.0)
        self.plot.robust_yrange(s.ppm, np.real(s.data))
        steps = " → ".join(h[0] for h in s.history)
        noise = P.estimate_noise(s)
        lw = P.line_width_hz(s, 0.0) if s.region_mask(-0.05, 0.05).any() else float("nan")
        self.info.setText(f"<b>{title}</b>  SF {s.sf:.2f} MHz, {s.size} pts, noise SD {noise:.3g}, "
                          f"DSS FWHM {lw:.2f} Hz, phase p0={s.params.get('phc0', 0):.1f}° "
                          f"p1={s.params.get('phc1', 0):.1f}°<br><small>{steps}</small>")

    # -------------------------------------------------------------- phasing
    def _slider(self, spin, v):
        spin.setValue(v)

    def _live_phase(self):
        if self._ft is None or self.phase_mode.currentText() != "manual":
            return
        piv = self.pivot.value() if self.use_pivot.isChecked() else None
        y = P.phase(self._ft, self.p0.value(), self.p1.value(), pivot_ppm=piv)
        self.plot.clear_curves()
        self.plot.plot_curve(y.ppm, np.real(y.data), "#2a6fdb", "manual phase", 1.0)

    def autophase_now(self):
        if self._ft is None:
            self.preview()
            return
        y = P.autophase(self._ft, self.ap_method.currentText(), exclude=self.phase_ex.regions(),
                        p1_max=self.p1max.value())
        self.phase_mode.setCurrentText("manual")
        self.p0.setValue(y.params["phc0"]); self.p1.setValue(y.params["phc1"])
        self._live_phase()

    def topspin_now(self):
        sid, path = self._sample()
        if not sid:
            return
        ph = topspin_phases(path)
        if ph is None:
            error_box(self, "No TopSpin procs (pdata/1) found for this sample.")
            return
        self.phase_mode.setCurrentText("manual")
        self.p0.setValue(ph[0]); self.p1.setValue(ph[1])
        self._live_phase()

    # -------------------------------------------------------------- batch
    def process_all(self):
        ids = self.state.included_ids(1)
        if not ids:
            error_box(self, "No included 1D experiments. Open a data folder first.")
            return
        cfg = self.config()
        self.state.config.processing = cfg
        items = [(sid, self.state.path_of(sid)) for sid in ids]

        def done(res):
            out, errors = res
            self.state.processed.update(out)
            e = self.state.experiments
            for sid in out:
                e.loc[e["sample_id"] == sid, "status"] = "processed"
            for sid, msg in errors.items():
                e.loc[e["sample_id"] == sid, "status"] = f"error: {msg[:60]}"
            self.state.signals.experiments_changed.emit()
            self.state.signals.spectra_changed.emit()
            if errors:
                error_box(self, f"{len(errors)} sample(s) failed:\n" +
                          "\n".join(f"{k}: {v}" for k, v in list(errors.items())[:10]))

        run_async(self, _process_many, items, cfg, on_done=done, progress=True,
                  busy_text="Processing spectra...")
