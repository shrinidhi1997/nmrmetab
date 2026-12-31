"""Statistics tab: pre-treatment (missing values, filtering, QC drift / batch
correction), univariate tests, PCA (+ outlier diagnostics), PLS-DA, OPLS-DA,
ASCA, heatmaps, boxplots, ROC, correlation and networks, clustering, random
forest, time trajectories, STOCSY, power analysis and KEGG pathway enrichment."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLineEdit, QScrollArea, QSplitter, QVBoxLayout,
                               QWidget)

from .. import stats as st
from .. import viz
from ..core.normalization import NORM_METHODS, SCALE_METHODS, TRANSFORMS, normalize, scale, transform
from .common import (MplCanvas, PandasModel, button, check, combo, dspin, error_box, group, ispin, label,
                     make_table, run_async, save_table)

ANALYSES = ["Univariate + volcano (A vs B)", "Multi-group ANOVA / Kruskal", "PCA scores", "PCA loadings",
            "PLS-DA", "PLS-DA permutation test", "OPLS-DA S-plot", "Heatmap (clustered)",
            "Boxplots (top features)", "ROC (top feature)", "Correlation matrix", "Sample dendrogram",
            "Random forest importance", "Time trajectory (feature)", "STOCSY (driver ppm, full spectra)",
            "PCA loadings spectrum (full spectra)", "PCA outliers (T² vs Q / DModX)",
            "ASCA (group × second factor)", "QC drift plot (feature)", "QC summary (RSD, D-ratio)",
            "Correlation network", "Pathway enrichment (KEGG, significant hits)",
            "Pathway enrichment (KEGG, ranked, no cut-off)", "Power analysis / sample size (A vs B)"]


class StatsTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.extra_tables: dict = {}
        self.extra_meta = pd.DataFrame()
        self.source = combo(["bins", "integrals", "concentrations"], "bins")
        self.subset_col = combo(["(all samples)"])
        self.subset_val = QLineEdit(); self.subset_val.setPlaceholderText("value(s), comma separated")
        self.group_col = combo(["group"])
        self.ga = combo([]); self.gb = combo([])
        self.norm = combo(NORM_METHODS, "none")
        self.trans = combo(TRANSFORMS, "log2")
        self.scal = combo(SCALE_METHODS, "pareto")
        self.test = combo(st.TESTS[:5], "welch")
        self.corr = combo(st.CORRECTIONS, "fdr_bh")
        self.fc = dspin(1.0, 0, 10, 0.1, 2, "|log2 fold change| threshold")
        self.alpha = dspin(0.05, 0.0001, 1, 0.01, 4, "significance level")
        self.use_adj = check("use adjusted p", True)
        self.ncomp = ispin(2, 1, 10)
        self.nperm = ispin(100, 0, 5000)
        self.pcx = ispin(1, 1, 10); self.pcy = ispin(2, 1, 10)
        self.labels = check("label points", False)
        self.top = ispin(30, 2, 500, "top N features for heatmap / boxplots / labels")
        self.feature = combo([], tooltip="feature for ROC / trajectory")
        self.time_col = combo(["time"])
        self.driver = dspin(1.33, -1, 12, 0.01, 3, suffix=" ppm")
        self.analysis = combo(ANALYSES, ANALYSES[0])
        # pre-treatment: missing values, filtering, QC-based drift / batch correction
        self.impute = combo(st.IMPUTE_METHODS, "half-min", "how missing (or zero) values are filled")
        self.zero_missing = check("zeros are missing values", True)
        self.max_missing = dspin(0.5, 0, 1, 0.05, 2, "drop features missing in more than this fraction of samples")
        self.qc_col = combo(["(none)"], tooltip="metadata column that marks the pooled QC samples")
        self.qc_val = QLineEdit("QC"); self.qc_val.setToolTip("value(s) of that column for QC samples")
        self.order_col = combo(["(file order)"], tooltip="injection / acquisition order column")
        self.batch_col = combo(["(none)"], tooltip="analytical batch column")
        self.drift = check("QC drift correction (LOESS)", False)
        self.batchc = combo(st.BATCH_METHODS, "none", "remove batch offsets (median of each batch)")
        self.max_rsd = dspin(30, 0, 1000, 5, 0, "drop features whose QC RSD is above this (%) - 0 = keep all")
        self.drop_qc = check("leave QC samples out of the tests", True)
        from ..library.online import ORGANISMS
        self.organism = combo(["(all KEGG pathways)"] + [f"{k} - {v}" for k, v in ORGANISMS.items()], "eco - " +
                              ORGANISMS.get("eco", ""), "pathways of this organism for enrichment")
        self.r_thr = dspin(0.7, 0.1, 1, 0.05, 2, "|r| threshold for the correlation network")
        self.canvas = MplCanvas()
        self.canvas.publish_as = "Statistics"
        self.model = PandasModel()
        self.info = label("")
        for w in (self.source, self.group_col, self.subset_col):
            w.currentTextChanged.connect(self._refresh_choices)
        form = QWidget(); fl = QVBoxLayout(form)
        fl.addWidget(group("Data", [("table", self.source), button("Load table from file...", self.load_table),
                                    button("Load sample info (CSV)...", self.load_sample_info,
                                           "CSV with sample_id plus any columns - e.g. injection order, batch, "
                                           "QC / sample type, time, second factor"),
                                    ("subset by", self.subset_col), ("keep values", self.subset_val),
                                    ("group column", self.group_col), ("group A", self.ga), ("group B", self.gb)]))
        fl.addWidget(group("Missing values && QC", [("impute", self.impute), self.zero_missing,
                                                   ("max missing", self.max_missing), ("QC column", self.qc_col),
                                                   ("QC value", self.qc_val), ("injection order", self.order_col),
                                                   ("batch column", self.batch_col), self.drift,
                                                   ("batch correction", self.batchc), ("max QC RSD %", self.max_rsd),
                                                   self.drop_qc]))
        fl.addWidget(group("Pre-treatment", [("normalise", self.norm), ("transform", self.trans),
                                             ("scaling", self.scal)]))
        fl.addWidget(group("Univariate", [("test", self.test), ("correction", self.corr), ("|log2FC| ≥", self.fc),
                                          ("alpha", self.alpha), self.use_adj]))
        fl.addWidget(group("Multivariate", [("components", self.ncomp), ("permutations", self.nperm),
                                            ("x axis PC", self.pcx), ("y axis PC", self.pcy), self.labels,
                                            ("top N", self.top)]))
        fl.addWidget(group("Feature / time / STOCSY", [("feature", self.feature),
                                                       ("time / 2nd factor", self.time_col),
                                                       ("STOCSY driver", self.driver)]))
        fl.addWidget(group("Network && pathways", [("network |r| ≥", self.r_thr), ("organism", self.organism)]))
        fl.addWidget(group("Run", [("analysis", self.analysis), button("Run analysis", self.run),
                                   button("Colours...", lambda: (self.window().colours(), self.run())),
                                   button("Save figure...", lambda: self.canvas.save(self)),
                                   button("Export result table...", lambda: save_table(self, self.model.frame, "stats.csv"))]))
        fl.addStretch(1)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(form); scroll.setMinimumWidth(420)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        rsp = QSplitter(Qt.Vertical); rsp.addWidget(self.canvas); rsp.addWidget(make_table(self.model))
        rsp.setStretchFactor(0, 3)
        right = QWidget(); rl = QVBoxLayout(right); rl.addWidget(rsp, 1); rl.addWidget(self.info)
        sp = QSplitter(); sp.addWidget(scroll); sp.addWidget(right); sp.setStretchFactor(1, 1)
        QHBoxLayout(self).addWidget(sp)
        state.signals.tables_changed.connect(self._refresh_choices)
        state.signals.experiments_changed.connect(self._refresh_meta)

    # ---------------------------------------------------------------- choices
    def _tables(self):
        t = dict(self.state.tables)
        t.update(self.extra_tables)
        return {k: v for k, v in t.items() if isinstance(v, pd.DataFrame) and k not in ("bin_info", "confidences")}

    def load_table(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Feature table (samples in rows)", "",
                                                  "CSV (*.csv);;Excel (*.xlsx)")
        if not path:
            return
        t = pd.read_excel(path, index_col=0) if path.endswith("xlsx") else pd.read_csv(path, index_col=0)
        name = path.replace("\\", "/").split("/")[-1]
        if "Label" in t.columns:
            self.extra_tables[name + ":labels"] = t[["Label"]]
        self.extra_tables[name] = t.select_dtypes("number")
        self._refresh_choices()
        self.source.setCurrentText(name)

    def load_sample_info(self):
        path, _ = QFileDialog.getOpenFileName(self, "Sample information (sample_id + columns)", "",
                                              "CSV (*.csv);;Excel (*.xlsx)")
        if not path:
            return
        t = pd.read_excel(path) if path.endswith("xlsx") else pd.read_csv(path)
        key = "sample_id" if "sample_id" in t else ("sample" if "sample" in t else t.columns[0])
        t[key] = t[key].astype(str)
        self.extra_meta = t.set_index(key)
        self._refresh_meta()

    def _meta(self):
        m = self.state.meta()
        if not self.extra_meta.empty:
            m = self.extra_meta.copy() if m.empty else self.extra_meta.combine_first(m)
        for k, v in self.extra_tables.items():
            if k.endswith(":labels"):
                m = pd.concat([m, v.rename(columns={"Label": "group"})]) if m.empty else m.combine_first(
                    v.rename(columns={"Label": "group"}))
        return m

    def _refresh_meta(self):
        m = self._meta()
        cols = list(m.columns) if not m.empty else ["group"]
        for w, extra in ((self.group_col, []), (self.subset_col, ["(all samples)"]), (self.time_col, []),
                         (self.qc_col, ["(none)"]), (self.order_col, ["(file order)"]),
                         (self.batch_col, ["(none)"])):
            cur = w.currentText()
            w.blockSignals(True)
            w.clear(); w.addItems(extra + cols)
            if cur in extra + cols:
                w.setCurrentText(cur)
            w.blockSignals(False)
        self._refresh_choices()

    def _refresh_choices(self):
        tabs = self._tables()
        cur = self.source.currentText()
        self.source.blockSignals(True)
        self.source.clear(); self.source.addItems([k for k in tabs if not k.endswith(":labels")] or ["bins"])
        if cur in tabs:
            self.source.setCurrentText(cur)
        self.source.blockSignals(False)
        m = self._meta()
        gc = self.group_col.currentText()
        levels = sorted(m[gc].dropna().astype(str).unique()) if (not m.empty and gc in m) else []
        for w, i in ((self.ga, 0), (self.gb, 1)):
            c = w.currentText()
            w.clear(); w.addItems(levels)
            if c in levels:
                w.setCurrentText(c)
            elif len(levels) > i:
                w.setCurrentIndex(i)
        t = tabs.get(self.source.currentText())
        self.feature.clear()
        if t is not None:
            self.feature.addItems([str(c) for c in t.columns])

    # ---------------------------------------------------------------- data
    def _data(self):
        t = self._tables().get(self.source.currentText())
        if t is None or t.empty:
            raise ValueError("No table yet - build the dataset, integrate regions or profile samples first.")
        m = self._meta()
        t = t.copy()
        t.index = t.index.astype(str)
        if self.subset_col.currentText() != "(all samples)" and self.subset_val.text().strip():
            col = self.subset_col.currentText()
            keep = [v.strip() for v in self.subset_val.text().split(",")]
            vals = m[col].reindex(t.index).astype(str)
            t = t[vals.isin(keep)]
        gc = self.group_col.currentText()
        groups = (m[gc].reindex(t.index).astype(str) if (not m.empty and gc in m)
                  else pd.Series("all", index=t.index))
        groups = groups.replace({"nan": np.nan, "": np.nan})
        t = t.loc[groups.notna()]
        groups = groups.loc[t.index]
        t, groups = self._pretreat(t, groups, m)
        t = t.loc[:, t.std() > 0]
        raw = t
        if self.norm.currentText() != "none":
            raw = normalize(raw, self.norm.currentText())
        tt = transform(raw, self.trans.currentText())
        X = scale(tt, self.scal.currentText())
        return raw, tt, X, groups, m.reindex(t.index) if not m.empty else pd.DataFrame(index=t.index)

    def _qc_mask(self, idx, m):
        col = self.qc_col.currentText()
        if col == "(none)" or m.empty or col not in m:
            return None
        vals = {v.strip().lower() for v in self.qc_val.text().split(",") if v.strip()}
        return m[col].reindex(idx).astype(str).str.lower().isin(vals)

    def _order(self, idx, m):
        col = self.order_col.currentText()
        if col != "(file order)" and not m.empty and col in m:
            o = pd.to_numeric(m[col].reindex(idx), errors="coerce")
            if o.notna().all():
                return o
        return pd.Series(np.arange(len(idx), dtype=float), index=idx)

    def _batch(self, idx, m):
        col = self.batch_col.currentText()
        if col == "(none)" or m.empty or col not in m:
            return None
        return m[col].reindex(idx).astype(str)

    def _pretreat(self, t, groups, m):
        """drift / batch correction -> feature filter -> imputation -> drop QCs."""
        self.pretreat_report = None
        qc = self._qc_mask(t.index, m)
        batch = self._batch(t.index, m)
        zm = self.zero_missing.isChecked()
        if self.drift.isChecked():
            if qc is None or qc.sum() < 2:
                raise ValueError("QC drift correction needs a QC column / value marking at least 2 QC samples.")
            t, rep = st.drift_correct(t, self._order(t.index, m), qc, batch, zero_as_missing=zm)
            self.pretreat_report = rep
        if self.batchc.currentText() != "none" and batch is not None:
            t = st.batch_correct(t, batch, self.batchc.currentText(), reference_mask=qc if (qc is not None and
                                                                                              qc.sum() >= 2) else None)
        rsd_max = self.max_rsd.value() if (qc is not None and qc.sum() >= 2 and self.max_rsd.value() > 0) else 1e12
        t, rep = st.filter_features(t, self.max_missing.value(), qc, rsd_max, zero_as_missing=zm)
        self.filter_report = rep
        t = st.impute(t, self.impute.currentText(), zero_as_missing=zm)
        if self.impute.currentText() == "none":
            t = t.fillna(0.0)
        if qc is not None and self.drop_qc.isChecked() and self.analysis.currentText() not in (
                "QC drift plot (feature)", "QC summary (RSD, D-ratio)", "PCA scores", "PCA outliers (T² vs Q / DModX)"):
            t, groups = t.loc[~qc.to_numpy()], groups.loc[~qc.to_numpy()]
        return t, groups

    def _org(self):
        o = self.organism.currentText()
        return None if o.startswith("(") else o.split(" - ")[0]

    # ---------------------------------------------------------------- run
    def run(self):
        try:
            raw, tt, X, g, meta = self._data()
        except Exception as exc:
            error_box(self, str(exc))
            return
        a, b = self.ga.currentText(), self.gb.currentText()
        an = self.analysis.currentText()
        fig = self.canvas.figure
        out = pd.DataFrame()
        msg = f"{len(X)} samples × {X.shape[1]} features; groups: " + \
              ", ".join(f"{k} ({v})" for k, v in g.value_counts().items())
        try:
            if an.startswith("Univariate"):
                out = st.two_group(raw, g, a, b, self.test.currentText(), self.corr.currentText())
                viz.volcano(out, self.fc.value(), self.alpha.value(), self.use_adj.isChecked(),
                            self.top.value(), fig=fig, title=f"{b} vs {a}")
                pcol = "p_adj" if self.use_adj.isChecked() else "p_value"
                n_sig = int(((out[pcol] <= self.alpha.value()) & (out["log2_fc"].abs() >= self.fc.value())).sum())
                msg += f" — {n_sig} significant features"
            elif an.startswith("Multi-group"):
                out = st.multi_group(raw, g, "anova" if self.test.currentText() in ("welch", "student") else "kruskal",
                                     self.corr.currentText())
                top = list(out.index[: min(6, len(out))])
                viz.boxplot(tt, g, top, fig=fig)
            elif an == "PCA scores":
                r = st.pca(X, max(self.pcx.value(), self.pcy.value(), 2))
                out = r.scores.join(meta)
                out["hotelling_T2"] = r.hotelling_t2
                viz.scores(r.scores, g, f"PC{self.pcx.value()}", f"PC{self.pcy.value()}", r.explained,
                           labels=self.labels.isChecked(), fig=fig, title="PCA")
                outl = r.hotelling_t2[r.hotelling_t2 > r.t2_limit].index.tolist() if np.isfinite(r.t2_limit) else []
                msg += f" — explained {np.round(r.explained * 100, 1)} %; T² outliers: {', '.join(outl) or 'none'}"
            elif an == "PCA loadings":
                r = st.pca(X, max(self.pcx.value(), self.pcy.value(), 2))
                out = r.loadings
                col = f"PC{self.pcx.value()}"
                viz.bar_ranking(r.loadings[col].abs(), self.top.value(), fig=fig, title=f"|loadings| {col}")
            elif an == "PLS-DA":
                r = st.plsda(X, g, self.ncomp.value())
                out = pd.DataFrame({"VIP": r.vip, "coefficient": r.coefficients.reindex(r.vip.index)})
                yname = "t2" if r.n_components > 1 else "t1"
                viz.scores(r.scores, g, "t1", yname, labels=self.labels.isChecked(), fig=fig,
                           title=f"PLS-DA  R2X={r.r2x:.2f} R2Y={r.r2y:.2f} Q2={r.q2:.2f}  CV acc={r.accuracy_cv:.2f}")
                msg += f" — VIP>1: {int((r.vip > 1).sum())} features"
            elif an == "PLS-DA permutation test":
                n = self.nperm.value() or 100

                def work():
                    return st.plsda(X, g, self.ncomp.value(), n_permutations=n)

                def done(r):
                    viz.permutation_plot(r.permutation, r.q2, r.r2y, fig=fig)
                    self.canvas.canvas.draw_idle()
                    self.canvas.publish(an)
                    self.model.set_frame(pd.DataFrame({"VIP": r.vip}).reset_index())
                    self.info.setText(f"Permutation test ({n}): p(Q2)={r.permutation['p_q2']:.4f}, "
                                      f"p(R2Y)={r.permutation['p_r2y']:.4f}")

                run_async(self, work, on_done=done, busy_text="Permutation test...")
                return
            elif an.startswith("OPLS-DA"):
                sub = g.isin([a, b])
                r = st.oplsda(X[sub], g[sub], n_orth=max(self.ncomp.value() - 1, 1))
                out = pd.DataFrame({"p_pred": r.p_pred, "p_corr": r.p_corr, "VIP": r.vip.reindex(r.p_pred.index)})
                out = out.reindex(out["VIP"].sort_values(ascending=False).index)
                viz.splot(r, fig=fig, top_labels=self.top.value())
                msg += f" — OPLS-DA {b} vs {a}: R2Y={r.r2y:.3f}, Q2={r.q2:.3f}, R2X(pred)={r.r2x_pred:.3f}"
            elif an.startswith("Heatmap"):
                viz.heatmap(tt, g, top=self.top.value(), fig=fig)
                out = tt
            elif an.startswith("Boxplots"):
                uni = st.multi_group(raw, g) if g.nunique() > 2 else st.two_group(raw, g, a, b)
                feats = list(uni.index[: min(self.top.value(), 9)])
                viz.boxplot(tt, g, feats, fig=fig)
                out = uni
            elif an.startswith("ROC"):
                sub = g.isin([a, b])
                out = st.roc_table(raw[sub], g[sub])
                f = self.feature.currentText() or out.index[0]
                if f not in raw:
                    f = out.index[0]
                viz.roc_plot(st.roc(raw.loc[sub, f], g[sub], positive=b), fig=fig, title=f"{f}: {b} vs {a}")
            elif an.startswith("Correlation"):
                cols = list(tt.var().sort_values(ascending=False).index[: self.top.value()])
                out = st.correlation_matrix(tt[cols], "spearman")
                viz.correlation_heatmap(out, fig=fig, title="Spearman correlation")
            elif an.startswith("Sample dendrogram"):
                Z = st.hierarchical(X)
                viz.dendrogram(Z, labels=[f"{i} [{g[i]}]" for i in X.index], fig=fig)
            elif an.startswith("Random forest"):
                r = st.random_forest(X, g)
                out = r["importance"].to_frame("importance")
                viz.bar_ranking(r["importance"], self.top.value(), fig=fig,
                                title=f"Random forest (OOB accuracy {r['oob_accuracy']:.2f})")
            elif an.startswith("Time trajectory"):
                f = self.feature.currentText()
                tc_col = self.time_col.currentText()
                tc = st.time_course(tt, meta.assign(**{self.group_col.currentText(): g}), tc_col,
                                    self.group_col.currentText(), f)
                out = tc
                viz.trajectory(tc, self.group_col.currentText(), tc_col, fig=fig, title=f)
            elif an.startswith("STOCSY"):
                ds = self.state.dataset
                if ds is None:
                    raise ValueError("Build the dataset (Dataset tab) first.")
                from ..identify.stocsy import correlated_peaks, stocsy
                r, cov = stocsy(ds, self.driver.value())
                viz.loadings_spectrum(ds.ppm, cov, color_by=r, fig=fig,
                                      title=f"STOCSY driver {self.driver.value():.3f} ppm")
                out = correlated_peaks(ds, self.driver.value(), 0.7)
            elif an.startswith("PCA outliers"):
                out = st.pca_diagnostics(X, max(self.ncomp.value(), 2)).join(meta)
                viz.influence_plot(out, g, fig=fig)
                bad = out.index[out["T2_outlier"] | out["Q_outlier"]].tolist()
                msg += f" — outliers (T² or Q above the 95 % limit): {', '.join(map(str, bad)) or 'none'}"
            elif an.startswith("ASCA"):
                f2 = self.time_col.currentText()
                gc = self.group_col.currentText()
                if f2 == gc or f2 not in meta:
                    raise ValueError("Choose a second factor (e.g. time) in 'time / 2nd factor' that differs "
                                     "from the group column.")
                design = pd.DataFrame({gc: g, f2: meta[f2].astype(str)}).dropna()
                n = self.nperm.value() or 200

                def work():
                    return st.asca(X.loc[design.index], design, n_permutations=n)

                def done(r):
                    eff = r.effects["effect"].iloc[0]
                    best = r.effects.dropna(subset=["p_value"]).sort_values("p_value")
                    if len(best):
                        eff = best["effect"].iloc[0]
                    viz.asca_plot(r, eff, g if eff == gc else design[f2] if eff == f2 else
                                  design[gc] + " | " + design[f2], fig=fig)
                    self.canvas.canvas.draw_idle()
                    self.canvas.publish(an)
                    self.model.set_frame(r.effects)
                    self.info.setText(msg + f" — ASCA ({n} permutations); showing '{eff}'")

                run_async(self, work, on_done=done, busy_text="ASCA permutations...")
                return
            elif an.startswith("QC drift") or an.startswith("QC summary"):
                full = self._tables().get(self.source.currentText()).copy()
                full.index = full.index.astype(str)
                mm = self._meta()
                qc = self._qc_mask(full.index, mm)
                if qc is None or qc.sum() < 2:
                    raise ValueError("Set the QC column and value (at least 2 QC samples).")
                if an.startswith("QC summary"):
                    out = st.qc_summary(full, qc, self.zero_missing.isChecked())
                    v = out["qc_rsd"].dropna()
                    viz.bar_ranking(v, self.top.value(), fig=fig, title="QC RSD % (highest)", threshold=30)
                    msg = (f"{len(v)} features; QC RSD ≤ 20 %: {int((v <= 20).sum())}, ≤ 30 %: "
                           f"{int((v <= 30).sum())}; median {v.median():.1f} %")
                else:
                    f = self.feature.currentText() or str(full.columns[0])
                    order, batch = self._order(full.index, mm), self._batch(full.index, mm)
                    corr, rep = st.drift_correct(full[[f]], order, qc, batch, zero_as_missing=self.zero_missing.isChecked())
                    viz.qc_drift(full[f], order, qc, corr[f], batch, fig=fig, title=f)
                    out = rep
                    msg = f"{f}: QC RSD {rep['qc_rsd_before'].iloc[0]:.1f} % -> {rep['qc_rsd_after'].iloc[0]:.1f} %"
            elif an == "Correlation network":
                out = st.correlation_network(tt, "spearman", self.r_thr.value(), self.alpha.value(),
                                             max_features=self.top.value())
                fcv = None
                if a and b and g.isin([a, b]).sum() and a != b:
                    fcv = (tt[g == b].mean() - tt[g == a].mean()).rename(f"{b} - {a}")
                viz.correlation_network(out, fig=fig, node_values=fcv)
                msg += f" — {len(out)} edges with |r| ≥ {self.r_thr.value():.2f} (FDR ≤ {self.alpha.value()})"
            elif an.startswith("Pathway enrichment"):
                uni = st.two_group(raw, g, a, b, self.test.currentText(), self.corr.currentText())
                method = "rank" if "ranked" in an else "ora"
                org = self._org()
                lib = getattr(self.state, "library", None)
                alpha, fc, pc = self.alpha.value(), self.fc.value(), "p_adj" if self.use_adj.isChecked() else "p_value"

                def work():
                    from ..stats.enrichment import enrichment_from_results
                    return enrichment_from_results(uni, org, alpha, pc, fc if method == "ora" else 0, lib, method)

                def done(r):
                    pw, mapping = r
                    viz.enrichment_plot(pw, self.top.value(), fig=fig,
                                        title=f"KEGG pathways{' of ' + org if org else ''}: {b} vs {a}"
                                              f" ({'ranked' if method == 'rank' else 'ORA'})")
                    self.canvas.canvas.draw_idle()
                    self.canvas.publish(an)
                    self.model.set_frame(pw.round(6) if len(pw) else mapping)
                    self.info.setText(f"{int((mapping['kegg'] != '').sum())} of {len(mapping)} features matched to "
                                      f"KEGG; {len(pw)} pathways tested")

                run_async(self, work, on_done=done, busy_text="KEGG pathway enrichment...")
                return
            elif an.startswith("Power analysis"):
                out = st.power_analysis(tt, g, a, b, self.alpha.value())
                viz.power_curve(out, fig=fig, title=f"Predicted power ({b} vs {a})")
                hit = out[out["mean_power"] >= 0.8]
                msg += (f" — about {int(hit['n_per_group'].iloc[0])} samples per group for 80 % mean power"
                        if len(hit) else " — 80 % power not reached with up to 50 per group")
            elif an.startswith("PCA loadings spectrum"):
                ds = self.state.dataset
                if ds is None:
                    raise ValueError("Build the dataset (Dataset tab) first.")
                Xf = pd.DataFrame(ds.X, index=ds.sample_ids)
                Xf = scale(Xf, self.scal.currentText())
                r = st.pca(Xf, 3)
                k = f"PC{self.pcx.value()}"
                corr = np.array([np.corrcoef(r.scores[k], Xf.iloc[:, j])[0, 1] if Xf.iloc[:, j].std() > 0 else 0
                                 for j in range(Xf.shape[1])])
                viz.loadings_spectrum(ds.ppm, r.loadings[k].values, color_by=np.nan_to_num(corr), fig=fig,
                                      title=f"{k} loadings ({r.explained[self.pcx.value() - 1] * 100:.1f} %)")
                out = r.scores
        except Exception as exc:
            error_box(self, f"{exc}")
            return
        self.canvas.canvas.draw_idle()
        self.canvas.publish(an)
        self.model.set_frame(out.round(6).reset_index() if isinstance(out, pd.DataFrame) else pd.DataFrame())
        rep = getattr(self, "filter_report", None)
        if rep is not None and (rep["removed"] != "").any():
            msg += " — removed: " + ", ".join(f"{k} {v}" for k, v in rep.loc[rep["removed"] != "", "removed"]
                                              .value_counts().items())
        self.info.setText(msg)
