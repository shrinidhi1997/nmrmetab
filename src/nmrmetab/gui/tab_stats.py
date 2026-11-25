"""Statistics tab: univariate tests, PCA, PLS-DA, OPLS-DA, heatmaps, boxplots,
ROC, correlation, clustering, random forest, time trajectories, STOCSY."""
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
            "PCA loadings spectrum (full spectra)"]


class StatsTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.extra_tables: dict = {}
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
        self.canvas = MplCanvas()
        self.canvas.publish_as = "Statistics"
        self.model = PandasModel()
        self.info = label("")
        for w in (self.source, self.group_col, self.subset_col):
            w.currentTextChanged.connect(self._refresh_choices)
        form = QWidget(); fl = QVBoxLayout(form)
        fl.addWidget(group("Data", [("table", self.source), button("Load table from file...", self.load_table),
                                    ("subset by", self.subset_col), ("keep values", self.subset_val),
                                    ("group column", self.group_col), ("group A", self.ga), ("group B", self.gb)]))
        fl.addWidget(group("Pre-treatment", [("normalise", self.norm), ("transform", self.trans),
                                             ("scaling", self.scal)]))
        fl.addWidget(group("Univariate", [("test", self.test), ("correction", self.corr), ("|log2FC| ≥", self.fc),
                                          ("alpha", self.alpha), self.use_adj]))
        fl.addWidget(group("Multivariate", [("components", self.ncomp), ("permutations", self.nperm),
                                            ("x axis PC", self.pcx), ("y axis PC", self.pcy), self.labels,
                                            ("top N", self.top)]))
        fl.addWidget(group("Feature / time / STOCSY", [("feature", self.feature), ("time column", self.time_col),
                                                       ("STOCSY driver", self.driver)]))
        fl.addWidget(group("Run", [("analysis", self.analysis), button("Run analysis", self.run),
                                   button("Colours...", lambda: (self.window().colours(), self.run())),
                                   button("Save figure...", lambda: self.canvas.save(self)),
                                   button("Export result table...", lambda: save_table(self, self.model.frame, "stats.csv"))]))
        fl.addStretch(1)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(form); scroll.setMinimumWidth(330)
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

    def load_table(self):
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

    def _meta(self):
        m = self.state.meta()
        for k, v in self.extra_tables.items():
            if k.endswith(":labels"):
                m = pd.concat([m, v.rename(columns={"Label": "group"})]) if m.empty else m.combine_first(
                    v.rename(columns={"Label": "group"}))
        return m

    def _refresh_meta(self):
        m = self._meta()
        cols = list(m.columns) if not m.empty else ["group"]
        for w, extra in ((self.group_col, []), (self.subset_col, ["(all samples)"]), (self.time_col, [])):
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
        t = t.loc[:, t.std() > 0]
        raw = t
        if self.norm.currentText() != "none":
            raw = normalize(raw, self.norm.currentText())
        tt = transform(raw, self.trans.currentText())
        X = scale(tt, self.scal.currentText())
        return raw, tt, X, groups, m.reindex(t.index) if not m.empty else pd.DataFrame(index=t.index)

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
        self.info.setText(msg)
