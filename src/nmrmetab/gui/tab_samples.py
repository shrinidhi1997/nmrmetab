"""Samples panel: import experiments, edit groups/metadata, choose what to include."""
from __future__ import annotations

import re

import pandas as pd
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QInputDialog, QLabel, QVBoxLayout,
                               QWidget)

from ..core.io import find_experiments
from .common import PandasModel, button, combo, error_box, make_table, run_async


class SamplesPanel(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.model = PandasModel(editable_cols={"include", "sample_id", "group", "time", "batch"})
        self.table = make_table(self.model)
        self.table.clicked.connect(self._clicked)
        self.table.selectionModel().currentRowChanged.connect(lambda cur, prev: self._clicked(cur))
        self.filter = combo(["all", "1D", "2D"], "all", "show 1D / 2D experiments")
        self.filter.currentTextChanged.connect(self.refresh)
        lay = QVBoxLayout(self)
        lay.addLayout(self._row(button("Open folder...", self.open_folder,
                                       "scan a folder (and sub-folders) for Bruker/Varian/JCAMP data"),
                                button("Add files...", self.add_files)))
        lay.addLayout(self._row(button("Import groups CSV...", self.import_groups,
                                       "CSV with sample_id and any of group,time,batch columns"),
                                button("Auto-group...", self.auto_group,
                                       "derive group / time from sample names with patterns")))
        lay.addLayout(self._row(button("Include all", lambda: self._set_include(True)),
                                button("Exclude all", lambda: self._set_include(False)),
                                button("Remove selected", self.remove_selected)))
        lay.addLayout(self._row(QLabel("show:"), self.filter))
        lay.addWidget(self.table, 1)
        self.info = QLabel("No data loaded. Use 'Open folder...' to scan a data directory.")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        state.signals.experiments_changed.connect(self.refresh)
        self.model.dataChanged.connect(self._edited)

    @staticmethod
    def _row(*w):
        h = QHBoxLayout()
        for x in w:
            h.addWidget(x)
        return h

    # ----------------------------------------------------------------- actions
    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Choose data folder")
        if not d:
            return
        run_async(self, find_experiments, d, on_done=self._add_found, busy_text="Scanning folder...")

    def add_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Add spectra", "", "Spectra (*.dx *.jdx *.csv *.txt *.fid *.ft *.ft1 *.ft2);;All (*)")
        if files:
            from pathlib import Path
            self._add_found([{"path": f, "format": "file", "ndim": 1, "experiment": "1H-1D",
                              "pulprog": "", "sample_id": Path(f).stem, "has_pdata": False}
                             for f in files])

    def _add_found(self, found):
        if not found:
            error_box(self, "No NMR experiments found in that folder.")
            return
        new = pd.DataFrame(found)
        new["include"] = new["experiment"].isin(["1H-1D", "1H-WS", "1H-NOESY1D", "CPMG"]) | (new["ndim"] == 2)
        for c in ("group", "time", "batch"):
            new[c] = ""
        new["status"] = "loaded"
        e = self.state.experiments
        new = new[~new["path"].isin(e["path"])] if not e.empty else new
        cols = list(self.state.experiments.columns)
        self.state.experiments = pd.concat([e, new.reindex(columns=cols)], ignore_index=True)
        self.state.signals.experiments_changed.emit()

    def import_groups(self):
        path, _ = QFileDialog.getOpenFileName(self, "Groups table", "", "CSV (*.csv);;Excel (*.xlsx)")
        if not path:
            return
        t = pd.read_excel(path) if path.endswith("xlsx") else pd.read_csv(path)
        if "sample_id" not in t:
            error_box(self, "The table needs a 'sample_id' column.")
            return
        e = self.state.experiments.set_index("sample_id")
        for c in t.columns:
            if c == "sample_id":
                continue
            e[c] = t.set_index("sample_id")[c].reindex(e.index).combine_first(
                e[c] if c in e else pd.Series(index=e.index, dtype=object))
        self.state.experiments = e.reset_index()
        self.state.signals.experiments_changed.emit()

    def auto_group(self):
        txt, ok = QInputDialog.getText(
            self, "Auto-group",
            "Patterns 'group=regex' separated by ';' (first match wins).\n"
            "Time is read from numbers followed by H/HR/HOURS (or D/DAY = 24 h).",
            text="RH100=RH-?M?1[0O]{2};RH50=RH-?M?5[0O]|RHSO;control=C[O]?N[TI]?R|CONTR|CNTR")
        if not ok:
            return
        rules = []
        for part in txt.split(";"):
            if "=" in part:
                g, rx = part.split("=", 1)
                rules.append((g.strip(), re.compile(rx.strip(), re.I)))
        e = self.state.experiments
        for i, r in e.iterrows():
            name = f"{r['sample_id']} {r['path']}"
            for g, rx in rules:
                if rx.search(str(r["sample_id"])):
                    e.at[i, "group"] = g
                    break
            m = re.search(r"(\d+)\s*(?:H|HR|HRS|HOURS?)\b", name.upper().replace("-", " "))
            d = re.search(r"(\d+)\s*(?:D|DAYS?|DY)\b", name.upper().replace("-", " "))
            if d:
                e.at[i, "time"] = int(d.group(1)) * 24
            elif m:
                e.at[i, "time"] = int(m.group(1))
        self.state.signals.experiments_changed.emit()

    def _set_include(self, v):
        if not self.state.experiments.empty:
            self.state.experiments["include"] = v
            self.state.signals.experiments_changed.emit()

    def remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        if not rows:
            return
        ids = set(self.model.frame.iloc[rows]["sample_id"])
        self.state.experiments = self.state.experiments[~self.state.experiments["sample_id"].isin(ids)].reset_index(drop=True)
        for sid in ids:
            self.state.processed.pop(sid, None)
        self.state.signals.experiments_changed.emit()

    # ----------------------------------------------------------------- sync
    def refresh(self):
        e = self.state.experiments
        f = self.filter.currentText()
        view = e if f == "all" else e[e["ndim"].astype(int) == (1 if f == "1D" else 2)]
        cols = ["include", "sample_id", "experiment", "group", "time", "batch", "status", "pulprog", "path"]
        self.model.set_frame(view.reindex(columns=cols))
        self.table.resizeColumnsToContents()
        n1 = int((e["ndim"].astype(int) == 1).sum()) if not e.empty else 0
        self.info.setText(f"{len(e)} experiments ({n1} 1D, {len(e) - n1} 2D); "
                          f"{len(self.state.processed)} processed. Click a row to view it.")

    def _edited(self, *a):
        view = self.model.frame
        e = self.state.experiments.set_index("path")
        for c in ("include", "sample_id", "group", "time", "batch"):
            e.loc[view["path"], c] = view[c].values
        e["include"] = e["include"].astype(str).str.lower().isin(["true", "1", "yes"])
        self.state.experiments = e.reset_index().reindex(columns=self.state.experiments.columns)

    def _clicked(self, idx):
        if not idx.isValid() or idx.row() >= len(self.model.frame):
            return
        sid = self.model.frame.iloc[idx.row()]["sample_id"]
        if sid == self.state.current and sid in self.state.processed:
            return
        self.state.current = sid
        self.state.signals.selection_changed.emit(sid)
