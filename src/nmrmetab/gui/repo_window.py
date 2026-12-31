"""File > Published datasets: search MetaboLights, choose files of a study (or of a Zenodo
record) and download them with their licence and origin. The download runs in its own process."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import repository as R
from .common import run_async
from .process_runner import ProcessRunner

DATA_EXT = (".mzml", ".mzxml", ".cdf", ".raw", ".d.zip", ".zip", ".msp", ".qgd")


def _table(cols):
    t = QTableWidget(0, len(cols))
    t.setHorizontalHeaderLabels(cols)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.verticalHeader().hide()
    t.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
    return t


class RepositoryWindow(QWidget):
    def __init__(self, main):
        super().__init__(main, Qt.Window)
        self.main, self.dataset, self.runner = main, None, None
        self.settings = QSettings("nmrmetab", "nmrmetab")
        self.setWindowTitle("Published datasets - nmrmetab")
        self.resize(980, 680)
        self.words = QLineEdit()
        self.words.setPlaceholderText("search MetaboLights, e.g.  Escherichia coli GC-MS")
        self.search_b = QPushButton("Search")
        self.hits = _table(["Study", "Title", "Organism"])
        self.ref = QLineEdit()
        self.ref.setPlaceholderText("study or address: MTBLS4827, zenodo:14291323, https://zenodo.org/records/...")
        self.list_b = QPushButton("Show files")
        self.about = QLabel("Choose a study above or type its number.")
        self.about.setWordWrap(True)
        self.about.setTextFormat(Qt.PlainText)          # titles come from the internet
        self.match = QLineEdit()
        self.match.setPlaceholderText("select by name, e.g.  *.mzML  QC*")
        self.files = _table(["Size (MB)", "File"])
        self.sum = QLabel("")
        self.out = QLineEdit(str(self.settings.value("repo_dir", "") or ""))
        self.out.setPlaceholderText("folder for the downloaded data")
        browse = QPushButton("Browse...")
        self.get_b, self.stop_b, self.open_b = (QPushButton(t) for t in ("Download selected", "Stop", "Open folder"))
        self.get_b.setEnabled(False)
        self.stop_b.setEnabled(False)

        def row(*ws):
            h = QHBoxLayout()
            for w in ws:
                h.addWidget(w, 1 if isinstance(w, (QLineEdit, QLabel)) else 0)
            return h
        top, low = QWidget(), QWidget()
        a, b = QVBoxLayout(top), QVBoxLayout(low)
        a.addLayout(row(self.words, self.search_b))
        a.addWidget(self.hits)
        b.addLayout(row(self.ref, self.list_b))
        b.addWidget(self.about)
        b.addLayout(row(self.match, self.sum))
        b.addWidget(self.files, 1)
        b.addLayout(row(self.out, browse, self.get_b, self.stop_b, self.open_b))
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(top)
        sp.addWidget(low)
        sp.setStretchFactor(1, 2)
        QVBoxLayout(self).addWidget(sp)
        self.search_b.clicked.connect(self.search)
        self.words.returnPressed.connect(self.search)
        self.hits.itemDoubleClicked.connect(lambda it: self._choose(it.row()))
        self.hits.itemClicked.connect(lambda it: self.ref.setText(self.hits.item(it.row(), 0).text()))
        self.list_b.clicked.connect(self.show_files)
        self.ref.returnPressed.connect(self.show_files)
        self.match.textChanged.connect(self._select)
        self.files.itemSelectionChanged.connect(self._sum)
        browse.clicked.connect(self._browse)
        self.get_b.clicked.connect(self.download)
        self.stop_b.clicked.connect(lambda: self.runner and self.runner.cancel())
        self.open_b.clicked.connect(lambda: self.out.text().strip() and Path(self.out.text().strip()).is_dir()
                                    and QDesktopServices.openUrl(QUrl.fromLocalFile(self.out.text().strip())))

    def set_busy(self, on, text="", cursor=True):       # run_async / ProcessRunner report here
        self.main.set_busy(on, text, cursor=False)
        if on:
            self.sum.setText(text)

    def show_progress(self, i, n, text=""):
        self.main.show_progress(i, n, text)
        self.sum.setText(text)

    def search(self):
        words = self.words.text().split()
        if words:
            self.search_b.setEnabled(False)
            w = run_async(self, R.search, " AND ".join(f'"{x}"' for x in words), 50, on_done=self._found,
                          busy_text="Searching MetaboLights...")
            w.signals.error.connect(lambda *_: self.search_b.setEnabled(True))

    def _found(self, hits):
        self.search_b.setEnabled(True)
        self.hits.setRowCount(len(hits))
        for i, h in enumerate(hits):
            for j, k in enumerate(("ref", "title", "organism")):
                self.hits.setItem(i, j, QTableWidgetItem(str(h[k])))
        self.sum.setText(f"{len(hits)} studies found")

    def _choose(self, row):
        self.ref.setText(self.hits.item(row, 0).text())
        self.show_files()

    def show_files(self):
        ref = self.ref.text().strip()
        if not ref:
            return
        try:
            R.parse_ref(ref)
        except ValueError as exc:
            QMessageBox.information(self, "Published datasets", str(exc))
            return
        self.list_b.setEnabled(False)
        w = run_async(self, R.describe, ref, on_done=self._described, busy_text="Reading the file list...")
        w.signals.error.connect(lambda *_: self.list_b.setEnabled(True))

    def _described(self, ds):
        self.list_b.setEnabled(True)
        self.dataset = ds
        self.about.setText(f"{ds.ref}: {ds.title}\nLicence: {ds.licence or 'not stated - check the study page'}   {ds.url}")
        self.files.setUpdatesEnabled(False)
        self.files.setRowCount(len(ds.files))
        for i, f in enumerate(ds.files):
            self.files.setItem(i, 0, QTableWidgetItem(f"{f.size / 1e6:,.1f}"))
            self.files.setItem(i, 1, QTableWidgetItem(f.name))
        self.files.setUpdatesEnabled(True)
        self._sum()

    def _select(self):
        if self.dataset is None:
            return
        pats = self.match.text().split()
        want = {id(f) for f in self.dataset.select(pats)} if pats else set()
        self.files.blockSignals(True)
        self.files.clearSelection()
        self.files.setSelectionMode(QAbstractItemView.MultiSelection)
        for i, f in enumerate(self.dataset.files):
            if id(f) in want:
                self.files.selectRow(i)
        self.files.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.files.blockSignals(False)
        self._sum()

    def chosen(self):
        rows = sorted({i.row() for i in self.files.selectionModel().selectedRows()})
        return [self.dataset.files[r] for r in rows] if self.dataset else []

    def _sum(self):
        c = self.chosen()
        self.sum.setText(f"{len(c)} of {self.files.rowCount()} files selected, {sum(f.size for f in c) / 1e6:,.0f} MB")
        self.get_b.setEnabled(bool(c) and self.runner is None)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Folder for the downloaded data", self.out.text())
        if d:
            self.out.setText(d)

    def download(self):
        c, out = self.chosen(), self.out.text().strip()
        if not c or self.runner is not None:
            return
        if not out:
            self._browse()
            out = self.out.text().strip()
            if not out:
                return
        self.settings.setValue("repo_dir", out)
        self.get_b.setEnabled(False)
        self.stop_b.setEnabled(True)
        self.runner = ProcessRunner(self, R.download_job, self.dataset, [f.name for f in c], out,
                                    operation="Downloading published data", on_done=self._done, on_end=self._end)

    def _done(self, res):
        bad = f"; {len(res['failed'])} failed (see Help > Error log, or press Download again)" if res["failed"] else ""
        self.message = f"{len(res['files'])} files saved{bad}. Origin and licence of every file: {R.MANIFEST}"

    def _end(self, state):
        self.runner = None
        self.stop_b.setEnabled(False)
        self.get_b.setEnabled(bool(self.chosen()))
        self.sum.setText(self.message if state == "done" else "Stopped - press Download again to continue where it stopped."
                         if state == "cancelled" else "The download failed - see Help > Error log.")
