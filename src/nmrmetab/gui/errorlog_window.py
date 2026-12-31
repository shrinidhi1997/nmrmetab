"""Help > Error log: every recorded error with the operation, the file, the
source line and the full traceback."""
from __future__ import annotations

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFontDatabase
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from .. import errorlog

COLUMNS = [("time", "Time"), ("level", "Level"), ("operation", "During"), ("item", "File / sample"),
           ("type", "Type"), ("message", "Message"), ("source", "Source (file:line)")]


class RecordBridge(QObject):
    """Brings records logged in any thread to the user-interface thread."""
    added = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        errorlog.add_listener(self._emit)

    def _emit(self, rec):
        try:
            self.added.emit(rec)
        except RuntimeError:            # window already deleted
            errorlog.remove_listener(self._emit)

    def close(self):
        errorlog.remove_listener(self._emit)


class ErrorLogWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Error log - nmrmetab")
        self.resize(1050, 640)
        self.records: list = []
        self.shown: list = []
        self.level = QComboBox()
        self.level.addItems(["all"] + list(errorlog.LEVELS))
        self.find = QLineEdit()
        self.find.setPlaceholderText("filter by file, message, source ...")
        self.count = QLabel()
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels([t for _, t in COLUMNS])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        for i, w in enumerate((135, 60, 170, 150, 110, 280)):
            self.table.setColumnWidth(i, w)
        self.detail = QPlainTextEdit(readOnly=True)
        self.detail.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.detail.setPlaceholderText("Click an error to see where it came from.")
        top = QHBoxLayout()
        for w in (QLabel("show"), self.level, self.find, self.count):
            top.addWidget(w)
        top.setStretch(2, 1)
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(self.table)
        sp.addWidget(self.detail)
        sp.setSizes([340, 260])
        bottom = QHBoxLayout()
        for text, fn in (("Refresh", self.reload), ("Copy report", self.copy), ("Save report...", self.save),
                         ("Open log folder", self.open_folder), ("Clear log...", self.clear)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, f=fn: f())
            bottom.addWidget(b)
        bottom.addStretch(1)
        v = QVBoxLayout(self)
        v.addLayout(top)
        v.addWidget(sp, 1)
        v.addLayout(bottom)
        self.level.currentTextChanged.connect(lambda *_: self.fill())
        self.find.textChanged.connect(lambda *_: self.fill())
        self.table.itemSelectionChanged.connect(self._show)
        self.reload()

    def reload(self):
        self.records = errorlog.read_records(limit=2000)
        self.fill()

    def fill(self):
        lv, q = self.level.currentText(), self.find.text().strip().lower()
        self.shown = [r for r in self.records if (lv == "all" or r.get("level") == lv) and
                      (not q or any(q in str(r.get(k, "")).lower() for k, _ in COLUMNS))]
        self.table.setRowCount(len(self.shown))
        for i, r in enumerate(self.shown):
            for j, (k, _) in enumerate(COLUMNS):
                it = QTableWidgetItem(str(r.get(k, "")).split("\n")[0][:300])
                it.setToolTip(str(r.get(k, ""))[:1000])
                self.table.setItem(i, j, it)
        self.count.setText(f"{len(self.shown)} of {len(self.records)}")
        self.detail.clear()
        if self.shown:
            self.table.selectRow(0)
        self._show()                 # no signal when row 0 was already selected

    def _selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.shown[r] for r in rows if r < len(self.shown)]

    def _show(self):
        sel = self._selected()
        self.detail.setPlainText(errorlog.report_text(sel) if sel else "")

    def copy(self):
        QApplication.clipboard().setText(errorlog.report_text(self._selected() or self.shown))

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save error report", "nmrmetab_errors.txt", "Text (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(errorlog.report_text(self.shown))

    def open_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(errorlog.log_dir())))

    def clear(self):
        if QMessageBox.question(self, "Error log", "Delete all recorded errors?") == QMessageBox.Yes:
            errorlog.clear()
            self.reload()
