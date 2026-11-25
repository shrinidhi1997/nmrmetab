"""Results screen: every graph produced in the session, shown at its natural
size (never squeezed) - either all in one scrolling column or page by page."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
                               QScrollArea, QSplitter, QVBoxLayout, QWidget)

from .common import button, combo, results_hub

LAYOUTS = ["Scroll: all graphs", "Page: 1 graph", "Page: 2 graphs", "Page: 4 graphs"]
ZOOMS = ["50 %", "75 %", "100 %", "125 %", "150 %", "fit width"]


class ResultsView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.hub = results_hub()
        self.page = 0
        self.source = combo(["All results"], "All results", "show graphs from one part of the app")
        self.layout_mode = combo(LAYOUTS, LAYOUTS[0], "scroll through every graph, or show them page by page")
        self.zoom = combo(ZOOMS, "100 %")
        self.prev = button("◀ Previous", lambda: self._turn(-1))
        self.next = button("Next ▶", lambda: self._turn(1))
        self.page_lab = QLabel("")
        self.save_all_btn = button("Save all...", self.save_all, "save every listed graph to a folder")
        self.fmt = combo(["png", "pdf", "svg", "tiff"], "png")
        self.clear_btn = button("Clear", self.clear)
        top = QHBoxLayout()
        for w in (QLabel("show"), self.source, QLabel("view"), self.layout_mode, QLabel("zoom"), self.zoom,
                  self.prev, self.page_lab, self.next):
            top.addWidget(w)
        top.addStretch(1)
        for w in (QLabel("format"), self.fmt, self.save_all_btn, self.clear_btn):
            top.addWidget(w)
        self.list = QListWidget()
        self.list.setMinimumWidth(230)
        self.list.currentRowChanged.connect(self._jump)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.body = QWidget()
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setSpacing(18)
        self.scroll.setWidget(self.body)
        self.empty = QLabel("<p style='color:#6B7280;font-size:11pt'>No graphs yet.<br><br>Graphs appear here "
                            "automatically when you run a Quick batch, a statistics analysis, a GC-MS analysis, "
                            "a calibration or a 2D plot.</p>")
        self.empty.setAlignment(Qt.AlignCenter)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.list)
        split.addWidget(self.scroll)
        split.setSizes([250, 1200])
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(split, 1)
        self.cards = []
        self.hub.changed.connect(self.refresh)
        for w in (self.source, self.layout_mode, self.zoom):
            w.currentTextChanged.connect(lambda *_: self._render(reset=True))
        self.refresh()

    # ------------------------------------------------------------- data
    def items(self):
        src = self.source.currentText()
        return [it for it in self.hub.items if src == "All results" or it["source"] == src]

    def per_page(self):
        m = self.layout_mode.currentText()
        return 0 if m.startswith("Scroll") else int(m.split()[1])

    def refresh(self):
        cur = self.source.currentText()
        self.source.blockSignals(True)
        self.source.clear()
        self.source.addItems(["All results"] + self.hub.sources())
        self.source.setCurrentText(cur if cur in ["All results"] + self.hub.sources() else "All results")
        self.source.blockSignals(False)
        self._render()

    # ------------------------------------------------------------- drawing
    def _render(self, reset=False):
        if reset:
            self.page = 0
        items = self.items()
        self.list.blockSignals(True)
        self.list.clear()
        for it in items:
            QListWidgetItem(f"{it['title']}\n   {it['source']} · {it['time']}", self.list)
        self.list.blockSignals(False)
        while self.body_lay.count():
            w = self.body_lay.takeAt(0).widget()
            if w is not None and w is not self.empty:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.cards = []
        n = self.per_page()
        pages = 1 if n == 0 else max(1, -(-len(items) // n))
        self.page = min(self.page, pages - 1)
        show = items if n == 0 else items[self.page * n:(self.page + 1) * n]
        for w in (self.prev, self.next, self.page_lab):
            w.setVisible(n > 0)
        self.page_lab.setText(f"page {self.page + 1} / {pages}")
        self.prev.setEnabled(self.page > 0)
        self.next.setEnabled(self.page < pages - 1)
        if not items:
            self.body_lay.addWidget(self.empty)
            self.empty.show()
            return
        self.empty.hide()
        cols = 2 if n == 4 else 1
        row = None
        for k, it in enumerate(show):
            card = self._card(it, cols)
            self.cards.append((it, card))
            if cols == 1:
                self.body_lay.addWidget(card, 0, Qt.AlignHCenter)
            else:
                if k % 2 == 0:
                    row = QWidget(); QHBoxLayout(row).setContentsMargins(0, 0, 0, 0)
                    self.body_lay.addWidget(row)
                row.layout().addWidget(card, 0, Qt.AlignTop)
        self.body_lay.addStretch(1)

    def _scale(self, pm: QPixmap, cols: int) -> QPixmap:
        z = self.zoom.currentText()
        if z == "fit width":
            w = max(300, (self.scroll.viewport().width() - 60) // cols)
            return pm.scaledToWidth(w, Qt.SmoothTransformation)
        f = float(z.split()[0]) / 100
        return pm if f == 1 else pm.scaled(int(pm.width() * f), int(pm.height() * f), Qt.KeepAspectRatio,
                                           Qt.SmoothTransformation)

    def _card(self, it, cols):
        f = QFrame()
        f.setObjectName("rcard")
        f.setStyleSheet("QFrame#rcard{background:white;border:1px solid #E3E8EF;border-radius:10px;}")
        v = QVBoxLayout(f)
        head = QHBoxLayout()
        head.addWidget(QLabel(f"<b>{it['title']}</b>  <span style='color:#8A94A6'>{it['source']} · "
                              f"{it['time']}</span>"))
        head.addStretch(1)
        head.addWidget(button("Save...", lambda _=False, i=it: self.save_one(i)))
        head.addWidget(button("Remove", lambda _=False, i=it: self.hub.remove(i)))
        v.addLayout(head)
        pm = QPixmap()
        pm.loadFromData(it["png"], "PNG")
        img = QLabel()
        img.setPixmap(self._scale(pm, cols))
        img.setAlignment(Qt.AlignCenter)
        v.addWidget(img)
        return f

    def _turn(self, d):
        self.page += d
        self._render()

    def _jump(self, row):
        if row < 0:
            return
        n = self.per_page()
        if n:
            self.page = row // n
            self._render()
            return
        if row < len(self.cards):
            self.scroll.ensureWidgetVisible(self.cards[row][1], 0, 0)

    # ------------------------------------------------------------- saving
    def _save_fig(self, it, path, dpi=300):
        fig = self.hub.figure(it)
        if fig is not None:
            fig.savefig(path, dpi=dpi)
        else:  # fall back to the screen rendering
            Path(path).with_suffix(".png").write_bytes(it["png"])

    def save_one(self, it):
        name = "".join(c if c.isalnum() or c in "-_ " else "_" for c in it["title"])[:60] or "figure"
        path, _ = QFileDialog.getSaveFileName(self, "Save graph", f"{name}.{self.fmt.currentText()}",
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;TIFF (*.tiff)")
        if path:
            self._save_fig(it, path)

    def save_all(self, folder=None):
        items = self.items()
        if not items:
            return
        d = folder or QFileDialog.getExistingDirectory(self, "Save all graphs to folder")
        if not d:
            return
        for k, it in enumerate(items, 1):
            name = "".join(c if c.isalnum() or c in "-_ " else "_" for c in it["title"])[:50] or "figure"
            self._save_fig(it, Path(d) / f"{k:02d}_{it['source'].split()[0]}_{name}.{self.fmt.currentText()}")
        return d

    def clear(self):
        src = self.source.currentText()
        if QMessageBox.question(self, "Clear results", f"Remove {'all graphs' if src == 'All results' else src} "
                                "from the Results screen?") == QMessageBox.Yes:
            self.hub.clear(None if src == "All results" else src)
