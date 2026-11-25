"""Start screen: choose the kind of data (1H NMR, 2D NMR, GC-MS) or open the results."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .. import __version__
from .common import MODE_COLORS

CARDS = [
    ("1h", "1H NMR  (1D)",
     "Processing → dataset & binning → identification → quantification<br>"
     "<b>Quick batch</b> (one click, default settings or a saved preset) and <b>statistics</b>",
     "Bruker / Varian / JCAMP 1D spectra"),
    ("2d", "2D NMR",
     "HSQC / TOCSY / COSY / HMBC processing, contour plots, peak picking<br>"
     "library matching with automatic axis referencing, <b>statistics</b>",
     "Bruker 2D (ser / 2rr)"),
    ("gcms", "GC-MS  (EI)",
     "Peak detection & deconvolution, retention index, library search<br>"
     "<b>Quick batch</b> over all runs → aligned area table → <b>statistics</b>",
     "netCDF / AIA (.cdf), mzML, mzXML"),
    ("results", "Results & graphs",
     "Every graph produced in this session in one place<br>"
     "scroll through them or view page by page; save any graph (PNG / PDF / SVG / TIFF)",
     "PCA, volcano, boxplots, heatmaps, spectra, chromatograms ..."),
]


class Card(QFrame):
    clicked = Signal(str)

    def __init__(self, key, title, text, formats, parent=None):
        super().__init__(parent)
        self.key = key
        bg, fg = MODE_COLORS[key]
        self.setObjectName("card")
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(f"QFrame#card{{background:{bg};border:1px solid {bg};border-radius:14px;}}"
                           f"QFrame#card:hover{{border:2px solid {fg};}}"
                           f"QLabel{{background:transparent;color:#2E3440;}}")
        self.setMinimumSize(360, 170)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 18)
        t = QLabel(f"<span style='font-size:17pt;font-weight:600;color:{fg}'>{title}</span>")
        d = QLabel(f"<span style='font-size:10pt'>{text}</span>")
        d.setWordWrap(True)
        f = QLabel(f"<span style='font-size:9pt;color:#6B7280'>{formats}</span>")
        lay.addWidget(t)
        lay.addWidget(d, 1)
        lay.addWidget(f)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self.clicked.emit(self.key)
        super().mouseReleaseEvent(ev)


class HomePage(QWidget):
    chosen = Signal(str)          # "1h" | "2d" | "gcms" | "results"

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(40, 30, 40, 30)
        head = QLabel(f"<span style='font-size:22pt;font-weight:600;color:#46566B'>nmrmetab</span>"
                      f"<span style='font-size:11pt;color:#8A94A6'>  {__version__}</span><br>"
                      "<span style='font-size:11pt;color:#5B677A'>What kind of data are you adding?</span>")
        outer.addWidget(head)
        outer.addSpacing(14)
        grid = QGridLayout()
        grid.setSpacing(22)
        self.cards = {}
        for i, (k, t, d, f) in enumerate(CARDS):
            c = Card(k, t, d, f)
            c.clicked.connect(self.chosen.emit)
            self.cards[k] = c
            grid.addWidget(c, i // 2, i % 2)
        outer.addLayout(grid)
        outer.addSpacing(12)
        tip = QLabel("<span style='color:#6B7280'>Tip: you can switch between data types and the results at any "
                     "time with the buttons in the bar at the top. Projects (File → Open project) restore "
                     "samples, settings and results.</span>")
        tip.setWordWrap(True)
        row = QHBoxLayout(); row.addWidget(tip)
        outer.addLayout(row)
        outer.addStretch(1)
