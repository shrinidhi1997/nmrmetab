"""Colour settings dialog (applies to every graph: spectra, bars, volcano,
heatmaps, PCA, labelled spectra)."""
from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QColorDialog, QDialog, QDialogButtonBox, QFormLayout, QGridLayout, QGroupBox,
                               QLabel, QPushButton, QVBoxLayout, QWidget)

from .. import viz
from . import common
from .common import combo

CMAPS = ["RdBu_r", "coolwarm", "bwr", "PiYG", "PRGn", "viridis", "magma", "plasma", "cividis", "Spectral_r",
         "seismic", "YlOrRd", "Blues"]


def apply_style(settings=None):
    """Push viz.STYLE into the pyqtgraph colours and optionally persist it."""
    pal = viz.PALETTES[viz.STYLE["palette"]]
    common.GROUP_COLORS[:] = pal
    common.GROUP_OVERRIDES.clear()
    common.GROUP_OVERRIDES.update(viz.STYLE["group_colors"])
    if settings is not None:
        import json
        settings.setValue("style", json.dumps(viz.STYLE))


def load_style(settings):
    import json
    try:
        st = json.loads(settings.value("style") or "{}")
        if "theme" not in st:  # saved by an older version: adopt the new colourful defaults
            st.pop("palette", None)
        for k, v in st.items():
            if k in viz.STYLE:
                viz.STYLE[k] = v
        if viz.STYLE["palette"] not in viz.PALETTES:
            viz.STYLE["palette"] = "ggplot2 (hue)"
        if viz.STYLE.get("theme") not in viz.THEMES:
            viz.STYLE["theme"] = "ggplot2 (grey panel)"
    except Exception:
        pass
    apply_style()


class ColourButton(QPushButton):
    def __init__(self, color: str | None, auto_text="auto"):
        super().__init__()
        self.color = color
        self.auto_text = auto_text
        self.clicked.connect(self.pick)
        self._paint()

    def _paint(self):
        if self.color:
            self.setText(self.color)
            self.setStyleSheet(f"background:{self.color}; color:{'white' if QColor(self.color).lightness() < 130 else 'black'}")
        else:
            self.setText(self.auto_text)
            self.setStyleSheet("")

    def pick(self):
        c = QColorDialog.getColor(QColor(self.color or "#2a6fdb"), self, "Choose colour")
        if c.isValid():
            self.color = c.name()
            self._paint()

    def contextMenuEvent(self, ev):  # right click -> back to automatic
        self.color = None
        self._paint()


class ColourDialog(QDialog):
    def __init__(self, groups: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Colours for graphs")
        st = viz.STYLE
        lay = QVBoxLayout(self)
        g1 = QGroupBox("Palette and colour maps")
        f = QFormLayout(g1)
        self.palette = combo(list(viz.PALETTES), st["palette"])
        self.preview = QLabel()
        self.palette.currentTextChanged.connect(self._preview)
        self.cmap = combo(CMAPS, st["cmap"])
        self.theme = combo(list(viz.THEMES), st.get("theme", "ggplot2 (grey panel)"))
        f.addRow("graph theme (ggplot2, theme_bw, ...)", self.theme)
        f.addRow("palette (groups, compounds, bars)", self.palette)
        f.addRow("", self.preview)
        f.addRow("heatmap / correlation colour map", self.cmap)
        lay.addWidget(g1)
        g2 = QGroupBox("Specific colours (right-click a button = automatic)")
        f2 = QFormLayout(g2)
        self.up = ColourButton(st.get("up"))
        self.down = ColourButton(st.get("down"))
        self.bar = ColourButton(st.get("bar"))
        self.line = ColourButton(st.get("line"))
        f2.addRow("volcano: increased", self.up)
        f2.addRow("volcano: decreased", self.down)
        f2.addRow("bar charts (VIP, loadings, RF)", self.bar)
        f2.addRow("fit / ROC / threshold lines", self.line)
        lay.addWidget(g2)
        g3 = QGroupBox("Group colours (PCA, PLS-DA, boxplots, spectra, trajectories)")
        grid = QGridLayout(g3)
        self.group_btns = {}
        pal = viz.PALETTES[st["palette"]]
        for i, gname in enumerate(groups[:40]):
            b = ColourButton(st["group_colors"].get(str(gname)), auto_text=f"auto ({pal[i % len(pal)]})")
            self.group_btns[str(gname)] = b
            grid.addWidget(QLabel(str(gname)), i // 2, (i % 2) * 2)
            grid.addWidget(b, i // 2, (i % 2) * 2 + 1)
        if not groups:
            grid.addWidget(QLabel("No groups yet - set a 'group' column in the Samples list."), 0, 0)
        lay.addWidget(g3)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.Reset)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bb.button(QDialogButtonBox.Reset).clicked.connect(self.reset)
        lay.addWidget(bb)
        self._preview()

    def _preview(self):
        name = self.palette.currentText()
        pal = viz.hue_pal(6) if name == "ggplot2 (hue)" else viz.PALETTES[name]
        self.preview.setText("".join(f'<span style="background:{c}">&nbsp;&nbsp;&nbsp;&nbsp;</span>&nbsp;'
                                     for c in pal))

    def reset(self):
        self.palette.setCurrentText("ggplot2 (hue)")
        self.cmap.setCurrentText("RdBu_r")
        for b in [self.up, self.down, self.bar, self.line] + list(self.group_btns.values()):
            b.color = None
            b._paint()

    def apply(self):
        viz.STYLE["palette"] = self.palette.currentText()
        viz.STYLE["cmap"] = self.cmap.currentText()
        viz.STYLE["theme"] = self.theme.currentText()
        viz.STYLE["up"], viz.STYLE["down"] = self.up.color, self.down.color
        viz.STYLE["bar"], viz.STYLE["line"] = self.bar.color, self.line.color
        viz.STYLE["group_colors"] = {g: b.color for g, b in self.group_btns.items() if b.color}
