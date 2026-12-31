"""MS file converter dialog (MSConvert-like): vendor raw files (Thermo .raw,
Agilent/Bruker .d, Sciex .wiff ...) and open formats -> mzML, mzXML,
netCDF (AIA) or CSV. Files can be dropped onto the list."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QPlainTextEdit, QProgressBar, QVBoxLayout)

from ..gcms import convert as cv
from .common import button, check, combo, run_async

FILE_FILTER = ("MS runs (*.raw *.RAW *.wiff *.lcd *.cdf *.CDF *.nc *.mzML *.mzXML *.csv);;"
               "Thermo raw (*.raw *.RAW);;All files (*)")


def load_msconvert_setting():
    p = QSettings("nmrmetab", "nmrmetab").value("msconvert_path", "")
    cv.MSCONVERT_SETTING["path"] = p or None


class ConvertDialog(QDialog):
    def __init__(self, parent=None, paths=None, on_converted=None):
        super().__init__(parent)
        self.setWindowTitle("Convert MS files (vendor raw -> mzML / mzXML / netCDF / CSV)")
        self.resize(760, 560)
        self.setAcceptDrops(True)
        self.on_converted = on_converted
        self.settings = QSettings("nmrmetab", "nmrmetab")
        self.files = QListWidget()
        self.files.setSelectionMode(QListWidget.ExtendedSelection)
        self.fmt = combo(list(cv.FORMATS), self.settings.value("convert_format", "mzML"))
        self.out = QLineEdit(self.settings.value("convert_out", ""))
        self.out.setPlaceholderText("output folder (empty = 'converted' folder next to each input)")
        exe = cv.find_msconvert()
        self.exe = QLineEdit(str(exe) if exe else "")
        self.exe.setPlaceholderText("msconvert.exe not found - install ProteoWizard or browse to it")
        self.centroid = check("Centroid (vendor peak picking; for profile-mode data)", False)
        self.open_after = check("Open the converted runs in the GC-MS tab", on_converted is not None)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)
        self.bar = QProgressBar(); self.bar.hide()
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>Runs</b> (add files / folders, or drop them here). Vendor files need ProteoWizard "
                             "msconvert; open formats are converted by nmrmetab itself."))
        lay.addWidget(self.files, 2)
        lay.addLayout(self._row(button("Add files...", self.add_files), button("Add folder...", self.add_folder),
                                button("Remove selected", self.remove), button("Clear", self.files.clear)))
        lay.addLayout(self._row(QLabel("Output format"), self.fmt, QLabel("Folder"), self.out,
                                button("Browse...", self.browse_out)))
        lay.addLayout(self._row(QLabel("msconvert.exe"), self.exe, button("Browse...", self.browse_exe),
                                button("Get ProteoWizard", self.get_pwiz)))
        lay.addLayout(self._row(self.centroid, self.open_after))
        lay.addWidget(self.bar)
        lay.addWidget(self.log, 1)
        self.go = button("Convert", self.run)
        lay.addLayout(self._row(self.go, button("Close", self.close)))
        if not exe:
            self.log.appendPlainText("msconvert.exe was not found. Vendor raw files (Thermo .raw, Agilent .d ...) "
                                     f"need ProteoWizard (free): {cv.DOWNLOAD_URL}\nOpen formats (.cdf, .mzML, "
                                     ".mzXML, .csv) can be converted without it.")
        for p in paths or []:
            self._add(p)

    @staticmethod
    def _row(*ws):
        h = QHBoxLayout()
        for w in ws:
            h.addWidget(w)
        return h

    # ------------------------------------------------------------------ files
    def _add(self, p):
        p = Path(p)
        items = [p] if (p.is_file() or cv.is_vendor(p) or cv.is_chemstation(p)) else []
        if p.is_dir() and not items:
            from ..gcms.io import find_gcms_files
            items = find_gcms_files(p)
        have = {self.files.item(i).text() for i in range(self.files.count())}
        for f in items:
            if str(f) not in have:
                self.files.addItem(str(f))

    def add_files(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "MS runs", "", FILE_FILTER)
        for f in fs:
            self._add(f)

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with runs (or a .d folder)")
        if d:
            self._add(d)

    def remove(self):
        for it in self.files.selectedItems():
            self.files.takeItem(self.files.row(it))

    def browse_out(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder")
        if d:
            self.out.setText(d)

    def browse_exe(self):
        f, _ = QFileDialog.getOpenFileName(self, "msconvert.exe", "", "msconvert (msconvert.exe);;Programs (*.exe)")
        if f:
            self.exe.setText(f)

    def get_pwiz(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl(cv.DOWNLOAD_URL))

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        for u in ev.mimeData().urls():
            if u.isLocalFile():
                self._add(u.toLocalFile())
        ev.acceptProposedAction()

    # ------------------------------------------------------------------ run
    def run(self):
        paths = [self.files.item(i).text() for i in range(self.files.count())]
        if not paths:
            self.log.appendPlainText("Add some runs first.")
            return
        fmt = self.fmt.currentText()
        exe = self.exe.text().strip() or None
        if exe:
            self.settings.setValue("msconvert_path", exe)
            cv.MSCONVERT_SETTING["path"] = exe
        self.settings.setValue("convert_format", fmt)
        self.settings.setValue("convert_out", self.out.text().strip())
        out = self.out.text().strip()
        centroid = self.centroid.isChecked()
        self.go.setEnabled(False)
        self.bar.show()
        self.bar.setRange(0, len(paths))
        self.log.appendPlainText(f"Converting {len(paths)} run(s) to {fmt} ...")

        def work(progress=None):
            done, failed = [], []
            groups = {}
            for p in paths:
                target = Path(out) if out else Path(p).parent / "converted"
                groups.setdefault(target, []).append(p)
            k = 0
            for target, ps in groups.items():
                def prog(i, n, m, k0=k):
                    if progress:
                        progress(k0 + i, len(paths), m)
                d, f = cv.convert(ps, target, fmt, exe, centroid, progress=prog)
                done += d
                failed += f
                k += len(ps)
            return done, failed

        def finished(res):
            done, failed = res
            self.go.setEnabled(True)
            self.bar.hide()
            for d in done:
                self.log.appendPlainText(f"  wrote {d}")
            for p, e in failed:
                self.log.appendPlainText(f"  FAILED {Path(p).name}: {e}")
            self.log.appendPlainText(f"Done: {len(done)} converted, {len(failed)} failed.")
            if done and self.on_converted and self.open_after.isChecked():
                self.on_converted([str(d) for d in done if Path(d).suffix.lower() in (".cdf", ".mzml", ".mzxml", ".csv")])

        w = run_async(self, work, on_done=finished, progress=True, busy_text="Converting runs...")
        w.signals.progress.connect(lambda i, n, m: (self.bar.setValue(i), self.log.appendPlainText(f"  {m}")
                                                     if m != "done" else None))
