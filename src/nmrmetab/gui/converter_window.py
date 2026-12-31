"""MS File Converter - a separate window modelled on ProteoWizard's MSConvert GUI.

Vendor raw runs (Thermo .raw, Agilent / Bruker .d, Sciex .wiff, Waters .raw)
are converted with ProteoWizard ``msconvert.exe`` running as separate
processes (QProcess), so the application never freezes, even for many large
files. Formats: mzML, mzXML, mz5, mzMLb, MGF, MS1 (msconvert) plus netCDF (AIA)
and CSV (msconvert -> mzML -> nmrmetab, also in a separate process).
The converted files are saved in the folder the user chooses and can then be
opened in the GC-MS tab or the spectrum viewer.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from PySide6.QtCore import QProcess, QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSplitter, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..gcms import convert as cv

MSCONVERT_FORMATS = {"mzML": ("--mzML", ".mzML"), "mzXML": ("--mzXML", ".mzXML"), "mz5": ("--mz5", ".mz5"),
                     "mzMLb": ("--mzMLb", ".mzMLb"), "MGF": ("--mgf", ".mgf"), "MS1": ("--ms1", ".ms1")}
NMRMETAB_FORMATS = {"netCDF / AIA (.cdf)": ("cdf", ".cdf"), "CSV (rt, m/z, intensity)": ("csv", ".csv")}
FILTER_TYPES = ["Peak picking", "Threshold", "Scan time", "m/z window", "MS level", "Zero samples"]
INPUT_FILTER = ("MS runs (*.raw *.RAW *.wiff *.wiff2 *.lcd *.baf *.mzML *.mzXML *.cdf *.CDF *.mgf);;"
                "Thermo raw (*.raw *.RAW);;Sciex (*.wiff *.wiff2);;Open formats (*.mzML *.mzXML *.cdf *.CDF);;"
                "All files (*)")


def cli_command() -> list[str]:
    """Command that runs the nmrmetab command line in a separate process."""
    if getattr(sys, "frozen", False):
        exe = Path(sys.executable).with_name("nmrmetab-cli.exe")
        if exe.exists():
            return [str(exe)]
    return [sys.executable, "-m", "nmrmetab"]


class FilterEditor(QWidget):
    """Builds one msconvert --filter string (same filters as the MSConvert GUI)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.kind = QComboBox(); self.kind.addItems(FILTER_TYPES)
        self.stack = QStackedWidget()
        # peak picking
        self.pp_alg = QComboBox(); self.pp_alg.addItems(["vendor", "cwt"])
        self.pp_lv = QLineEdit("1-")
        # threshold
        self.th_type = QComboBox(); self.th_type.addItems(["count", "absolute", "bpi-relative", "tic-relative",
                                                           "tic-cutoff"])
        self.th_val = QDoubleSpinBox(); self.th_val.setRange(0, 1e12); self.th_val.setDecimals(4)
        self.th_val.setValue(300)
        self.th_or = QComboBox(); self.th_or.addItems(["most-intense", "least-intense"])
        # scan time
        self.t0 = QDoubleSpinBox(); self.t0.setRange(0, 1e6); self.t0.setSuffix(" s")
        self.t1 = QDoubleSpinBox(); self.t1.setRange(0, 1e6); self.t1.setSuffix(" s"); self.t1.setValue(3600)
        # m/z window
        self.m0 = QDoubleSpinBox(); self.m0.setRange(0, 1e5); self.m0.setValue(35)
        self.m1 = QDoubleSpinBox(); self.m1.setRange(0, 1e5); self.m1.setValue(600)
        # ms level / zero samples
        self.lv = QLineEdit("1")
        self.zs = QComboBox(); self.zs.addItems(["removeExtra", "addMissing"])
        pages = [[("algorithm", self.pp_alg), ("MS levels", self.pp_lv)],
                 [("type", self.th_type), ("value", self.th_val), ("keep", self.th_or)],
                 [("start", self.t0), ("end", self.t1)],
                 [("low m/z", self.m0), ("high m/z", self.m1)],
                 [("MS levels", self.lv)],
                 [("mode", self.zs)]]
        for rows in pages:
            w = QWidget(); f = QFormLayout(w); f.setContentsMargins(0, 0, 0, 0)
            for lab, wid in rows:
                f.addRow(lab, wid)
            self.stack.addWidget(w)
        self.kind.currentIndexChanged.connect(self.stack.setCurrentIndex)
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.kind); lay.addWidget(self.stack)
        tip = QLabel("<small>Threshold 'count 300 most-intense' keeps the 300 largest peaks of every scan - for "
                     "unit-resolution GC-MS it shrinks files several-fold and speeds up loading.</small>")
        tip.setWordWrap(True)
        lay.addWidget(tip)

    def text(self) -> str:
        k = self.kind.currentText()
        if k == "Peak picking":
            return f"peakPicking {self.pp_alg.currentText()} msLevel={self.pp_lv.text().strip() or '1-'}"
        if k == "Threshold":
            v = self.th_val.value()
            v = int(v) if self.th_type.currentText() == "count" else v
            return f"threshold {self.th_type.currentText()} {v} {self.th_or.currentText()}"
        if k == "Scan time":
            return f"scanTime [{self.t0.value():g},{self.t1.value():g}]"
        if k == "m/z window":
            return f"mzWindow [{self.m0.value():g},{self.m1.value():g}]"
        if k == "MS level":
            return f"msLevel {self.lv.text().strip() or '1'}"
        return f"zeroSamples {self.zs.currentText()}"


class ConverterWindow(QWidget):
    """Separate top-level window; jobs run as external processes."""

    def __init__(self, parent=None, paths=None, on_open=None, on_view=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("nmrmetab - MS File Converter (vendor raw -> mzML / mzXML / netCDF ...)")
        self.resize(1180, 760)
        self.setAcceptDrops(True)
        self.on_open, self.on_view = on_open, on_view
        self.settings = QSettings("nmrmetab", "nmrmetab")
        self.jobs: list[dict] = []
        self.running: dict = {}      # QProcess -> job
        self.cancelled = False
        self.outputs: list[str] = []
        # ---------------- files
        self.files = QListWidget(); self.files.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.files.setMinimumHeight(150)
        b_add = QPushButton("Add files..."); b_add.clicked.connect(self.add_files)
        b_dir = QPushButton("Add folder..."); b_dir.clicked.connect(self.add_folder)
        b_rem = QPushButton("Remove"); b_rem.clicked.connect(self.remove_files)
        b_clr = QPushButton("Clear"); b_clr.clicked.connect(self.files.clear)
        fbox = QGroupBox("Files (drop runs or folders here)")
        fl = QVBoxLayout(fbox); fl.addWidget(self.files); fl.addLayout(self._row(b_add, b_dir, b_rem, b_clr))
        # ---------------- output + options
        self.out = QLineEdit(self.settings.value("conv_outdir", ""))
        self.out.setPlaceholderText("folder for the converted files (required)")
        b_out = QPushButton("Browse..."); b_out.clicked.connect(self.browse_out)
        self.fmt = QComboBox(); self.fmt.addItems(list(MSCONVERT_FORMATS) + list(NMRMETAB_FORMATS))
        self.fmt.setCurrentText(self.settings.value("conv_format", "mzML"))
        self.prec = QComboBox(); self.prec.addItems(["32-bit", "64-bit"])
        self.prec.setCurrentText(self.settings.value("conv_prec", "32-bit"))
        self.index = QCheckBox("Write index"); self.index.setChecked(True)
        self.zlib = QCheckBox("Use zlib compression"); self.zlib.setChecked(True)
        self.gzip = QCheckBox("Package in gzip")
        self.ignore = QCheckBox("Ignore unknown instrument error"); self.ignore.setChecked(True)
        self.skip = QCheckBox("Skip files already converted"); self.skip.setChecked(True)
        self.parallel = QSpinBox(); self.parallel.setRange(1, 8); self.parallel.setValue(2)
        self.parallel.setToolTip("files converted at the same time (each msconvert uses one core)")
        exe = cv.find_msconvert()
        self.exe = QLineEdit(str(exe) if exe else "")
        self.exe.setPlaceholderText("msconvert.exe (ProteoWizard) not found - Browse or Get ProteoWizard")
        b_exe = QPushButton("Browse..."); b_exe.clicked.connect(self.browse_exe)
        b_pw = QPushButton("Get ProteoWizard"); b_pw.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(cv.DOWNLOAD_URL)))
        obox = QGroupBox("Output and options")
        of = QFormLayout(obox)
        of.addRow("Output directory", self._row(self.out, b_out))
        of.addRow("Output format", self.fmt)
        of.addRow("Binary encoding precision", self.prec)
        of.addRow(self._row(self.index, self.zlib, self.gzip))
        of.addRow(self._row(self.ignore, self.skip))
        of.addRow("Files in parallel", self.parallel)
        of.addRow("msconvert.exe", self._row(self.exe, b_exe, b_pw))
        # ---------------- filters
        self.editor = FilterEditor()
        self.filters = QListWidget()
        for f in self.settings.value("conv_filters", []) or []:
            self.filters.addItem(f)
        b_fadd = QPushButton("Add filter"); b_fadd.clicked.connect(
            lambda: (self.filters.addItem(self.editor.text()), self._preview()))
        b_frem = QPushButton("Remove filter"); b_frem.clicked.connect(self._remove_filter)
        b_fup = QPushButton("Up"); b_fup.clicked.connect(lambda: self._move_filter(-1))
        b_fdn = QPushButton("Down"); b_fdn.clicked.connect(lambda: self._move_filter(1))
        xbox = QGroupBox("Filters (applied in this order; peak picking must be first)")
        xl = QVBoxLayout(xbox); xl.addWidget(self.editor); xl.addLayout(self._row(b_fadd, b_frem, b_fup, b_fdn))
        xl.addWidget(self.filters)
        self.preview = QLineEdit(); self.preview.setReadOnly(True)
        # ---------------- jobs
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["file", "status", "output", "time"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.bar = QProgressBar(); self.bar.setValue(0)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(4000)
        self.start_b = QPushButton("Start"); self.start_b.clicked.connect(self.start)
        self.start_b.setStyleSheet("QPushButton{font-weight:bold;padding:6px 18px}")
        self.cancel_b = QPushButton("Cancel"); self.cancel_b.clicked.connect(self.cancel); self.cancel_b.setEnabled(False)
        self.open_b = QPushButton("Open converted runs in GC-MS tab"); self.open_b.setEnabled(False)
        self.open_b.clicked.connect(lambda: self.on_open and self.on_open(self._openable()))
        self.view_b = QPushButton("View in spectrum viewer"); self.view_b.setEnabled(False)
        self.view_b.clicked.connect(lambda: self.on_view and self.on_view(self._openable()))
        self.folder_b = QPushButton("Open output folder"); self.folder_b.clicked.connect(self.open_folder)
        # ---------------- layout
        left = QWidget(); ll = QVBoxLayout(left); ll.addWidget(fbox, 2); ll.addWidget(obox)
        right = QWidget(); rl = QVBoxLayout(right); rl.addWidget(xbox)
        top = QSplitter(); top.addWidget(left); top.addWidget(right); top.setSizes([680, 480])
        bottom = QWidget(); bl = QVBoxLayout(bottom)
        bl.addWidget(QLabel("Command (first file):")); bl.addWidget(self.preview)
        bl.addLayout(self._row(self.start_b, self.cancel_b, self.bar, self.open_b, self.view_b, self.folder_b))
        sp2 = QSplitter(Qt.Vertical); sp2.addWidget(self.table); sp2.addWidget(self.log); sp2.setSizes([200, 140])
        bl.addWidget(sp2, 1)
        main = QSplitter(Qt.Vertical); main.addWidget(top); main.addWidget(bottom); main.setSizes([400, 360])
        QVBoxLayout(self).addWidget(main)
        for w in (self.fmt, self.prec):
            w.currentTextChanged.connect(self._preview)
        for w in (self.index, self.zlib, self.gzip, self.ignore):
            w.toggled.connect(self._preview)
        self.out.textChanged.connect(self._preview)
        self.filters.model().rowsInserted.connect(self._preview)
        self.filters.model().rowsRemoved.connect(self._preview)
        self.files.model().rowsInserted.connect(self._preview)
        if not exe:
            self._log("msconvert.exe (ProteoWizard) was not found. Vendor raw files need it: install ProteoWizard "
                      f"(free, {cv.DOWNLOAD_URL}) or Browse to msconvert.exe. Open formats (.mzML, .mzXML, .cdf) "
                      "can be converted without it.")
        for p in paths or []:
            self.add_path(p)
        self._preview()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _row(*ws):
        h = QHBoxLayout(); h.setContentsMargins(0, 0, 0, 0)
        for w in ws:
            h.addWidget(w)
        return h

    def _log(self, msg):
        self.log.appendPlainText(msg)

    def _remove_filter(self):
        for it in self.filters.selectedItems():
            self.filters.takeItem(self.filters.row(it))
        self._preview()

    def _move_filter(self, d):
        r = self.filters.currentRow()
        if r < 0 or not (0 <= r + d < self.filters.count()):
            return
        it = self.filters.takeItem(r)
        self.filters.insertItem(r + d, it)
        self.filters.setCurrentRow(r + d)
        self._preview()

    def _filters(self):
        return [self.filters.item(i).text() for i in range(self.filters.count())]

    def add_path(self, p):
        p = Path(p)
        if p.is_dir() and not cv.is_vendor(p) and not cv.is_chemstation(p):
            from ..gcms.io import find_gcms_files
            items = find_gcms_files(p)
        else:
            items = [p]
        have = {self.files.item(i).text() for i in range(self.files.count())}
        for f in items:
            if str(f) not in have:
                self.files.addItem(str(f))
        self._preview()

    def add_files(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "Runs to convert", self.settings.value("conv_indir", ""),
                                             INPUT_FILTER)
        if fs:
            self.settings.setValue("conv_indir", str(Path(fs[0]).parent))
        for f in fs:
            self.add_path(f)

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with runs (searched recursively) or a .d folder",
                                             self.settings.value("conv_indir", ""))
        if d:
            self.settings.setValue("conv_indir", d)
            self.add_path(d)

    def remove_files(self):
        for it in self.files.selectedItems():
            self.files.takeItem(self.files.row(it))

    def browse_out(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder for converted files", self.out.text())
        if d:
            self.out.setText(d)

    def browse_exe(self):
        f, _ = QFileDialog.getOpenFileName(self, "msconvert.exe", "", "msconvert.exe (msconvert.exe);;Programs (*.exe)")
        if f:
            self.exe.setText(f)

    def open_folder(self):
        if self.out.text().strip():
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.out.text().strip()))

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        for u in ev.mimeData().urls():
            if u.isLocalFile():
                self.add_path(u.toLocalFile())
        ev.acceptProposedAction()

    # ------------------------------------------------------------------ commands
    def _msconvert_args(self, src: Path, out_dir: Path, fmt_flag: str, ext: str) -> list[str]:
        args = [str(src), fmt_flag, "-o", str(out_dir), "--outfile", src.stem + ext]
        args.append("--32" if self.prec.currentText().startswith("32") else "--64")
        if self.zlib.isChecked() and fmt_flag in ("--mzML", "--mzXML"):
            args.append("-z")
        if self.gzip.isChecked():
            args.append("-g")
        if not self.index.isChecked():
            args.append("--noindex")
        if self.ignore.isChecked():
            args.append("--ignoreUnknownInstrumentError")
        for f in self._filters():
            args += ["--filter", f]
        return args

    def _preview(self, *_):
        if self.files.count() == 0:
            self.preview.setText("(add files)")
            return
        src = Path(self.files.item(0).text())
        out = Path(self.out.text().strip() or ".")
        fmt = self.fmt.currentText()
        flag, ext = MSCONVERT_FORMATS.get(fmt, ("--mzML", ".mzML"))
        cmd = ["msconvert"] + self._msconvert_args(src, out, flag, ext)
        if fmt in NMRMETAB_FORMATS:
            cmd += ["&&", "nmrmetab gcms convert", "--to", NMRMETAB_FORMATS[fmt][0]]
        self.preview.setText(" ".join(f'"{c}"' if " " in c else c for c in cmd))

    # ------------------------------------------------------------------ run
    def start(self):
        paths = [Path(self.files.item(i).text()) for i in range(self.files.count())]
        out = self.out.text().strip()
        if not paths:
            QMessageBox.information(self, "Converter", "Add some runs first.")
            return
        if not out:
            QMessageBox.information(self, "Converter", "Choose an output directory for the converted files.")
            return
        out_dir = Path(out)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, "Converter", f"Cannot create {out_dir}: {exc}")
            return
        fmt = self.fmt.currentText()
        need_ms = any(cv.is_vendor(p) for p in paths) or fmt in ("mz5", "mzMLb", "MGF", "MS1", "mzXML")
        exe = self.exe.text().strip()
        if need_ms and not (exe and Path(exe).is_file()):
            QMessageBox.warning(self, "Converter", "These files need ProteoWizard msconvert.exe - install "
                                f"ProteoWizard ({cv.DOWNLOAD_URL}) or Browse to msconvert.exe.")
            return
        for k, v in (("conv_outdir", out), ("conv_format", fmt), ("conv_prec", self.prec.currentText()),
                     ("conv_filters", self._filters()), ("msconvert_path", exe)):
            self.settings.setValue(k, v)
        if exe:
            cv.MSCONVERT_SETTING["path"] = exe
        self.jobs, self.outputs, self.cancelled = [], [], False
        self.table.setRowCount(0)
        for p in paths:
            ext = MSCONVERT_FORMATS[fmt][1] if fmt in MSCONVERT_FORMATS else NMRMETAB_FORMATS[fmt][1]
            target = out_dir / (p.stem + ext)
            job = {"src": p, "target": target, "fmt": fmt, "row": self.table.rowCount(), "t0": None,
                   "stage": 0}
            self.table.insertRow(job["row"])
            for c, txt in enumerate([p.name, "queued", str(target), ""]):
                self.table.setItem(job["row"], c, QTableWidgetItem(txt))
            if self.skip.isChecked() and target.exists() and target.stat().st_size > 0:
                self._status(job, "skipped (exists)")
                self.outputs.append(str(target))
                job["done"] = True
            self.jobs.append(job)
        self.bar.setRange(0, len(self.jobs)); self.bar.setValue(sum(1 for j in self.jobs if j.get("done")))
        self.start_b.setEnabled(False); self.cancel_b.setEnabled(True)
        self.open_b.setEnabled(False); self.view_b.setEnabled(False)
        self._log(f"Converting {len(paths)} file(s) to {fmt} into {out_dir} ...")
        self._pump()

    def _status(self, job, text, color=None):
        it = self.table.item(job["row"], 1)
        it.setText(text)
        if color:
            it.setForeground(Qt.GlobalColor.darkGreen if color == "ok" else Qt.GlobalColor.red)

    def _pump(self):
        if self.cancelled:
            return
        while len(self.running) < self.parallel.value():
            job = next((j for j in self.jobs if not j.get("done") and not j.get("started")), None)
            if job is None:
                break
            job["started"] = True
            job["t0"] = time.time()
            self._launch(job)
        if not self.running and all(j.get("done") for j in self.jobs):
            self._finished()

    def _launch(self, job):
        src, fmt = job["src"], job["fmt"]
        out_dir = job["target"].parent
        if fmt in MSCONVERT_FORMATS:
            flag, ext = MSCONVERT_FORMATS[fmt]
            if not cv.is_vendor(src) and fmt == "mzML" and not self._filters() and src.suffix.lower() != ".mzml":
                self._run(job, cli_command(), ["gcms", "convert", str(src), "--to", "mzML", "--out", str(out_dir)],
                          "converting (nmrmetab)")
            elif cv.is_chemstation(src) and job["stage"] == 0:      # msconvert cannot read DATA.MS
                tmp = out_dir / "_nmrmetab_tmp"
                tmp.mkdir(exist_ok=True)
                job["tmp"] = tmp / (src.stem + ".mzML")
                self._run(job, cli_command(), ["gcms", "convert", str(src), "--to", "mzML", "--out", str(tmp)],
                          "step 1/2 nmrmetab -> mzML")
            else:
                self._run(job, [self.exe.text().strip()], self._msconvert_args(job.get("tmp") or src, out_dir, flag, ext),
                          "converting (msconvert)")
        else:   # netCDF / CSV: vendor -> temporary mzML (msconvert) -> nmrmetab
            if cv.is_vendor(src) and job["stage"] == 0:
                tmp = out_dir / "_nmrmetab_tmp"
                tmp.mkdir(exist_ok=True)
                job["tmp"] = tmp / (src.stem + ".mzML")
                self._run(job, [self.exe.text().strip()], self._msconvert_args(src, tmp, "--mzML", ".mzML"),
                          "step 1/2 msconvert -> mzML")
            else:
                inp = job.get("tmp") or src
                job["stage"] = 2
                self._run(job, cli_command(), ["gcms", "convert", str(inp), "--to", NMRMETAB_FORMATS[fmt][0],
                                               "--out", str(out_dir)],
                          "step 2/2 nmrmetab" if job.get("tmp") else "converting (nmrmetab)")

    def _run(self, job, program: list[str], args: list[str], label: str):
        pr = QProcess(self)
        pr.setProcessChannelMode(QProcess.MergedChannels)
        pr.readyReadStandardOutput.connect(lambda pr=pr: self._read(pr))
        pr.finished.connect(lambda code, st, pr=pr: self._done(pr, code))
        pr.errorOccurred.connect(lambda e, pr=pr: self._error(pr, e))
        self.running[pr] = job
        self._status(job, label)
        self._log(f"> {Path(program[0]).name} {' '.join(program[1:] + args)}")
        pr.start(program[0], program[1:] + args)

    def _read(self, pr):
        job = self.running.get(pr)
        txt = bytes(pr.readAllStandardOutput()).decode(errors="replace")
        for line in txt.splitlines():
            line = line.strip()
            if line and job is not None:
                if "%" in line or "writing" in line.lower() or "processing" in line.lower():
                    self.table.item(job["row"], 1).setText(line[-60:])
                self._log(f"  [{job['src'].name}] {line}")

    def _error(self, pr, err):
        job = self.running.get(pr)
        if job is not None and err == QProcess.FailedToStart:
            self._log(f"  [{job['src'].name}] could not start the converter program")
            self._done(pr, -1)

    def _done(self, pr, code):
        job = self.running.pop(pr, None)
        pr.deleteLater()
        if job is None:
            return
        if self.cancelled:
            self._status(job, "cancelled", "bad")
            job["done"] = True
        elif code == 0 and job.get("tmp") and job["stage"] == 0:
            job["stage"] = 1
            self._launch(job)            # second step, same slot
            self.running_check()
            return
        else:
            ok = code == 0 and job["target"].exists()
            if job.get("tmp"):
                try:
                    job["tmp"].unlink(missing_ok=True)
                    job["tmp"].parent.rmdir()
                except OSError:
                    pass
            dt = time.time() - (job["t0"] or time.time())
            self.table.item(job["row"], 3).setText(f"{dt:.0f} s")
            if ok:
                self._status(job, "done", "ok")
                self.outputs.append(str(job["target"]))
            else:
                self._status(job, f"failed (exit {code})", "bad")
            job["done"] = True
        self.bar.setValue(sum(1 for j in self.jobs if j.get("done")))
        QTimer.singleShot(0, self._pump)

    def running_check(self):
        self.bar.setValue(sum(1 for j in self.jobs if j.get("done")))

    def cancel(self):
        self.cancelled = True
        for pr in list(self.running):
            pr.kill()
        for j in self.jobs:
            if not j.get("done") and not j.get("started"):
                j["done"] = True
                self._status(j, "cancelled", "bad")
        self._log("Cancelled.")
        self._finished()

    def _finished(self):
        self.start_b.setEnabled(True); self.cancel_b.setEnabled(False)
        n_ok = len(self.outputs)
        n_bad = sum(1 for j in self.jobs if j.get("done")) - n_ok
        self._log(f"Finished: {n_ok} converted, {max(n_bad, 0)} failed / cancelled. Files are in {self.out.text()}.")
        has = bool(self._openable())
        self.open_b.setEnabled(has and self.on_open is not None)
        self.view_b.setEnabled(has and self.on_view is not None)

    def _openable(self):
        return [o for o in self.outputs if Path(o).suffix.lower() in (".mzml", ".mzxml", ".cdf", ".csv")]

    def closeEvent(self, ev):
        if self.running:
            if QMessageBox.question(self, "Converter", "Conversions are running. Stop them and close?") != \
                    QMessageBox.Yes:
                ev.ignore()
                return
            self.cancel()
        super().closeEvent(ev)
