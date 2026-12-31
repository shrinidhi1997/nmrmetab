"""Vendor/open-format conversion, raw-file discovery, drag-and-drop routing,
fast launcher and window icon."""
import subprocess
import sys

import numpy as np
import pytest

from nmrmetab import gcms
from nmrmetab.gcms import convert as cv


def _run():
    e = gcms.MSEntry(name="Alanine, 2TMS", mz=np.array([73.0, 116.0, 147.0]), intensity=np.array([999.0, 800, 200]))
    return gcms.simulate_run([e], [60], [5e5], run_s=120, sample_id="r1")


def test_open_format_roundtrip(tmp_path):
    c = _run()
    src = gcms.write_andi(c, tmp_path / "r1.cdf")
    for fmt in ("mzML", "netCDF (AIA)", "CSV (long)"):
        done, failed = cv.convert([src], tmp_path / "out", fmt)
        assert not failed and done[0].exists()
        back = gcms.read_gcms(done[0])
        assert back.n_scans == c.n_scans
        assert np.allclose(back.tic(), c.tic(), rtol=1e-6)


def test_find_files_and_vendor_detection(tmp_path):
    (tmp_path / "a.raw").write_bytes(b"x")          # Thermo raw (vendor)
    (tmp_path / "b.raw").write_bytes(b"x")
    gcms.write_andi(_run(), tmp_path / "b.cdf")     # exported copy of b -> b listed once
    d = tmp_path / "c.d"; d.mkdir(); (d / "AcqData").mkdir()   # Agilent MassHunter folder
    (tmp_path / "notes.qgd").write_bytes(b"x")      # Shimadzu: not convertible, skipped
    found = {p.name for p in gcms.find_gcms_files(tmp_path)}
    assert found == {"a.raw", "b.cdf", "c.d"}
    assert cv.is_vendor(tmp_path / "a.raw") and cv.is_vendor(d) and not cv.is_vendor(tmp_path / "b.cdf")


def test_vendor_without_msconvert_gives_help(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "find_msconvert", lambda *a, **k: None)
    monkeypatch.setattr(cv, "cache_dir", lambda: tmp_path)
    f = tmp_path / "x.raw"; f.write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="ProteoWizard"):
        cv.to_open_format(f)
    chem = tmp_path / "y.D"; chem.mkdir(); (chem / "DATA.MS").write_bytes(b"x")
    with pytest.raises(ValueError, match="AIA"):      # damaged / unknown layout: clear message, no wrong data
        gcms.read_gcms(chem)


def test_chemstation_folder_is_read_and_checked(tmp_path):
    import struct

    def pack(y):                                       # 14-bit mantissa, 2-bit exponent (base 8)
        e = 0
        while y > 0x3FFF:
            y, e = y // 8, e + 1
        return e << 14 | y
    scans = [(1000, [(73.0, 500), (147.05, 160000)]), (1350, [(55.1, 7)])]
    body, table, pos = b"", [], 0x200
    for ms, pairs in scans:
        packed = [(int(round(m * 20)), pack(y)) for m, y in reversed(pairs)]
        tic = sum((v & 0x3FFF) * 8 ** (v >> 14) for _, v in packed)
        rec = struct.pack(">HIHHHHHH", 14 + 2 * len(pairs), ms, 0, 1, 0, len(pairs), 0, 0)
        rec += b"".join(struct.pack(">HH", *q) for q in packed) + bytes(10)
        table.append(((pos + len(body)) // 2 + 1, ms, tic))
        body += rec
    head = bytearray(0x200)
    head[:4] = b"\x012\x00\x00"
    index = pos + len(body)
    head[0x104:0x108] = struct.pack(">I", index // 2 + 1)
    head[0x116:0x11A] = struct.pack(">I", len(scans))
    d = tmp_path / "run1.D"; d.mkdir()
    (d / "DATA.MS").write_bytes(bytes(head) + body + b"".join(struct.pack(">III", *t) for t in table))
    assert not cv.is_vendor(d) and gcms.find_gcms_files(tmp_path) == [d]
    c = gcms.read_gcms(d)
    assert c.sample_id == "run1" and list(c.rt) == [1.0, 1.35] and list(c.mz[0]) == pytest.approx([73.0, 147.05])
    assert list(c.intensity[0]) == [500, 160000]
    done, failed = cv.convert([d], tmp_path / "out")
    assert not failed and gcms.read_gcms(done[0]).n_scans == 2


def test_launcher_import_is_light():
    code = ("import sys, nmrmetab.gui.launch; "
            "print(int(any(m in sys.modules for m in ('numpy','scipy','pandas','matplotlib'))))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120).stdout.strip()
    assert out == "0"


@pytest.mark.gui
def test_drop_routing_and_icon(tmp_path, qtbot=None):
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from nmrmetab.gui.app import MainWindow
    w = MainWindow()
    assert not w.windowIcon().isNull()
    gcms.write_andi(_run(), tmp_path / "r1.cdf")
    nmr = tmp_path / "s1"; nmr.mkdir(); (nmr / "fid").write_bytes(b"x"); (nmr / "acqus").write_text("x")
    assert w.classify_path(tmp_path / "r1.cdf") == "gcms"
    assert w.classify_path(nmr) == "nmr-folder"
    assert w.classify_path(tmp_path / "p.nmrproj") == "project"
    assert w.classify_path(tmp_path / "t.csv") == "table"
    w.open_paths([str(tmp_path / "r1.cdf")])
    assert w.mode == "gcms" and "r1" in w.gcms.paths
    from nmrmetab.gui.convert_dialog import ConvertDialog
    dlg = ConvertDialog(w, paths=[str(tmp_path / "r1.cdf")])
    assert dlg.files.count() == 1


def test_rawview_matches_chromatogram(tmp_path):
    from nmrmetab.gcms.rawview import RunArrays, chromatogram_labels, spectrum_labels
    c = _run()
    r = RunArrays.from_chromatogram(c)
    assert np.allclose(r.tic(), c.tic(), rtol=1e-5)
    assert np.allclose(r.xic([73.0]), c.eic(73.0), rtol=1e-5)
    assert np.allclose(r.bpc(), c.bpc(), rtol=1e-5)
    k = int(np.argmax(r.tic()))
    m, y = r.spectrum(k)
    assert m.size and np.isclose(r.rt_min[k], 1.0, atol=0.05)
    ma, ya = r.average(k - 2, k + 2, background=(0, 5))
    assert ma.size and (ya > 0).all()
    lab = chromatogram_labels(r.rt_min, r.tic(), 0, 2)
    assert lab.size >= 1 and abs(r.rt_min[lab[0]] - 1.0) < 0.05
    assert m[spectrum_labels(m, y, 0, 500)[0]] == 73.0


def test_light_and_fast_mzml(tmp_path):
    c = _run()
    done, _ = cv.convert([gcms.write_andi(c, tmp_path / "r.cdf")], tmp_path / "o", "mzML")
    from nmrmetab.gcms import io as gio
    fast = gio._read_mzml_fast(done[0])
    assert fast is not None and fast.n_scans == c.n_scans
    assert np.allclose(fast.tic(), c.tic(), rtol=1e-5)
    lt = c.light()
    assert np.allclose(lt.tic(), c.tic(), rtol=1e-5)


@pytest.mark.gui
def test_converter_window_and_viewer(tmp_path):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    import time
    src = gcms.write_andi(_run(), tmp_path / "r1.cdf")
    from nmrmetab.gui.converter_window import ConverterWindow
    w = ConverterWindow(None, paths=[str(src)])
    w.out.setText(str(tmp_path / "out")); w.fmt.setCurrentText("CSV (rt, m/z, intensity)")
    w.editor.kind.setCurrentText("Threshold"); assert w.editor.text().startswith("threshold count")
    w.start()
    t = time.time()
    while w.cancel_b.isEnabled() and time.time() - t < 120:
        app.processEvents(); time.sleep(0.05)
    assert (tmp_path / "out" / "r1.csv").exists(), w.log.toPlainText()
    from nmrmetab.gui.spectrum_viewer import SpectrumViewer
    v = SpectrumViewer(None, paths=[str(src)])
    t = time.time()
    while "r1" not in v.runs and time.time() - t < 60:
        app.processEvents(); time.sleep(0.05)
    assert "r1" in v.runs and v.traces
    v.scan = v.runs["r1"].scan_at(1.0); v.update_spectrum()
    assert v.spec[0].size and v.table.rowCount() > 0
    v.trace.setCurrentText("XIC (m/z)"); v.mzs.setText("73"); v.redraw()
    v.avg.setChecked(True); v.bg.setChecked(True)
    assert v.spec[0].size >= 0
