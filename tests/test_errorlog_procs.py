"""Error log, analysis in a separate process, FAME standard reference."""
import json
import os
import threading
import time

import numpy as np
import pandas as pd
import pytest

from nmrmetab import errorlog, gcms, procs


@pytest.fixture(autouse=True)
def logdir(tmp_path, monkeypatch):
    monkeypatch.setenv("NMRMETAB_LOG_DIR", str(tmp_path / "logs"))
    return tmp_path / "logs"


# ---------------------------------------------------------------- error log
def test_record_names_operation_file_and_source(tmp_path):
    bad = tmp_path / "broken.mzML"
    bad.write_text("this is not xml")
    with pytest.raises(Exception) as e:
        gcms.read_gcms(bad)
    errorlog.record(e.value, operation="opening", item=str(bad))
    r = errorlog.read_records()[0]
    assert r["operation"] == "opening" and r["item"].endswith("broken.mzML")
    assert ".py:" in r["source"] and "Traceback" in r["traceback"]
    assert "broken.mzML" in errorlog.report_text(r)
    errorlog.records_file().open("a").write("{damaged\n")
    assert len(errorlog.read_records()) == 1
    errorlog.clear()
    assert errorlog.read_records() == []


def test_unclean_session_is_reported(logdir):
    d = errorlog.log_dir()
    (d / "session-999999.json").write_text(json.dumps({"pid": 999999, "started": "x", "activity": "GC-MS batch"}))
    errorlog._check_previous_sessions()
    r = errorlog.read_records()[0]
    assert r["level"] == "crash" and r["operation"] == "GC-MS batch"
    assert not (d / "session-999999.json").exists()


def test_watchdog_records_blocking_code():
    dog = errorlog.FreezeWatchdog(limit_s=0.8)
    dog.start()
    time.sleep(2.2)                       # the "window" does not answer
    dog.beat()
    dog.stop()
    fz = errorlog.read_records(level="freeze")
    assert len(fz) == 1 and "test_watchdog_records_blocking_code" in fz[0]["traceback"]


# ---------------------------------------------------------------- processes
def job_ok(a, ctl):
    for i in range(3):
        ctl.progress(i, 3, "step")
    try:
        raise ValueError("bad file")
    except ValueError as exc:
        ctl.failed("f1", exc)
    return a * 2


def job_bad(ctl):
    raise KeyError("missing thing")


def job_long(ctl):
    for i in range(600):
        ctl.progress(i, 600, "")
        time.sleep(0.05)


def job_dies(ctl):
    os._exit(3)


def _run(task, limit=60, cancel_after=None):
    out, t0 = [], time.time()
    while not task.ended and time.time() - t0 < limit:
        out += task.poll()
        if cancel_after and any(m[0] == "progress" for m in out):
            task.cancel()
        time.sleep(0.02)
    return out


def test_process_result_progress_and_failed_item():
    t = procs.start(job_ok, 21, operation="op")
    m = _run(t)
    assert procs.load_result(m[-1][1]) == 42
    f = [x for x in m if x[0] == "failed"][0]
    assert f[1] == "f1" and "job_ok" in f[2]["source"]
    t.cleanup()
    assert not os.path.exists(t.folder)


@pytest.mark.parametrize("fn,kind,text", [(job_bad, "error", "missing thing"), (job_dies, "error", "stopped unexpectedly")])
def test_process_errors_are_reported(fn, kind, text):
    t = procs.start(fn, operation="op")
    m = _run(t)
    assert m[-1][0] == kind and text in m[-1][1]
    assert errorlog.read_records()[0]["operation"] == "op"
    t.cleanup()


def test_process_cancel():
    t = procs.start(job_long)
    assert _run(t, cancel_after=True)[-1][0] == "cancelled"
    t.process.join(10)
    assert not t.process.is_alive()
    t.cleanup()


# ---------------------------------------------------------------- batch job
def _fame_entry(name, n, db=0):
    mw = 14 * n + 46 - 2 * db
    if db:
        ions = {55: 999, 41: 700, 69: 650, 83: 450, 96: 400, 74: 500, 87: 350, mw: 30, mw - 31: 90, mw - 32: 160, mw - 74: 110}
    else:
        ions = {74: 999, 87: 700, 43: 350, 55: 250, 143: 150, mw: 60, mw - 31: 70, mw - 43: 90}
    mz = np.array(sorted(ions), float)
    return gcms.MSEntry(name=name, mz=mz, intensity=np.array([ions[int(m)] for m in mz], float), mw=mw)


def _fame_run(sid, shift=0.0, scale=1.0, seed=0):
    ecl = gcms.FAME37.set_index("lipid")["ecl"]
    use = ["C12:0", "C13:0", "C14:0", "C15:0", "C16:1", "C16:0", "C17:0", "C18:0", "C20:0"]
    ent = [_fame_entry(x, int(x[1:3]), int(x[-1])) for x in use]
    rts = [100 + 60 * (ecl[x] - 12) + shift for x in use]
    return gcms.simulate_run(ent, rts, [2e5 * scale] * len(use), run_s=640, seed=seed, sample_id=sid), use, ent, rts


def test_noise_is_not_reported_as_peaks():
    rng = np.random.default_rng(1)
    c, use, *_ = _fame_run("a")
    # column bleed + random ions at every mass, growing along the run
    mz = [np.arange(40, 601, dtype=float)] * c.n_scans
    base = np.linspace(1, 8, c.n_scans)
    it = []
    for i in range(c.n_scans):
        v = np.abs(rng.normal(0, 60, 561)) * base[i]
        k = c.mz[i].astype(int) - 40
        v[k] += c.intensity[i]
        it.append(v)
    c2 = gcms.Chromatogram(c.rt, mz, it, sample_id="n")
    p = gcms.detect_peaks(c2)
    assert len(use) <= len(p) <= len(use) + 2


def test_molecular_ion_survives_on_broad_noisy_peak():
    e = _fame_entry("x", 16)
    c = gcms.simulate_run([e], [100], [1e5], run_s=200, width_s=4.0, noise=300, seed=3)
    p = max(gcms.detect_peaks(c), key=lambda q: q.height)
    assert {270, 239, 227} <= set(p.mz.astype(int))


def test_fame_mix_reference_transfers_to_other_run(tmp_path):
    a, use, _, rts = _fame_run("std")
    pa = gcms.detect_peaks(a)
    lad = gcms.saturated_ladder(pa)
    assert list(lad["carbon"]) == [12, 13, 14, 15, 16, 17, 18, 20]
    ref = gcms.Reference.load(gcms.Reference.from_fame37(pa).save(tmp_path / "r.json"))
    assert {e["lipid"] for e in ref.entries} == set(use)
    b, *_ = _fame_run("s", shift=1.0, scale=0.3, seed=5)
    _, pb, idb = gcms.analyse_one(b, None, reference=ref)
    named = idb[idb["name"] != "unknown"]
    assert len(named) == len(use) and (named["msi_level"] == 1).all()
    # same spectrum type at a wrong time is not accepted
    far, *_ = _fame_run("f", shift=25.0)
    assert (gcms.analyse_one(far, None, reference=ref)[2]["name"] == "unknown").all()
    (tmp_path / "no.json").write_text("{}")
    with pytest.raises(ValueError):
        gcms.Reference.load(tmp_path / "no.json")


@pytest.mark.parametrize("workers", [1, 2])
def test_batch_job_continues_after_a_bad_file(tmp_path, workers):
    runs = [(f"r{i}", _fame_run(f"r{i}", seed=i)[0]) for i in range(2)]
    bad = tmp_path / "bad.mzML"
    bad.write_text("nothing")
    lib = gcms.MSLibrary([_fame_entry(f"FAME {n}", n) for n in (12, 14, 16, 18, 20)])
    ctl = procs.Control(operation="batch")
    out = gcms.run_batch_job(gcms.BatchJob(runs=[runs[0], ("bad", str(bad)), runs[1]], library=lib, workers=workers), ctl)
    assert list(out.table.index) == ["r0", "r1"] and out.table.shape[1] >= 8
    assert len(out.failures) == 1 and "bad.mzML" in out.failures[0]["item"]
    assert out.hits and all(len(h) == 4 for h in out.hits.values())
    with pytest.raises(RuntimeError, match="none of the 1 runs"):
        gcms.run_batch_job(gcms.BatchJob(runs=[("bad", str(bad))], library=lib))


def test_alkane_names_must_fit_the_retention_ladder():
    pk = gcms.detect_peaks(_fame_run("std")[0])
    ref = gcms.Reference.from_fame37(pk)
    t16 = next(e["rt_s"] for e in ref.entries if e["lipid"] == "C16:0") / 60        # 270 u: about C19
    d = pd.DataFrame({"rt_min": [t16, t16, t16], "name": ["2,3-DIMETHYLBUTANE", "NONADECANE", "INDOLE"],
                      "formula": ["C6H14", "C19H40", "C8H7N"], "msi_level": 3, "alternatives": "", "confidence": 0.7})
    out = gcms.standards.check_alkanes(d, ref)
    assert list(out["name"]) == ["alkane, about C19", "NONADECANE", "INDOLE"]
    assert "DIMETHYLBUTANE" in out["alternatives"][0]


def test_synonyms_and_unknowns_share_one_feature():
    pk = {s: gcms.detect_peaks(_fame_run(s, seed=i)[0])[:1] for i, s in enumerate("abc")}
    ids = {"a": ("Benzyl cyanide", 0.7), "b": ("BENZENEACETONITRILE", 0.9), "c": ("unknown", 0.0)}
    ids = {s: pd.DataFrame({"name": [n], "confidence": [c]}) for s, (n, c) in ids.items()}
    t, ann = gcms.align_samples(pk, ids)
    assert list(t.columns) == ["BENZENEACETONITRILE"] and (t > 0).all().all()
    assert ann["also_named"][0] == "Benzyl cyanide" and ann["mean_confidence"][0] == pytest.approx(0.8)


def test_gap_fill_recovers_small_peak():
    a, *_ = _fame_run("a")
    b, *_ = _fame_run("b", scale=0.02, seed=2)
    res = gcms.analyse([a, b], None, gap_fill=True)
    assert (res.table.loc["b"] > 0).sum() >= 6


# ---------------------------------------------------------------- GUI
pytest.importorskip("PySide6")


def test_gui_batch_runs_outside_the_window(qtbot, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings, QTimer
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "ini"))
    from nmrmetab.gui import tab_gcms
    from nmrmetab.gui.app import MainWindow
    monkeypatch.setattr(gcms.job, "load_gcms_libraries", lambda *a, **k: gcms.MSLibrary([]))
    w = MainWindow()
    qtbot.addWidget(w)
    g = w.gcms
    for i in range(3):
        sid = f"r{i}"
        g.paths[sid] = str(tmp_path / f"{sid}.cdf")
        gcms.write_andi(_fame_run(sid, seed=i)[0], g.paths[sid])
    g.paths["bad"] = str(tmp_path / "bad.mzML")
    (tmp_path / "bad.mzML").write_text("nothing")
    g.files.set_frame(pd.DataFrame({"sample": list(g.paths), "group": "", "peaks": "", "identified": ""}))
    job = g._job
    monkeypatch.setattr(g, "_job", lambda sids, **k: _with(job(sids, **k), library=gcms.MSLibrary([]), workers=1))
    beats, last = [], [time.time()]

    def beat():
        beats.append(time.time() - last[0])
        last[0] = time.time()
    t = QTimer()
    t.timeout.connect(beat)
    t.start(20)
    g.analyse_all()
    assert not g.snr.isEnabled() and not g.stop_btn.isHidden() and g.run_btn.isHidden()
    g.analyse_all()                                   # a second click is ignored
    n = len(g.paths)
    g._add_paths([str(tmp_path / "r9.cdf")])
    assert len(g.paths) == n
    w.go("results"); w.go("gcms")                     # the rest of the window works
    qtbot.waitUntil(lambda: w.busy == 0 and g.runner is None, timeout=120000)
    assert max(beats) < 3
    assert g.snr.isEnabled() and g.stop_btn.isHidden()
    assert g.result[0].shape[0] == 3
    assert "FAILED" in set(g.files.frame["peaks"]) and "could not be analysed" in g.info.text()
    qtbot.waitUntil(lambda: w.new_errors >= 1, timeout=3000)
    w.show_error_log()
    ew = w.error_window
    assert ew.table.rowCount() >= 1 and "bad.mzML" in ew.detail.toPlainText()
    ew.find.setText("no such text")
    assert ew.table.rowCount() == 0
    # standard run -> reference -> stop button
    g.file_view.selectRow(0)
    g.reference_from_run()
    assert g.reference is not None and "C16:0" in g.ref_info.text()
    before = g.result
    g.analyse_all()
    g.stop()
    qtbot.waitUntil(lambda: g.runner is None, timeout=60000)
    assert g.result is before and "stopped" in g.info.text().lower()
    w.close()


def _with(job, **kw):
    for k, v in kw.items():
        setattr(job, k, v)
    return job


def test_log_lines_from_threads_reach_the_log_tab(qtbot, tmp_path):
    import logging

    from PySide6.QtWidgets import QPlainTextEdit

    from nmrmetab.gui.app import QtLogHandler
    e = QPlainTextEdit()
    qtbot.addWidget(e)
    h = QtLogHandler(e)
    lg = logging.getLogger("nmrmetab.test_thread")
    lg.setLevel(logging.INFO)
    lg.addHandler(h)
    th = [threading.Thread(target=lambda: [lg.info("line") for _ in range(50)]) for _ in range(4)]
    [t.start() for t in th]
    [t.join() for t in th]
    qtbot.waitUntil(lambda: e.toPlainText().count("line") == 200, timeout=5000)
    lg.removeHandler(h)
