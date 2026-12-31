"""Published data: repository download, MSP annotations, pure-spectrum and GISSMO library entries, TSP scale."""
import http.client
import io
import zipfile

import numpy as np
import pytest

from nmrmetab import repository as R
from nmrmetab.core.spectrum import Spectrum1D
from nmrmetab.gcms import library as L
from nmrmetab.library import inhouse, load_default_library, mixture_spectrum
from nmrmetab.library.online import parse_gissmo


def test_references_and_unsafe_names(tmp_path):
    assert R.parse_ref("https://www.ebi.ac.uk/metabolights/MTBLS42") == ("metabolights", "MTBLS42")
    assert R.parse_ref("https://zenodo.org/records/123") == R.parse_ref("zenodo:123") == ("zenodo", "123")
    with pytest.raises(ValueError):
        R.parse_ref("something")
    assert R._safe(tmp_path, "FILES/a b.raw") == tmp_path / "FILES" / "a b.raw"
    for bad in ("../x", "a/../../x", "/etc/x", "C:/x", "a//b", ""):
        with pytest.raises(ValueError):
            R._safe(tmp_path, bad)
    with zipfile.ZipFile(tmp_path / "z.zip", "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        R.unzip(tmp_path / "z.zip")
    assert not (tmp_path.parent / "evil.txt").exists()


class _Reply(io.BytesIO):
    def __init__(self, data, status, total, drop=None):
        super().__init__(data)
        self.status, self.headers, self.drop = status, {"Content-Length": str(total)}, drop

    def read(self, n=-1):
        if self.drop is not None and self.tell() >= self.drop:
            raise http.client.IncompleteRead(b"")
        return super().read(n)


def test_download_resumes_after_a_dropped_connection_and_checks_md5(tmp_path, monkeypatch):
    import hashlib
    data, calls = bytes(range(256)) * 2048, []

    def fake(url, headers=None, timeout=60):
        start = int((headers or {}).get("Range", "bytes=0-").split("=")[1][:-1])
        calls.append(start)
        rest = data[start:]
        return _Reply(rest, 206 if start else 200, len(rest), drop=None if start else 1 << 17)

    monkeypatch.setattr(R, "_open", fake)
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    ds = R.Dataset("zenodo:1", "t", "cc-by-4.0", files=[R.RemoteFile("a.bin", "https://x/a", len(data),
                                                                     hashlib.md5(data).hexdigest())])
    res = R.download(ds, tmp_path)
    assert not res["failed"] and res["files"][0].read_bytes() == data and calls == [0, 1 << 17]
    assert "cc-by-4.0" in (tmp_path / R.MANIFEST).read_text(encoding="utf-8-sig")
    ds.files[0].md5, ds.files[0].name = "0" * 32, "b.bin"
    assert "checksum" in R.download(ds, tmp_path)["failed"]["b.bin"]


def test_msp_annotations_are_not_peaks(tmp_path):
    p = tmp_path / "a.msp"
    p.write_text("NAME: Alanine_2TMS\nRETENTIONINDEX: 1100.5\nNum Peaks: 3\n73.04\t100\n"
                 '116.08\t999\t"Theoretical m/z 116.0890, Mass diff 0 (0 ppm), Formula C5H14NSi"\n147.06\t50\n')
    e = L.tidy_recetox(L.read_msp(p))[0]
    assert list(e.mz) == [73.04, 116.08, 147.06] and list(e.intensity) == [100, 999, 50]
    assert e.name == "Alanine (2 TMS)" and e.derivative == "2 TMS" and e.ri == 1100.5
    assert L._peak_numbers("55 10; 56 20; 57 5;") == [55, 10, 56, 20, 57, 5]


def test_compound_from_a_whole_pure_spectrum():
    lib = load_default_library()
    ala = lib.search("L-Alanine")[0]
    ppm = np.linspace(10, -0.5, 65536)
    y = mixture_spectrum(ppm, [ala], [1.0], 600, 1.0, noise_sd=0.0, reference_conc=0.0, seed=0)
    c = inhouse.compound_from_pure_spectrum(Spectrum1D(y, {"sf": 600.0, "sw_hz": 6300.0}, "freq", ppm), "Alanine", 4)
    assert [round(k.ppm, 1) for k in c.clusters] == [3.8, 1.5]
    assert [k.nH for k in c.clusters] == pytest.approx([1, 3], abs=0.25) and [k.mult for k in c.clusters] == ["q", "d"]


def test_gissmo_entry():
    xml = ("<spin_simulation><name>L-alanine</name><ID>bmse000028</ID><InChI>InChI=1S/C3H7NO2/x</InChI><coupling_matrix>"
           "<index>1</index><chemical_shifts_ppm>" + "".join(
               f'<cs index="{i}" ppm="{p}"/>' for i, p in enumerate((1.466, 1.466, 1.466, 3.767))) +
           "</chemical_shifts_ppm></coupling_matrix></spin_simulation>")
    peaks = "ppm,amplitude\n1.460,1\n1.472,1\n3.749,.12\n3.761,.37\n3.773,.37\n3.785,.12\n"
    c = parse_gissmo(xml, peaks, load_default_library())
    assert c.name == "L-Alanine" and c.kegg == "C00041" and [(k.nH, k.mult) for k in c.clusters] == [(1, "q"), (3, "d")]
    assert c.clusters[1].c_ppm == pytest.approx(18.8, abs=0.1)


@pytest.mark.parametrize("shift", [0.0, 0.017])
def test_tsp_scale_is_corrected_for_identification(shift):
    from nmrmetab.core.peaks import pick_peaks
    from nmrmetab.identify import scale_offset
    lib = load_default_library()
    comps = [lib.search(n)[0] for n in ("L-Alanine", "L-Valine", "Glycine", "L-Threonine", "L-Isoleucine", "L-Methionine",
                                        "Creatine", "Succinic acid", "L-Phenylalanine", "L-Lactic acid")]
    ppm = np.linspace(10, -0.5, 65536)
    y = mixture_spectrum(ppm, comps, [1.0] * len(comps), 600, 1.0, noise_sd=0.002, reference_conc=0.5, seed=1)
    s = Spectrum1D(y, {"sf": 600.0, "sw_hz": 6300.0}, "freq", ppm + shift)
    off, evidence = scale_offset(pick_peaks(s, threshold=8), lib.filter(dedupe=True), 600)
    if shift:
        assert off == pytest.approx(-shift, abs=0.002) and evidence > 3.5
    else:
        assert evidence <= 3.5


def test_gissmo_entry_of_another_ph_is_not_used(tmp_path):
    from nmrmetab.library.online import _same_conditions, build_gissmo
    lib = load_default_library()
    ala = next(c for c in lib if c.id == "bmse000028")
    xml = ("<spin_simulation><name>x</name><ID>bmse000028</ID><InChI></InChI><coupling_matrix><chemical_shifts_ppm>"
           '<cs index="1" ppm="{a}"/><cs index="2" ppm="{a}"/><cs index="3" ppm="{a}"/><cs index="4" ppm="{b}"/>'
           "</chemical_shifts_ppm></coupling_matrix></spin_simulation>")
    for a, b, used in ((1.466, 3.767, 1), (1.20, 3.30, 0)):
        (tmp_path / "bmse000028_simulation_1.xml").write_text(xml.format(a=a, b=b), encoding="utf8")
        (tmp_path / "bmse000028_simulation_1.600.csv").write_text(
            f"ppm,amplitude\n{a - .006},1\n{a + .006},1\n{b - .006},.3\n{b + .006},.3\n", encoding="utf8")
        out = build_gissmo(tmp_path, lib)
        assert len(out) == used
    assert _same_conditions(ala, ala)


def test_replacing_a_compound_keeps_its_place():
    import copy
    lib = load_default_library().merge([])
    old = lib.compounds[5]
    new = copy.deepcopy(old)
    lib.add(new)
    assert lib.compounds[5] is new and lib[old.id] is new and len({c.id for c in lib}) == len(lib)


def test_slim_gissmo_keeps_the_spin_system():
    from nmrmetab.library.online import slim_gissmo
    big = "<spectrum>" + "1 " * 150_000 + "</spectrum>"
    xml = f'<s><ID>b</ID><coupling_matrix><cs index="1" ppm="1.5"/>{big}</coupling_matrix></s>'
    assert "spectrum" not in slim_gissmo(xml) and 'ppm="1.5"' in slim_gissmo(xml)
    with pytest.raises(ValueError):
        slim_gissmo('<!DOCTYPE a [<!ENTITY x "y">]><a/>')


def test_download_job_reports_and_stops(tmp_path, monkeypatch):
    from nmrmetab.procs import Cancelled, Control
    monkeypatch.setattr(R, "_open", lambda url, headers=None, timeout=60: _Reply(b"x" * 1000, 200, 1000))
    ds = R.Dataset("zenodo:1", files=[R.RemoteFile("a.bin", "https://x/a", 1000), R.RemoteFile("b.bin", "https://x/b", 1000)])
    res = R.download_job(ds, ["a.bin"], tmp_path, Control())
    assert [p.split("zenodo_1")[1][1:] for p in res["files"]] == ["a.bin"] and not res["failed"]

    class Stopped(Control):
        def cancelled(self):
            return True
    with pytest.raises(Cancelled):
        R.download_job(ds, ["b.bin"], tmp_path, Stopped())
    assert not (tmp_path / "zenodo_1" / "b.bin").exists()


@pytest.mark.gui
def test_dataset_window_selects_and_downloads(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QMainWindow

    from nmrmetab.gui import repo_window as W
    app = QApplication.instance() or QApplication([])

    class Main(QMainWindow):
        def set_busy(self, *a, **k): pass
        def show_progress(self, *a): pass
    started = {}

    class Runner:
        def __init__(self, parent, fn, ds, names, out, **kw):
            started.update(names=names, out=out, **kw)
    monkeypatch.setattr(W, "ProcessRunner", Runner)
    main = Main()
    w = W.RepositoryWindow(main)
    w._described(R.Dataset("MTBLS1", "<b>title</b>", "CC0", files=[
        R.RemoteFile("FILES/a.mzML", "https://x/a", 2_000_000), R.RemoteFile("FILES/b.raw", "https://x/b", 1), R.RemoteFile("s.txt", "https://x/s", 1)]))
    w.match.setText("*.mzml s.*")
    assert [f.name for f in w.chosen()] == ["FILES/a.mzML", "s.txt"] and "2 of 3" in w.sum.text() and w.get_b.isEnabled()
    w.out.setText(str(tmp_path))
    monkeypatch.setattr(w.settings, "setValue", lambda *a: None)
    w.download()
    assert started["names"] == ["FILES/a.mzML", "s.txt"] and not w.get_b.isEnabled() and w.stop_b.isEnabled()
    started["on_done"]({"files": ["a", "b"], "failed": {}})
    started["on_end"]("done")
    assert "2 files saved" in w.sum.text() and w.get_b.isEnabled()
    w.close()
    main.close()
    app.processEvents()


def test_racemate_and_enantiomer_are_one_compound_for_nmr():
    from nmrmetab.library.model import Compound
    k = [Compound(id=str(i), name="x", inchi=x).group_key for i, x in enumerate((
        "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)", "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1",
        "InChI=1S/C4H9NO3/c1-2(6)3(5)4(7)8/h2-3,6H,5H2,1H3,(H,7,8)/t2-,3+/m1/s1",
        "InChI=1S/C4H9NO3/c1-2(6)3(5)4(7)8/h2-3,6H,5H2,1H3,(H,7,8)/t2-,3-/m0/s1"))]
    assert k[0] == k[1] and k[2] != k[3]            # threonine / allothreonine stay apart
