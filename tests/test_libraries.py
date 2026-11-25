"""Library sources: organisms (KEGG, mocked), panels, solvents, HMDB import,
2D auto-referencing and phase-insensitive 2D picking."""
import zipfile

import numpy as np
import pandas as pd
import pytest

from nmrmetab.core.process2d import pick_peaks_2d
from nmrmetab.core.spectrum import Spectrum2D
from nmrmetab.identify.twod import estimate_offset_2d, match_hsqc
from nmrmetab.library import Library, load_all_libraries
from nmrmetab.library import online
from nmrmetab.library.panels import PANELS, panel_filter


def test_solvent_filter(library):
    all_ = library.filter(solvent=None)
    aq = library.filter()
    assert len(aq) < len(all_)
    assert all(c.aqueous or "in-house" in c.tags for c in aq)
    assert all(c.solvent == "CDCl3" for c in library.filter(solvent="CDCl3"))


def test_experimental_hsqc_present(library):
    n = sum(bool(c.hsqc_exp) for c in library)
    assert n > 300
    ala = library.filter(dedupe=True).search("L-Alanine")[0]
    assert any(abs(h - 1.47) < 0.05 and abs(c - 19) < 1.5 for h, c, *_ in ala.hsqc_peaks())


def test_organism_annotation_offline(monkeypatch, library):
    lib = Library([c for c in library.filter(dedupe=True)][:200])
    keggs = {c.kegg for c in lib if c.kegg}
    pick = set(list(keggs)[:10])
    monkeypatch.setattr(online, "kegg_organism_compounds", lambda org, refresh=False: pick)
    counts = online.annotate_organisms(lib, ["xyz"])
    assert counts["xyz"] >= 1
    sub = lib.filter(organism="xyz", solvent=None)
    assert sub and all("xyz" in c.organisms for c in sub)


def test_panels(library):
    lib = library.filter(dedupe=True)
    for name in ("urine", "serum / plasma", "plant extract"):
        sub = lib.filter(panel=name)
        assert 10 <= len(sub) <= len(PANELS[name]) + 15, name
    names = {c.name for c in panel_filter(list(lib), "urine")}
    assert any("Creatinine" in n for n in names)


def test_hmdb_peaklist_import(tmp_path):
    one_d = "Table of Peaks\nNo. (ppm) (Hz) Height\n1 1.4700 882.0 1.0\n2 1.4580 874.8 1.0\n3 3.7800 2268.0 0.3\n"
    two_d = "1H 13C\n1.47 19.0\n3.78 53.1\n"
    with zipfile.ZipFile(tmp_path / "hmdb.zip", "w") as z:
        z.writestr("HMDB0000161_nmroned_1_1.txt", one_d)
        z.writestr("HMDB0000161_nmrtwod_2_2.txt", two_d)
        z.writestr("HMDB0000999_nmroned_3_3.txt", "1 20.1 100\n2 45.0 80\n3 170.3 50\n")  # 13C -> skipped
    lib = online.import_hmdb_peaklists(tmp_path / "hmdb.zip", {"HMDB0000161": "L-Alanine"})
    assert len(lib) == 1
    c = lib.compounds[0]
    assert c.name == "L-Alanine" and len(c.clusters) == 2 and len(c.hsqc_exp) == 2


def test_import_long_csv(tmp_path):
    pd.DataFrame({"compound_id": ["HMDB1", "HMDB1", "HMDB2"], "compound_name": ["A", "A", None],
                  "nucleus": "1H", "shift_ppm": [1.0, 1.01, 3.0], "intensity": [1, 1, 2]}).to_csv(
        tmp_path / "t.csv", index=False)
    lib = online.import_peak_csv_library(tmp_path / "t.csv", {"HMDB2": "B"})
    assert sorted(c.name for c in lib) == ["A", "B"]


def _hsqc_from(lib, names, dh=0.0, dc=0.0, dispersive=False):
    f2 = np.linspace(10, 0, 1400)
    f1 = np.linspace(160, 0, 700)
    Z = np.random.default_rng(0).normal(0, 0.003, (700, 1400))
    for n in names:
        for h, c, *_ in lib.search(n)[0].hsqc_peaks():
            x = (f2[None, :] - (h - dh)) / 0.012
            line = (1 / (1 + x ** 2)) if not dispersive else (x / (1 + x ** 2))
            Z += line * np.exp(-((f1[:, None] - (c - dc)) / 0.5) ** 2)
    return Spectrum2D(Z, {"experiment": "HSQC", "f1": {}, "f2": {}}, "freq", f1, f2)


def test_offset_2d_and_matching(library):
    lib = library.filter(dedupe=True)
    names = ["L-Alanine", "L-Valine", "L-Lactic acid", "L-Glutamic acid", "Citric acid", "L-Leucine",
             "L-Isoleucine", "Glycine", "L-Threonine", "L-Lysine"]
    s = _hsqc_from(lib, names, dh=0.05, dc=2.5)
    pk = pick_peaks_2d(s, 10)
    dh, dc, _ = estimate_offset_2d(pk, lib)
    assert dh == pytest.approx(0.05, abs=0.012) and dc == pytest.approx(2.5, abs=0.3)
    res = match_hsqc(pk, lib, auto_reference=True)
    top = set(res["compound"].head(20))
    assert sum(lib.search(n)[0].name in top for n in names) >= 7


def test_magnitude_picking_handles_dispersion(library):
    lib = library.filter(dedupe=True)
    s = _hsqc_from(lib, ["L-Alanine"], dispersive=True)
    pk = pick_peaks_2d(s, 10, mode="magnitude")
    h, c = [(h, c) for h, c, *_ in lib.search("L-Alanine")[0].hsqc_peaks() if c < 30][0]
    d = np.hypot((pk.f2_ppm - h) / 0.02, (pk.f1_ppm - c) / 0.5)
    assert d.min() < 1.0  # centred despite dispersive lineshape


def test_load_all_libraries_includes_user(tmp_path, monkeypatch, library):
    from nmrmetab.library import model
    monkeypatch.setattr(model, "user_library_dir", lambda: tmp_path)
    from nmrmetab.library.model import Cluster, Compound
    Library([Compound(id="u1", name="MyCompound", clusters=[Cluster(ppm=2.0, nH=3)], source="user",
                      tags=["in-house"])]).save(tmp_path / "mine.json.gz")
    lib = model.load_all_libraries(organisms=False)
    assert "u1" in {c.id for c in lib} and len(lib) > len(library) - 1
