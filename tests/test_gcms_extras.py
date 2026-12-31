"""GC-MS library scope, contaminants / hidden peaks, FAME alignment and stacked plots."""
import numpy as np
import pandas as pd

from nmrmetab import gcms, viz
from nmrmetab.gcms.library import MSEntry, MSLibrary, read_msp
from nmrmetab.gcms.scope import compound_classes, data_type, name_key, parent_name


def _e(name, ions, mw=None, formula="", derivative=""):
    return MSEntry(name=name, mz=np.array([i[0] for i in ions], float),
                   intensity=np.array([i[1] for i in ions], float), mw=mw, formula=formula, derivative=derivative)


def _fame(n):
    m = 14 * n + 46
    return _e(f"Methyl C{n}", [(74, 999), (87, 600), (55, 300), (43, 400), (143, 120), (m - 31, 40), (m, 30)], m)


PHTH = _e("Diisobutyl phthalate", [(149, 999), (57, 150), (41, 120), (223, 80), (205, 40), (104, 60), (76, 40)], 278)
SMALL = _e("Analyte X", [(117, 999), (147, 30), (191, 500), (204, 700), (129, 300), (233, 200), (305, 120)], 320)
OTHER = _e("Analyte Y", [(160, 999), (88, 400), (116, 300), (174, 200), (246, 150), (218, 100)], 261)


def test_parent_names_and_types():
    assert parent_name("Glycine, N,N-bis(trimethylsilyl)-, trimethylsilyl ester") == "Glycine"
    assert parent_name("Alanine (2TMS)") == "Alanine"
    assert name_key("L-Valine, 2TMS") == name_key("valine")
    assert name_key("Hexadecanoic acid, methyl ester") == name_key("hexadecanoate")
    assert data_type(_e("Alanine (2TMS)", [(116, 999)])) == "tms"
    assert data_type(_e("Hexadecanoic acid, methyl ester", [(74, 999)])) == "fame"
    assert data_type(_e("Limonene", [(68, 999)], formula="C10H16")) == "underivatised"
    assert "amino acid" in compound_classes(_e("L-Valine", [(72, 1)]))
    assert "terpenoid" in compound_classes(_e("Limonene", [(68, 1)], formula="C10H16"))


def test_scope_prefer_and_restrict():
    lib = MSLibrary([_e("Alanine (2TMS)", [(116, 999), (73, 500), (147, 100), (190, 50), (218, 10)]),
                     _e("Limonene", [(68, 999), (93, 800), (136, 200), (121, 150), (107, 120)], formula="C10H16")])
    sc = gcms.LibraryScope(data_type="tms", mode="restrict")
    assert gcms.scope_mask(lib, sc).tolist() == [True, False]
    idx = gcms.LibraryIndex(lib, gcms.MatchConfig(min_match=100), scope=sc)
    assert len(idx) == 1
    pref = gcms.LibraryIndex(lib, gcms.MatchConfig(min_match=100), scope=gcms.LibraryScope(data_type="tms"))
    hits = gcms.search_spectrum(lib[1].mz, lib[1].intensity, pref)
    assert not hits.iloc[0]["in_scope"] and hits.iloc[0]["score"] < hits.iloc[0]["match_factor"]


def test_contaminant_rules():
    assert gcms.classify_name("Diisobutyl phthalate") == "plasticiser"
    assert gcms.classify_name("Cyclohexasiloxane, dodecamethyl-") == "bleed"
    assert gcms.classify_name("N-Methyltrifluoroacetamide") == "derivatisation"
    assert gcms.classify_name("L-Alanine") is None
    assert gcms.classify_name("my plastic thing", ["plastic"]) == "user"
    assert gcms.classify_spectrum(PHTH.mz, PHTH.intensity) == "plasticiser"
    assert gcms.classify_spectrum([73, 147, 207, 281, 355], [300, 100, 999, 400, 200]) == "bleed"
    assert gcms.classify_spectrum(SMALL.mz, SMALL.intensity) is None


def _runs():
    runs = []
    for k, shift in enumerate([0, 6, -5]):
        ents = [_fame(10), _fame(12), _fame(14), _fame(16), PHTH, SMALL, OTHER]
        rts = np.array([200, 300, 400, 500, 450, 451.5, 350]) * (1 + shift / 500) + shift
        runs.append(gcms.simulate_run(ents, rts, [2e5] * 4 + [5e6, 6e4, 3e5], sample_id=f"s{k}", seed=k))
    return runs


def test_hidden_peak_recovery_and_removal_with_fame_alignment():
    lib = MSLibrary([PHTH, SMALL, OTHER])
    cc = gcms.ContaminantConfig(action="remove")
    res = gcms.analyse(_runs(), lib, gcms.GCMSConfig(min_snr=8), gcms.MatchConfig(min_match=500),
                       contaminants=cc, alignment="fames")
    for sid, idf in res.identifications.items():
        names = set(idf["name"])
        assert "Analyte X" in names, sid                      # hidden under the phthalate
        assert "Diisobutyl phthalate" not in names
        assert len(res.markers[sid]) == 4
    assert res.contaminants is not None and (res.contaminants["contaminant"] == "plasticiser").any()
    ann = res.aligned.set_index("feature")
    assert ann.loc["Analyte X", "n_samples"] == 3 and ann.loc["Analyte Y", "n_samples"] == 3
    # Fiehn RI from the FAME ladder
    assert abs(res.identifications["s0"].query("name == 'Analyte Y'")["ri"].iloc[0] - 534920) < 3000


def test_without_recovery_small_peak_is_lost():
    lib = MSLibrary([PHTH, SMALL, OTHER])
    res = gcms.analyse(_runs()[:1], lib, gcms.GCMSConfig(min_snr=8), gcms.MatchConfig(min_match=500),
                       contaminants=gcms.ContaminantConfig(recover=False))
    assert "Analyte X" not in set(res.identifications["s0"]["name"])


def test_rt_alignment_warp():
    w = gcms.align_retention_times({"a": {"x": 100, "y": 200}, "b": {"x": 110, "y": 220}, "c": {"x": 95}},
                                   reference="a")
    assert np.isclose(w["b"](165), 150) and np.isclose(w["c"](100), 105) and np.isclose(w["a"](123), 123)


def test_gmd_ri_synonym(tmp_path):
    f = tmp_path / "g.msp"
    f.write_text("Name: Alanine (2TMS)\nSynon: RI: 1100.5\nNum Peaks: 2\n116 999\n73 500\n\n")
    e = read_msp(f)[0]
    assert e.ri == 1100.5 and not e.synonyms


def test_stacked_plots():
    runs = _runs()
    for mode in viz.STACK_MODES:
        fig = viz.stacked_chromatograms(runs, mode=mode, groups=pd.Series({"s0": "a", "s1": "a", "s2": "b"}))
        assert fig.axes
    fig = viz.stacked_chromatograms(runs, mode="facet", ion=74, rt_window=(3, 9))
    assert len([a for a in fig.axes if a.get_visible()]) == 3
