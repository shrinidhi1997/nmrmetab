import numpy as np
import pandas as pd
import pytest

from nmrmetab.core.peaks import pick_peaks
from nmrmetab.core.spectrum import Spectrum1D
from nmrmetab.identify import estimate_offset, fuse, match_hsqc, match_peaks, match_tocsy, profile
from nmrmetab.library import Library, compound_spectrum, mixture_spectrum
from nmrmetab.library.inhouse import compound_from_spectrum, import_peak_table
from nmrmetab.library.model import Cluster, Compound

MIX = {"L-Alanine": 2.0, "L-Lactic acid": 3.0, "Citric acid": 1.0, "Formic acid": 0.5,
       "L-Valine": 1.0, "Succinic acid": 1.5}


def get(lib, name):
    hits = lib.filter(dedupe=True).search(name)
    assert hits, name
    return hits[0]


@pytest.fixture(scope="module")
def mixture(library):
    ppm = np.linspace(10.5, -0.5, 65536)
    comps = [get(library, n) for n in MIX]
    y = mixture_spectrum(ppm, comps, list(MIX.values()), field_mhz=600, linewidth_hz=1.0,
                         noise_sd=0.02, reference_conc=0.5)
    s = Spectrum1D(y, {"sf": 600.0, "sw_hz": 11 * 600.0, "sample_id": "mix"}, "freq", ppm)
    return s, comps


def test_library_loads(library):
    assert len(library) > 1000
    ala = get(library, "alanine")
    assert ala.total_protons == pytest.approx(4)
    assert any(cl.c_ppm for cl in ala.clusters)
    assert library.search("lactate")[0].name.lower().find("lact") >= 0


def test_library_roundtrip(tmp_path, library):
    sub = library.filter(names=["L-Alanine", "Glycine"])
    p = sub.save(tmp_path / "x.json.gz")
    back = Library.load(p)
    assert len(back) == len(sub)
    assert back.compounds[0].clusters[0].ppm == sub.compounds[0].clusters[0].ppm


def test_simulated_area_equals_protons(library):
    ppm = np.linspace(10, -1, 200000)
    c = get(library, "alanine")
    y = compound_spectrum(ppm, c, 600, 1.0)
    area = np.sum(y) * abs(ppm[1] - ppm[0])
    assert area == pytest.approx(c.total_protons, rel=0.03)


def test_peak_matching_finds_mixture(mixture, library):
    s, comps = mixture
    pk = pick_peaks(s, threshold=10, exclude=[(-0.3, 0.3)])
    mm = match_peaks(pk, library.filter(dedupe=True), 600)
    # every component is fully matched ...
    full = set(mm.loc[mm["coverage"] >= 0.99, "compound"])
    assert all(c.name in full for c in comps)
    # ... and multiplet-rich compounds rank near the top (singlets are weak evidence)
    top = set(mm["compound"].head(25))
    rich = [c for c in comps if sum(len(cl.lines) for cl in c.visible_clusters()) >= 3]
    assert sum(c.name in top for c in rich) >= len(rich) - 1
    # a milder singlet penalty lifts singlet compounds
    mild = match_peaks(pk, library.filter(dedupe=True), 600, info_base=0.3)
    formate = [c.name for c in comps if "orm" in c.name][0]
    assert list(mild["compound"]).index(formate) < list(mm["compound"]).index(formate)


def test_profiling_quantifies_mixture(mixture, library):
    s, comps = mixture
    others = [get(library, n) for n in ("Glycine", "L-Leucine", "Acetic acid", "D-Glucose", "Choline")]
    res = profile(s, Library(comps + others), reference={"ppm": 0, "nH": 9, "conc_mM": 0.5})
    t = res.table.set_index("compound")
    for c, conc in zip(comps, MIX.values()):
        assert c.name in t.index, c.name
        assert t.loc[c.name, "conc_mM"] == pytest.approx(conc, rel=0.15), c.name
    # absent compounds are not reported with high confidence
    for o in others:
        if o.name in t.index:
            assert t.loc[o.name, "conc_mM"] < 0.2


def test_offset_estimation(mixture, library):
    s, comps = mixture
    pk = pick_peaks(s, threshold=10, exclude=[(-0.3, 0.3)])
    pk["ppm"] = pk["ppm"] - 0.05
    off = estimate_offset(pk, library, common=list(MIX))
    assert off == pytest.approx(0.05, abs=0.01)


def test_hsqc_matching(library):
    ala = get(library, "alanine")
    lac = get(library, "lactic acid")
    rows = [{"f2_ppm": h + 0.005, "f1_ppm": c + 0.1, "sign": 1}
            for comp in (ala, lac) for h, c, *_ in comp.hsqc_peaks()]
    res = match_hsqc(pd.DataFrame(rows), library.filter(dedupe=True))
    assert {ala.name, lac.name} <= set(res["compound"].head(10))


def test_tocsy_matching(library):
    val = get(library, "valine")
    rows = []
    for i, j in val.tocsy:
        a, b = val.clusters[i].ppm, val.clusters[j].ppm
        rows += [{"f2_ppm": a, "f1_ppm": b}, {"f2_ppm": b, "f1_ppm": a}]
    res = match_tocsy(pd.DataFrame(rows), library.filter(dedupe=True))
    assert val.name in set(res["compound"].head(5))


def test_fuse_levels():
    a = pd.DataFrame({"compound": ["X", "Y"], "confidence": [0.9, 0.3]})
    b = pd.DataFrame({"compound": ["X"], "confidence": [0.8]})
    f = fuse({"match": a, "hsqc": b}).set_index("compound")
    assert f.loc["X", "confidence"] > 0.8 and f.loc["X", "msi_level"] == 2
    assert f.loc["Y", "msi_level"] >= 3


def test_inhouse_standard(mixture):
    s, comps = mixture
    c = compound_from_spectrum(s, "my-alanine", [(1.43, 1.51, 3), (3.73, 3.82, 1)])
    main = [l for l in c.clusters[0].lines if l[1] > 0.05]
    assert c.clusters[0].nH == 3 and len(main) == 2
    assert "in-house" in c.tags


def test_import_peak_table():
    df = pd.DataFrame({"compound_name": ["A", "A", "B"], "ppm": [1.0, 2.0, 3.0], "nH": [3, 2, 1],
                       "multiplicity": ["d", "t", "s"]})
    lib = import_peak_table(df)
    assert len(lib) == 2
    assert len(lib["A"].clusters[0].lines) == 2


def test_shape_method_ranks_mixture(mixture, library):
    from nmrmetab.identify import shape_scores
    s, comps = mixture
    sh = shape_scores(s, library.filter(dedupe=True))
    top = list(sh["compound"].head(30))
    rich = [c for c in comps if sum(len(cl.lines) for cl in c.visible_clusters()) >= 3]
    assert sum(c.name in top for c in rich) >= len(rich) - 1
    assert sh["shape"].between(0, 1).all()


def test_calibrated_fusion_is_default_and_bounded():
    from nmrmetab.identify.consensus import fuse, fusion_model
    assert fusion_model() is not None
    m = pd.DataFrame({"compound": ["X", "Y"], "confidence": [0.9, 0.2]})
    sh = pd.DataFrame({"compound": ["X", "Y"], "confidence": [0.8, 0.1], "coverage": [1, 0], "shape": [0.9, 0.2]})
    f = fuse({"match": m, "shape": sh}).set_index("compound")
    assert 0 <= f.loc["Y", "confidence"] < f.loc["X", "confidence"] <= 1
    g = fuse({"match": m, "shape": sh}, method="noisy_or").set_index("compound")
    assert g.loc["X", "confidence"] > 0.9


def test_identify_runs_three_methods(mixture, library):
    from nmrmetab.identify import identify
    s, comps = mixture
    res = identify(s, library, reference={"ppm": 0, "nH": 9, "conc_mM": 0.5})
    assert {"match", "shape", "profile", "consensus"} <= set(res)
    top = set(res["consensus"]["compound"].head(15))
    assert sum(c.name in top for c in comps) >= 4


def test_labelled_spectrum_and_palettes(mixture, library, tmp_path):
    from nmrmetab import viz
    from nmrmetab.identify import identify
    s, comps = mixture
    res = identify(s, library, methods=("match", "profile"))
    for pal in ("colour-blind safe (Okabe-Ito)", "default"):
        fig = viz.labelled_spectrum(s, res["consensus"].head(6), library, res["profile_result"], palette=pal)
        fig.savefig(tmp_path / "lab.png")
    fig = viz.labelled_spectrum(s, res["consensus"].head(6), library, label_mode="numbers")
    assert fig.axes
    viz.set_group_color("ctrl", "#123456")
    assert viz._colors(["ctrl", "trt"])["ctrl"] == "#123456"
    viz.STYLE["group_colors"].clear()
    with pytest.raises(KeyError):
        viz.set_palette("nope")
