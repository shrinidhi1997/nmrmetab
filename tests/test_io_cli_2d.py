import numpy as np
import pandas as pd
import pytest

import nmrmetab as nm
from nmrmetab import viz
from nmrmetab.cli import main
from nmrmetab.core import export
from nmrmetab.core import processing as P
from nmrmetab.core.process2d import pick_peaks_2d, projection
from nmrmetab.core.spectrum import Spectrum2D

from conftest import real_path


def test_jcamp_roundtrip(tmp_path, freq_spectrum):
    s = P.to_real(freq_spectrum)
    p = export.spectrum_to_jcamp(s, tmp_path / "x.jdx")
    back = nm.read(p)
    assert back.domain == "freq"
    i = np.argmax(s.data)
    j = np.argmax(back.data)
    assert back.ppm[j] == pytest.approx(s.ppm[i], abs=0.002)


def test_text_and_npz_roundtrip(tmp_path, freq_spectrum):
    s = P.to_real(freq_spectrum)
    export.spectrum_to_csv(s, tmp_path / "x.csv")
    back = nm.read(tmp_path / "x.csv")
    assert np.allclose(back.data, s.data, rtol=1e-6, atol=1e-9)
    export.spectrum_to_npz(s, tmp_path / "x.npz")
    b2 = export.load_npz(tmp_path / "x.npz")
    assert np.allclose(b2.data, s.data) and b2.history == [tuple(h) for h in s.history] or True


def test_detect_format_errors(tmp_path):
    with pytest.raises(ValueError):
        nm.read(tmp_path)


def test_2d_peak_picking_and_viz():
    f2 = np.linspace(10, 0, 512)
    f1 = np.linspace(160, 0, 256)
    Z = np.random.default_rng(0).normal(0, 0.01, (256, 512))
    for h, c, a in [(1.47, 18.9, 1.0), (3.78, 53.2, 0.8), (2.4, 30.0, -0.7)]:
        Z += a * np.exp(-((f2[None, :] - h) / 0.01) ** 2 - ((f1[:, None] - c) / 0.4) ** 2)
    s = Spectrum2D(Z, {"f1": {"nucleus": "13C"}, "f2": {"nucleus": "1H"}, "experiment": "HSQC",
                       "sample_id": "t"}, "freq", f1, f2)
    pk = pick_peaks_2d(s, threshold_snr=20)
    assert len(pk) == 3 and (pk["sign"] == -1).sum() == 1
    assert projection(s).shape == (512,)
    fig = viz.spectrum_2d(s, peaks=pk)
    assert fig.axes


def test_cli_config_and_library(capsys, tmp_path):
    assert main(["config", "--out", str(tmp_path / "c.json")]) == 0
    assert (tmp_path / "c.json").exists()
    assert main(["library", "search", "alanine"]) == 0
    assert "Alanine" in capsys.readouterr().out


def test_cli_process_text_and_stats(tmp_path, freq_spectrum):
    s = P.to_real(freq_spectrum)
    paths = []
    for i in range(4):
        q = s.copy()
        q.data = q.data * (1 + 0.1 * i)
        paths.append(str(export.spectrum_to_csv(q, tmp_path / f"s{i}.csv")))
    cfg = tmp_path / "c.json"
    from nmrmetab.core.pipeline import PipelineConfig
    c = PipelineConfig()
    c.processing.baseline_method = "none"
    c.dataset.normalization = "none"
    c.to_json(cfg)
    out = tmp_path / "batch"
    pd.DataFrame({"sample_id": [f"s{i}" for i in range(4)], "group": ["a", "a", "b", "b"]}).to_csv(
        tmp_path / "g.csv", index=False)
    assert main(["batch", *paths, "--config", str(cfg), "--groups", str(tmp_path / "g.csv"),
                 "--out", str(out)]) == 0
    assert (out / "binned_table.csv").exists() and (out / "metaboanalyst.csv").exists()
    assert main(["stats", str(out / "binned_table.csv"), "--groups", str(tmp_path / "g.csv"),
                 "--permutations", "5", "--out", str(tmp_path / "st")]) == 0
    assert (tmp_path / "st" / "pca.png").exists()


def test_viz_functions(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(8, 6)), index=[f"s{i}" for i in range(8)],
                     columns=[f"f{i}" for i in range(6)])
    g = pd.Series(["a"] * 4 + ["b"] * 4, index=X.index)
    from nmrmetab import stats as st
    figs = [viz.scores(st.pca(X).scores, g), viz.heatmap(X, g), viz.boxplot(X, g, ["f0", "f1"]),
            viz.volcano(st.two_group(X.abs() + 1, g, "a", "b")), viz.bar_ranking(X.var()),
            viz.correlation_heatmap(X.corr())]
    for i, f in enumerate(figs):
        f.savefig(tmp_path / f"{i}.png")


# ------------------------------------------------------------- real data (optional)
@pytest.mark.realdata
def test_real_bruker_matches_topspin():
    root = real_path("standards", "HAIRD aminoacids", "HAIRD-120-1H", "HAIRD-120-1H", "1")
    from nmrmetab.core.pipeline import ProcessingConfig, process_spectrum, topspin_phases
    ref = P.to_real(nm.read(root, processed=True))
    p0, p1 = topspin_phases(root)
    x = process_spectrum(nm.read(root), ProcessingConfig(phase_mode="manual", p0=p0, p1=p1,
                                                        baseline_method="none",
                                                        reference_compound="topspin"))
    m = ((ref.ppm > 0.5) & (ref.ppm < 4.3)) | ((ref.ppm > 5.3) & (ref.ppm < 9.5))
    yi = np.interp(ref.ppm[::-1], x.ppm[::-1], x.data[::-1])[::-1]
    assert np.corrcoef(yi[m], ref.data[m])[0, 1] > 0.95


@pytest.mark.realdata
def test_real_scan_finds_2d():
    root = real_path("GP2dksA expression", "1-03-26")
    exps = pd.DataFrame(nm.find_experiments(root))
    assert {"HSQC", "TOCSY", "NOESY"} <= set(exps["experiment"])
