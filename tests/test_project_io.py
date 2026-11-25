"""Safe project file format (zip + JSON + NumPy, no pickle)."""
import json
import pickle
import zipfile

import numpy as np
import pandas as pd
import pytest

from nmrmetab.core.dataset import Dataset
from nmrmetab.core.pipeline import PipelineConfig
from nmrmetab.core.project_io import LegacyProjectError, load_project, save_project
from nmrmetab.core.spectrum import Spectrum1D


def _payload():
    ppm = np.linspace(10, -1, 64)
    s = Spectrum1D(data=np.exp(1j * ppm), params={"sample_id": "a", "sf": 600.13}, domain="freq", ppm=ppm,
                   history=[("phase", {"p0": 12.5})])
    meta = pd.DataFrame({"group": pd.Categorical(["c", "t"]), "time": [0.0, np.nan]}, index=["a", "b"])
    ds = Dataset(X=np.vstack([s.data.real, s.data.real * 2]), ppm=ppm, meta=meta, spectra=[s])
    mi = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=["sample", "rep"])
    table = pd.DataFrame({"alanine": [1.5, 2.5], "note": ["x", None], "flag": [True, False],
                          "n": pd.array([1, None], dtype="Int64")}, index=mi)
    return {"config": PipelineConfig(), "processed": {"a": s}, "dataset": ds, "tables": {"conc": table},
            "pairs": {("a", 1): 3, 2: complex(1, 2)}, "series": pd.Series([1, 2], index=["x", "y"], name="v"),
            "exclusions": [[-0.5, 0.5]], "current": "a", "nothing": None}


def test_roundtrip_is_exact(tmp_path):
    p = tmp_path / "x.nmrproj"
    data = _payload()
    assert save_project(data, p) == []
    back = load_project(p)
    s, s2 = data["processed"]["a"], back["processed"]["a"]
    assert type(s2) is Spectrum1D and np.array_equal(s.data, s2.data) and s2.history == s.history
    assert s2.params == s.params and s2.sample_id == "a"
    assert np.array_equal(back["dataset"].X, data["dataset"].X)
    pd.testing.assert_frame_equal(back["dataset"].meta, data["dataset"].meta)
    assert back["dataset"].spectra[0].sample_id == "a"
    pd.testing.assert_frame_equal(back["tables"]["conc"], data["tables"]["conc"])
    pd.testing.assert_series_equal(back["series"], data["series"])
    assert back["pairs"] == data["pairs"] and back["config"] == data["config"]
    assert back["exclusions"] == [[-0.5, 0.5]] and back["nothing"] is None


def test_file_is_plain_zip_without_pickle(tmp_path):
    p = tmp_path / "x.nmrproj"
    save_project(_payload(), p)
    with zipfile.ZipFile(p) as z:
        assert sorted(z.namelist()) == ["arrays.npz", "project.json"]
        assert json.loads(z.read("project.json"))["format"] == "nmrmetab-project"


def test_foreign_classes_are_refused(tmp_path):
    """A crafted project naming e.g. os.system must not be loaded."""
    p = tmp_path / "evil.nmrproj"
    doc = {"format": "nmrmetab-project", "version": 1,
           "data": {"__obj__": "subprocess:Popen", "fields": {"args": "calc.exe"}}}
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("project.json", json.dumps(doc))
        z.writestr("arrays.npz", b"")
    with pytest.raises(ValueError, match="outside nmrmetab"):
        load_project(p)


def test_unknown_objects_are_reported_not_pickled(tmp_path):
    class Foreign:
        pass
    skipped = save_project({"x": Foreign(), "y": 1}, tmp_path / "x.nmrproj")
    assert len(skipped) == 1 and "Foreign" in skipped[0]
    assert load_project(tmp_path / "x.nmrproj") == {"x": None, "y": 1}


def test_legacy_pickle_needs_explicit_permission(tmp_path, qtbot):
    from nmrmetab.gui.state import AppState
    p = tmp_path / "old.nmrproj"
    p.write_bytes(pickle.dumps({"current": "old", "exclusions": [[0, 1]]}))
    st = AppState()
    with pytest.raises(LegacyProjectError):
        st.load(p)
    st.load(p, allow_legacy=True)
    assert st.current == "old"
