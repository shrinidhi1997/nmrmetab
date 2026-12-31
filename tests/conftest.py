import os
from pathlib import Path

import numpy as np
import pytest

from nmrmetab.core.spectrum import Spectrum1D

def _data_root() -> Path:
    """Folder with real spectra for tests marked ``realdata``: the NMRMETAB_TEST_DATA
    environment variable, else the first line of ``tests/local_data_root.txt`` (kept out of
    git). Without either, those tests are skipped."""
    env = os.environ.get("NMRMETAB_TEST_DATA")
    if env:
        return Path(env)
    local = Path(__file__).with_name("local_data_root.txt")
    if local.exists():
        lines = local.read_text(encoding="utf8").strip().splitlines()
        if lines:
            return Path(lines[0].strip())
    return Path(__file__).parent / "_no_real_data_configured"


DATA_ROOT = _data_root()


def synthetic_fid(peaks, sw=12000.0, sf=600.0, car_ppm=4.7, n=16384, lw=1.0, noise=0.002,
                  seed=0):
    """FID with Lorentzian lines; peaks = [(ppm, amplitude), ...]."""
    t = np.arange(n) / sw
    fid = np.zeros(n, complex)
    for ppm, amp in peaks:
        f = (ppm - car_ppm) * sf
        fid += amp * np.exp(2j * np.pi * f * t - np.pi * lw * t)
    rng = np.random.default_rng(seed)
    fid += rng.normal(0, noise, n) + 1j * rng.normal(0, noise, n)
    return Spectrum1D(fid, {"sw_hz": sw, "sf": sf, "car_ppm": car_ppm, "sample_id": "synthetic",
                            "nucleus": "1H"}, "time")


@pytest.fixture
def fid():
    return synthetic_fid([(0.0, 1.0), (1.33, 0.8), (1.34, 0.8), (3.0, 0.5), (7.5, 0.3)])


@pytest.fixture
def freq_spectrum(fid):
    from nmrmetab.core.processing import fourier_transform, zero_fill
    return fourier_transform(zero_fill(fid, factor=2))


@pytest.fixture(scope="session")
def library():
    from nmrmetab.library import load_default_library
    return load_default_library()


def real_2d():
    """Sample folder with an HSQC, relative to DATA_ROOT: the NMRMETAB_TEST_2D environment
    variable, else the second line of ``tests/local_data_root.txt``."""
    rel = os.environ.get("NMRMETAB_TEST_2D")
    local = Path(__file__).with_name("local_data_root.txt")
    if not rel and local.exists():
        lines = local.read_text(encoding="utf8").strip().splitlines()
        rel = lines[1].strip() if len(lines) > 1 else None
    if not rel:
        pytest.skip("no 2D dataset configured")
    return real_path(*Path(rel).parts)


def real_path(*parts):
    p = DATA_ROOT.joinpath(*parts)
    if not p.exists():
        pytest.skip(f"real dataset not available: {p}")
    return p
