"""Spectrum data model.

Conventions
-----------
* Frequency-domain axes are stored in ppm and are **descending** (index 0 is
  the highest chemical shift), matching the usual NMR display and the output
  of a Bruker-style FT.
* ``params`` holds acquisition metadata in plain Python types so a spectrum can
  be serialised to JSON/NPZ.  Keys used across the package:

  ``sw_hz`` spectral width (Hz), ``sf`` observe frequency (MHz),
  ``car_ppm`` carrier position (ppm), ``nucleus``, ``ns`` scans, ``rg``
  receiver gain, ``p1`` 90 degree pulse (us), ``pulprog``, ``td``,
  ``group_delay`` (points), ``sample_id``, ``path``.
* Every processing function appends a ``(step, kwargs)`` tuple to
  ``history`` so a processed spectrum documents how it was made.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Spectrum1D:
    data: np.ndarray
    params: dict[str, Any] = field(default_factory=dict)
    domain: str = "time"  # "time" or "freq"
    ppm: np.ndarray | None = None
    history: list[tuple[str, dict]] = field(default_factory=list)

    # ------------------------------------------------------------------ basics
    @property
    def sample_id(self) -> str:
        return str(self.params.get("sample_id", "sample"))

    @property
    def sf(self) -> float:
        return float(self.params.get("sf", 600.0))

    @property
    def sw_hz(self) -> float:
        return float(self.params.get("sw_hz", 12 * self.sf))

    @property
    def size(self) -> int:
        return int(self.data.shape[-1])

    @property
    def real(self) -> np.ndarray:
        return np.real(self.data)

    def copy(self) -> "Spectrum1D":
        return Spectrum1D(
            data=self.data.copy(),
            params=copy.deepcopy(self.params),
            domain=self.domain,
            ppm=None if self.ppm is None else self.ppm.copy(),
            history=list(self.history),
        )

    def log(self, step: str, **kwargs) -> None:
        clean = {}
        for k, v in kwargs.items():
            if isinstance(v, np.generic):
                v = v.item()
            if isinstance(v, np.ndarray):
                v = v.tolist()
            clean[k] = v
        self.history.append((step, clean))

    # ------------------------------------------------------------------- axes
    def make_ppm_axis(self) -> np.ndarray:
        """Build the ppm axis for a frequency-domain spectrum from params."""
        n = self.size
        car = float(self.params.get("car_ppm", 4.7))
        sw_ppm = self.sw_hz / self.sf
        # descending axis: first point = car + sw/2
        ppm = car + sw_ppm / 2.0 - np.arange(n) * sw_ppm / n
        return ppm

    def index_of(self, ppm_value: float) -> int:
        if self.ppm is None:
            raise ValueError("spectrum has no ppm axis (is it in the time domain?)")
        return int(np.argmin(np.abs(self.ppm - ppm_value)))

    def region_mask(self, lo: float, hi: float) -> np.ndarray:
        lo, hi = min(lo, hi), max(lo, hi)
        return (self.ppm >= lo) & (self.ppm <= hi)

    def region(self, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        m = self.region_mask(lo, hi)
        return self.ppm[m], self.real[m]

    @property
    def hz_per_point(self) -> float:
        return self.sw_hz / self.size

    @property
    def ppm_per_point(self) -> float:
        return self.hz_per_point / self.sf

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"Spectrum1D(id={self.sample_id!r}, domain={self.domain}, n={self.size}, "
                f"sf={self.sf:.2f} MHz, steps={len(self.history)})")


@dataclass
class Spectrum2D:
    """2D spectrum. ``data[f1, f2]``; f2 is the direct (acquisition) dimension."""

    data: np.ndarray
    params: dict[str, Any] = field(default_factory=dict)  # keys: f1/f2 sub-dicts + common
    domain: str = "time"
    ppm_f1: np.ndarray | None = None
    ppm_f2: np.ndarray | None = None
    history: list[tuple[str, dict]] = field(default_factory=list)

    @property
    def sample_id(self) -> str:
        return str(self.params.get("sample_id", "sample"))

    @property
    def experiment_type(self) -> str:
        return str(self.params.get("experiment", "2D"))

    def copy(self) -> "Spectrum2D":
        return Spectrum2D(self.data.copy(), copy.deepcopy(self.params), self.domain,
                          None if self.ppm_f1 is None else self.ppm_f1.copy(),
                          None if self.ppm_f2 is None else self.ppm_f2.copy(),
                          list(self.history))

    def log(self, step: str, **kwargs) -> None:
        self.history.append((step, {k: (v.item() if isinstance(v, np.generic) else v)
                                    for k, v in kwargs.items()}))

    def make_axes(self) -> None:
        for dim in ("f1", "f2"):
            p = self.params[dim]
            n = self.data.shape[0 if dim == "f1" else 1]
            sw_ppm = p["sw_hz"] / p["sf"]
            ax = p.get("car_ppm", 0.0) + sw_ppm / 2.0 - np.arange(n) * sw_ppm / n
            setattr(self, f"ppm_{dim}", ax)

    @property
    def real(self) -> np.ndarray:
        return np.real(self.data)

    def __repr__(self) -> str:  # pragma: no cover
        return (f"Spectrum2D(id={self.sample_id!r}, exp={self.experiment_type}, "
                f"shape={self.data.shape}, domain={self.domain})")
