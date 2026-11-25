"""Application state shared by all GUI tabs (no Qt widgets here)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from PySide6.QtCore import QObject, Signal

from ..core.pipeline import PipelineConfig
from ..core.project_io import LegacyProjectError, load_legacy_pickle, load_project, save_project


class StateSignals(QObject):
    experiments_changed = Signal()
    spectra_changed = Signal()
    dataset_changed = Signal()
    tables_changed = Signal()
    selection_changed = Signal(str)
    library_changed = Signal()


@dataclass
class AppState:
    experiments: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
        columns=["include", "sample_id", "experiment", "group", "time", "batch", "path", "ndim",
                 "pulprog", "has_pdata", "status"]))
    config: PipelineConfig = field(default_factory=PipelineConfig)
    raw: dict = field(default_factory=dict)          # sample_id -> Spectrum (time domain)
    processed: dict = field(default_factory=dict)    # sample_id -> Spectrum1D (freq)
    spectra2d: dict = field(default_factory=dict)    # sample_id -> Spectrum2D (freq)
    dataset: object = None
    tables: dict = field(default_factory=dict)       # name -> DataFrame (bins, integrals, conc ...)
    identifications: dict = field(default_factory=dict)  # sample_id -> dict of tables
    current: str | None = None
    user_library_path: str | None = None
    exclusions: list = field(default_factory=lambda: [[-0.5, 0.5], [4.65, 4.95], [10.0, 20.0]])

    def __post_init__(self):
        self.signals = StateSignals()

    # ------------------------------------------------------------- helpers
    def meta(self) -> pd.DataFrame:
        e = self.experiments
        if e.empty:
            return pd.DataFrame()
        m = e.set_index("sample_id")[["group", "time", "batch", "experiment"]].copy()
        for c in ("time",):
            m[c] = pd.to_numeric(m[c], errors="coerce")
        return m

    def included_ids(self, ndim: int = 1) -> list[str]:
        e = self.experiments
        if e.empty:
            return []
        sel = e[(e["include"].astype(str).str.lower().isin(["true", "1", "yes"])) & (e["ndim"].astype(int) == ndim)]
        return list(sel["sample_id"])

    def path_of(self, sid: str) -> str:
        row = self.experiments[self.experiments["sample_id"] == sid]
        return str(row["path"].iloc[0]) if len(row) else ""

    # ------------------------------------------------------------- persistence
    PERSISTED = ("experiments", "config", "processed", "spectra2d", "dataset", "tables", "identifications",
                 "current", "user_library_path", "exclusions")

    def save(self, path) -> list[str]:
        """Safe zip/JSON/NumPy project file; returns any values that could not be stored."""
        return save_project({k: getattr(self, k) for k in self.PERSISTED}, path)

    def load(self, path, allow_legacy: bool = False):
        """Open a project. Old pickle projects raise :class:`LegacyProjectError` unless
        ``allow_legacy`` is set (only for files the user created themselves)."""
        try:
            payload = load_project(path)
        except LegacyProjectError:
            if not allow_legacy:
                raise
            payload = load_legacy_pickle(Path(path))
        for k, v in payload.items():
            if k in self.PERSISTED:
                setattr(self, k, v)
        self.raw = {}
