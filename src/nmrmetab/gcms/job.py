"""GC-MS batch as one self-contained job for a separate process (desktop quick
batch): every setting is fixed at the start, runs are analysed in parallel when
memory allows, and a file that fails is reported and skipped."""
from __future__ import annotations

import pickle
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..procs import Control, n_free_disk_gb, n_workers
from .batch import GCMSResult, analyse_one, build_table, normalise_areas
from .library import load_gcms_libraries
from .match import LibraryIndex, MatchConfig
from .processing import GCMSConfig


@dataclass
class BatchJob:
    runs: list                                   # (sample id, path or Chromatogram)
    gcfg: GCMSConfig = field(default_factory=GCMSConfig)
    mcfg: MatchConfig = field(default_factory=MatchConfig)
    scope: object = None
    contaminants: object = None
    alkanes: object = None
    ri_system: str = "kovats"
    reference: object = None
    groups: object = None
    alignment: str = "none"
    standards: object = None
    min_confidence: float = 0.5
    gap_fill: bool = True
    merge_derivatives: bool = False
    identified_only: bool = False
    normalisation: str = "none"
    internal_standard: str | None = None
    library: object = None                       # None: the installed libraries
    folder: str | None = None                    # keep the finished runs in files here instead of in memory
    workers: int = 0                             # 0 = automatic (free memory / cores)


@dataclass
class BatchOutput:
    chromatograms: dict
    peaks: dict
    identifications: dict
    table: pd.DataFrame | None
    aligned: pd.DataFrame | None
    contaminants: pd.DataFrame | None
    notes: list
    failures: list                               # error records of runs that could not be analysed
    hits: dict                                   # lib_index -> (m/z, intensity, name, source) for mirror plots
    has_library: bool = True


_W: dict = {}


def _init(path):
    from .. import errorlog
    errorlog.install("worker")
    with open(path, "rb") as fh:
        _W["job"], _W["index"] = pickle.load(fh)


def _one(sid, src, job=None, index=None):
    """(sid, (chromatogram, peaks, identifications) | None, error record | None)"""
    job, index = job or _W["job"], index if job is not None else _W["index"]
    try:
        c, peaks, ident = analyse_one(src, index, job.gcfg, job.mcfg, job.alkanes, job.ri_system, sample_id=sid,
                                      contaminants=job.contaminants, reference=job.reference)
        return sid, (c.to_disk(job.folder) if job.folder else c.light(), peaks, ident), None
    except Exception as exc:
        from .. import errorlog
        return sid, None, errorlog.record(exc, operation="GC-MS batch analysis", item=str(getattr(src, "sample_id", src)))


def run_batch_job(job: BatchJob, ctl: Control | None = None) -> BatchOutput:
    ctl = ctl or Control(operation="GC-MS batch analysis")
    if job.folder is None and ctl.folder and n_free_disk_gb(ctl.folder) > 5 + 0.1 * len(job.runs):
        job.folder = ctl.folder
    n = len(job.runs)
    total = n + 2
    ctl.progress(0, total, "loading the spectral libraries")
    lib = job.library if job.library is not None else load_gcms_libraries()
    index = LibraryIndex(lib, job.mcfg, scope=job.scope) if len(lib) else None
    del lib
    res = GCMSResult()
    done = {}
    workers = job.workers or n_workers(n)

    def take(sid, out, err):
        if err is not None:
            ctl.failed(sid, err)
        else:
            done[sid] = out
        k = len(done) + len(ctl.failures)
        ctl.progress(k + 1, total, f"analysed {sid}" if err is None else f"{sid} FAILED - continuing")

    if workers <= 1 or n <= 1:
        for sid, src in job.runs:
            ctl.progress(len(done) + len(ctl.failures) + 1, total, f"analysing {sid}")
            take(*_one(sid, src, job, index))
    else:
        _parallel(job, index, workers, ctl, take, total)
    for sid, _ in job.runs:                      # keep the order of the list
        if sid in done:
            res.chromatograms[sid], res.peaks[sid], res.identifications[sid] = done[sid]
    if not res.peaks:
        first = ctl.failures[0] if ctl.failures else {}
        raise RuntimeError(f"none of the {n} runs could be analysed. First error: {first.get('message', '')}")
    ctl.progress(n + 1, total, "aligning the runs" + (" and filling gaps" if job.gap_fill else ""))
    table, ann = build_table(res, alignment=job.alignment, standards=job.standards, alkanes=job.alkanes,
                             contaminants=job.contaminants, groups=job.groups, min_confidence=job.min_confidence,
                             gap_fill=job.gap_fill, merge_derivatives=job.merge_derivatives,
                             tick=ctl.check)
    if job.identified_only and len(ann):
        table, ann = table[ann.loc[ann["identified"], "feature"]], ann[ann["identified"]]
    try:
        table = normalise_areas(table, job.normalisation, job.internal_standard)
    except ValueError as exc:
        res.notes.append(str(exc))
    hits = {}
    if index is not None:
        for d in res.identifications.values():
            for j in d.get("lib_index", pd.Series(dtype=float)).dropna().astype(int).unique():
                e = index.entries[int(j)]
                hits[int(j)] = (e.mz, e.intensity, e.name, e.source)
    ctl.progress(total, total, "finished")
    return BatchOutput(res.chromatograms, res.peaks, res.identifications, table, ann, res.contaminants, res.notes,
                       ctl.failures, hits, index is not None)


def _parallel(job, index, workers, ctl, take, total):
    import multiprocessing as mp
    from concurrent.futures.process import BrokenProcessPool
    with tempfile.TemporaryDirectory(prefix="nmrmetab_") as tmp:
        shared = Path(tmp) / "shared.pkl"
        light_job = BatchJob(**{**job.__dict__, "runs": [], "library": None})
        with open(shared, "wb") as fh:
            pickle.dump((light_job, index), fh, protocol=pickle.HIGHEST_PROTOCOL)
        ex = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(str(shared),))
        left = dict(job.runs)
        try:
            fut = {ex.submit(_one, sid, src): sid for sid, src in job.runs}
            ctl.progress(1, total, f"analysing {len(fut)} runs, {workers} at a time")
            open_ = set(fut)
            while open_:
                ready, open_ = wait(open_, timeout=0.3, return_when=FIRST_COMPLETED)
                ctl.check()
                for f in ready:
                    out = f.result()
                    left.pop(out[0], None)
                    take(*out)
        except BrokenProcessPool:
            # a helper process was killed (usually memory): finish the rest one at a time
            from .. import errorlog
            errorlog.record("a parallel helper process stopped (usually too little memory); the remaining runs are "
                            "analysed one at a time", operation=ctl.operation, level="warning", kind="HelperDied")
            for sid, src in left.items():
                ctl.progress(total - 2 - len(left), total, f"analysing {sid}")
                take(*_one(sid, src, job, index))
        except BaseException:
            for p in list((getattr(ex, "_processes", None) or {}).values()):
                p.terminate()
            raise
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
