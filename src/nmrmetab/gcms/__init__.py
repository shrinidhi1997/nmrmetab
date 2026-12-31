"""GC-MS (electron ionisation) metabolomics: reading, peak detection and
deconvolution, retention indices, library search (NIST-style match factors
against public MoNA/FiehnLib/MassBank/HMDB or user MSP libraries),
cross-sample alignment and quantification.

Typical use::

    from nmrmetab import gcms
    lib = gcms.load_gcms_libraries()            # after gcms.fetch_library("fiehnlib")
    res = gcms.analyse(["a.cdf", "b.cdf"], lib, alkanes={10: 312.0, 12: 455.1, ...})
    res.table            # compounds x samples peak areas
"""
from __future__ import annotations

from .io import Chromatogram, find_gcms_files, read_gcms, write_andi  # noqa: F401
from .library import (GCMS_LIB_DIR, SOURCES, MSEntry, MSLibrary, fetch_library, import_hmdb_spectra,  # noqa: F401
                      import_library, load_gcms_libraries, read_msp, write_msp)
from .match import LibraryIndex, MatchConfig, identify_peaks, search_spectrum  # noqa: F401
from .processing import (GCMSConfig, GCPeak, assign_ri, detect_peaks, find_alkanes, peak_table,  # noqa: F401
                         retention_index)
from .batch import GCMSResult, align_samples, analyse, analyse_one, simulate_run  # noqa: F401
from .library import MANUAL_SOURCES, OPEN_SOURCES, fetch_all  # noqa: F401
from .processing import (FIEHN_FAME_RI, align_retention_times, find_fames, find_markers,  # noqa: F401
                         recover_hidden_peaks)
from .batch import find_named_standards  # noqa: F401
from .scope import DATA_TYPES, GC_PANELS, LibraryScope, parent_name, scope_mask, scope_summary  # noqa: F401
from .contaminants import CATEGORIES, ContaminantConfig, classify_name, classify_spectrum  # noqa: F401
from .batch import build_table  # noqa: F401
from .batch import fill_gaps, merge_derivative_forms  # noqa: F401
from .convert import FORMATS as CONVERT_FORMATS, find_msconvert, is_vendor, to_open_format  # noqa: F401
from .convert import convert as convert_runs  # noqa: F401
from .standards import FAME37, Reference, apply_reference, assign_fame37, saturated_ladder  # noqa: F401
from .job import BatchJob, BatchOutput, run_batch_job  # noqa: F401
