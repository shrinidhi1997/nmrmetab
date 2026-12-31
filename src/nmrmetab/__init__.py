"""nmrmetab - NMR metabolomics toolkit.

Layered design:

* ``nmrmetab.core``      spectra data model, vendor I/O, processing (no GUI)
* ``nmrmetab.library``   reference compound library (built from public BMRB data)
* ``nmrmetab.identify``  compound identification (peak matching, profiling, 2D, STOCSY)
* ``nmrmetab.quantify``  integration, deconvolution, qNMR, calibration curves
* ``nmrmetab.stats``     univariate + multivariate statistics
* ``nmrmetab.viz``       matplotlib figure builders (headless-safe, ggplot2-style themes)
* ``nmrmetab.batch``     one-click batch analysis + saveable presets
* ``nmrmetab.gcms``      GC-MS (EI): reading, deconvolution, RI, library search
* ``nmrmetab.cli``       command line interface
* ``nmrmetab.gui``       optional PySide6 desktop application
"""

__version__ = "0.6.2"

_LAZY = {"Spectrum1D": ".core.spectrum", "Spectrum2D": ".core.spectrum", "Dataset": ".core.dataset",
         "read": ".core.io", "find_experiments": ".core.io"}
__all__ = ["__version__", *_LAZY]


def __getattr__(name):
    # imported on first use, so ``import nmrmetab`` (and the GUI splash screen) stays fast
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module 'nmrmetab' has no attribute {name!r}")
