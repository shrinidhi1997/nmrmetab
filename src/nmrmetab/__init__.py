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

__version__ = "0.5.1"

from .core.spectrum import Spectrum1D, Spectrum2D  # noqa: F401
from .core.dataset import Dataset  # noqa: F401
from .core.io import read, find_experiments  # noqa: F401
