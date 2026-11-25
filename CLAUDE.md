# nmrmetab – notes for Claude

* Layers: `src/nmrmetab/core` (I/O + processing, **no GUI imports**), `library`,
  `identify`, `quantify`, `stats`, `viz` (matplotlib Figure builders, no pyplot),
  `cli.py`, `gui/` (PySide6 only here). Keep science out of `gui/`.
* Python env: `C:\Users\shrin\nmv` (short path – PySide6 breaks the 260-char
  limit in the project folder). Run tests with
  `QT_QPA_PLATFORM=offscreen C:\Users\shrin\nmv\Scripts\python.exe -m pytest -q`.
* Real data root: `C:\SHREE-MY FILES\Phd work\Results\NMR` (override with
  `NMRMETAB_TEST_DATA`); tests needing it are marked `realdata` and skip if absent.
* Spectra convention: ppm axes descending; phases use TopSpin sign convention;
  every processing step appends to `history`.
* Skills: `nmr-batch-analysis`, `nmr-identification-tuning`, `nmrmetab-release`,
  `nmr-library-curation` (in `.claude/skills`).
* After touching identification code: run `benchmarks/standards_benchmark.py`
  and compare recall/precision with the previous run.
