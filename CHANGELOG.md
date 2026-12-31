# Changelog

## 0.6.2
* **Published datasets** (File menu, or `nmrmetab repo search | list | get`): search MetaboLights, open a study or a
  Zenodo record, choose files and download them (resumes, MD5 check where published). Origin, licence and SHA-256
  of every file are written to `SOURCES.csv`.
* **Agilent ChemStation `.D` folders (`DATA.MS`) open directly**; ProteoWizard cannot read them. Every scan is checked
  against the total ion current stored in the file, an unknown layout is refused.
* **GISSMO spin systems** (Library tab, or `nmrmetab library fetch-gissmo`): exact multiplets for 582 BMRB
  compounds. Entries that disagree with the measured BMRB entry by more than 0.1 ppm are left out.
* **TSP / DSS scale**: a small constant offset between spectrum and library (0.017 ppm with TSP as reference) is
  recognised and corrected for identification.
* D/L forms and racemates of compounds with one stereocentre are one compound for NMR ("Alanine" / "L-Alanine").
* New GC-MS libraries: RECETOX metabolome and exposome (high resolution, with retention indices; the files are marked
  CC BY-NC). Annotated MSP peaks are read correctly.
* Benchmarks on public data nothing was tuned on: `public_gcms_benchmark.py` (115 of 117 standards named correctly in 13
  runs) and `public_nmr_benchmark.py` (22 known metabolites in 9 spectra: 17.6 instead of 13.9 found, 10.2
  instead of 6.1 with high confidence; other compounds with high confidence 17.4 instead of 15.1).

## 0.6.1
* **The window no longer freezes during a batch**: the GC-MS and the 1H quick batch run completely (including
  alignment and gap filling) in a separate process. The settings of the running analysis are locked, everything
  else stays usable, and *Stop analysis* ends it. A file that cannot be read is skipped, marked FAILED and
  listed; the other files are still analysed.
* **Error log** (Help > Error log, Ctrl+L, or `nmrmetab errors`): every error with time, operation, file, source
  line and traceback; also freezes (with the code that caused them), crashes and sessions that did not close
  normally. Filter, copy or save a report; files in `~/.nmrmetab/logs`. Nothing is sent anywhere.
* **GC-MS peak detection**: noise is measured per ion and per time block, so column bleed is no longer reported as
  hundreds of peaks (698 -> 49 and 667 -> 46 peaks in two runs of a 37-component FAME standard).
* **Cleaner GC-MS spectra**: the apex of an ion is its centroid, not its highest scan; before, M+ and [M-31]+ were
  lost at random on broad peaks. Library scores use the m/z^1.3 x I^0.53 weighting; ignored masses (bleed, air)
  are also ignored in the library spectra.
* **Authentic standard**: a run of the 37-component FAME mix is recognised without a library (chain-length ladder
  and molecular ions) and names compounds in runs of the same method by retention time and spectrum (MSI level 1).
* With a standard run, alkane names that contradict the retention time (e.g. a C6 alkane at 30 min) become
  "alkane, about C17".
* Synonyms and unnamed peaks of one compound now end in one aligned feature (`also_named`).
* Faster: library loading ~35 s -> ~5 s after the first time, one 20,000-scan run ~28 s -> ~10 s; finished runs are
  kept on disk, so a large batch needs far less memory.
* `benchmarks/gcms_fame_benchmark.py`: peak detection and identification on the FAME standard.

## 0.6.0
* **More GC-MS libraries**: "Download all open" fetches FiehnLib, MoNA GC-MS, MoNA Volatile, MoNA predicted EI
  and the MoNA GC-HRMS library (~44,000 spectra with FiehnLib and MassBank). Instructions for libraries that
  must be downloaded by hand (Golm GMD, NIST ARUS via Lib2NIST, Cayman, commercial NIST/Wiley); GMD
  "Synon: RI:" lines are read as retention indices.
* **Library scope**: limit or down-weight hits by data type (TMS, TBDMS, FAME, underivatised), sample type
  (12 panels: bacterial, plant, plant volatiles, yeast, serum, urine, ...) and KEGG organism; prefer or
  restrict mode; `in_scope` column in results.
* **Contaminants**: MSTFA/TMS by-products, solvents, plasticisers, column bleed (by name or spectrum),
  blank-run features and a user list can be flagged or removed; small peaks hidden under large contaminant
  peaks are recovered by subtraction. New Contaminants tab and `contaminants.csv`.
* **Retention-time alignment** to alkanes, FAMEs (also gives Fiehn RI) or a standards CSV.
* **R-style stacked plots** (overlay, offset, ridgeline, facet_wrap, facet_grid) for GC-MS runs and NMR
  spectra; plotted TIC can leave out background ions (e.g. m/z 40).
* **Statistics pre-treatment** (MetaboAnalyst / statTarget style): missing-value imputation (half-min, min,
  median, mean, KNN), feature filtering (missing fraction, QC RSD), QC-based LOESS drift correction
  (QC-RLSC), batch correction, QC summary (RSD, D-ratio); "Load sample info" for injection order / batch / QC
  columns.
* **New analyses**: PCA outlier diagnostics (Hotelling T² and Q/DModX with limits, SIMCA style), ASCA for
  two-factor designs (e.g. treatment × time) with permutation tests, correlation networks, power / sample-size
  analysis, KEGG pathway enrichment (ORA and a cut-off-free rank test) for the chosen organism; names with
  derivatisation suffixes are matched to KEGG.
* **GC-MS**: gap filling (features missed in some runs are re-integrated from the raw data, MZmine / MS-DIAL
  style) and merging of derivative forms / isomers into one metabolite.
* **Window colours**: the start page, 1H NMR, 2D NMR, GC-MS and Results windows each have their own colour
  (sand, teal, plum, amber, rose) instead of blue; View > "Colour each window differently" switches it off.
* Thick border and wider scrollbars on scrolling side panels.
* **MS File Converter** (separate window, like ProteoWizard MSConvert): vendor raw runs (Thermo .raw,
  Agilent/Bruker .d, Sciex .wiff) -> mzML, mzXML, mz5, mzMLb, MGF, MS1, netCDF (AIA) or CSV, saved in a folder
  you choose; msconvert filters (peak picking, threshold, scan time, m/z window, MS level, zero samples),
  32/64-bit, zlib, gzip, several files in parallel as separate processes (the app never freezes), log and
  per-file status, then open the results in the GC-MS tab or the viewer. Raw files are no longer read
  directly (dropping one opens the converter). CLI `nmrmetab gcms convert`.
* **GC-MS spectrum viewer** (Thermo Xcalibur / FreeStyle style): raw unsmoothed TIC, base peak, mass-range or
  XIC traces; relative abundance re-normalised to the visible window with NL, range magnification, peak-top
  RT and m/z labels, peak-preserving downsampling (small peaks never hidden), click for the spectrum,
  arrow keys step scans, averaged and background-subtracted spectra, double-click a peak for its XIC,
  overlay of runs, spectrum table, CSV export / copy.
* GC-MS memory and speed: runs stored as float32, 3x faster mzML reader, runs kept at unit mass after peak
  detection, run reading and stacked plots in the background - many runs no longer hang the app.
* **Drag and drop**: drop NMR folders / spectrum files, GC-MS runs (incl. raw), projects or feature tables
  onto the window; files dropped on the exe or its shortcut are opened at start-up.
* **Faster start-up**: splash screen within a second (heavy libraries load behind it), Library tab loads the
  compound library only when first opened, faster library copy.
* **Windows app**: own taskbar identity and multi-size icon (no more Python icon in the taskbar); File >
  "Create desktop & Start-menu shortcut" (offered at first start) - copying nmrmetab.exe alone does not work.
* CLI `stats`: `--impute`, `--max-missing`, `--qc-col`, `--qc-value`, `--max-qc-rsd`, `--drift`, `--order-col`,
  `--batch-col`, `--batch-correct`, `--factor2` (ASCA), `--network R`, `--pathways ORG`; CLI `gcms`:
  `--no-gap-fill`, `--merge-derivatives`.
* CLI `gcms`: `--stack`, `--data-type`, `--sample-type`, `--organism`, `--scope-mode`, `--contaminants`,
  `--contaminant-names`, `--no-recover`, `--groups`, `--blank-group`, `--align`, `--standards`, `--strict`;
  `fetch --source all`.

## 0.5.1
* **Safe project files**: `.nmrproj` is now a zip of JSON + NumPy arrays (no pickle), so opening a project
  can never run code. Projects from 0.5.0 and earlier open only after a warning; saving converts them.
* Tests and benchmarks no longer contain a machine-specific data path: set `NMRMETAB_TEST_DATA` or
  `tests/local_data_root.txt`.
* README: security/privacy notes, data-source licences (KEGG academic use), how to run the tests.
* Release workflow publishes SHA-256 checksums with the Windows zip.

## 0.5.0
* **Start screen**: choose the kind of data (1H NMR, 2D NMR, GC-MS) or the results; each data type has its own
  workflow tabs (1H: processing -> dataset -> identification -> quantification -> quick batch -> statistics;
  2D: processing & matching -> library -> statistics; GC-MS: processing & quick batch -> statistics).
  A navigation bar switches between them at any time; Processing is again the first 1H tab.
* **Results & graphs screen**: every graph produced anywhere (quick batch, statistics, GC-MS, calibration,
  2D, labelled spectra) collected at natural size - scroll through all of them or view 1 / 2 / 4 per page,
  zoom, filter by source, save one or all (PNG/PDF/SVG/TIFF at 300 dpi).
* Gentle, mild colour themes (soft default, sage & peach, lavender, warm sand, soft dark) replacing the
  dark blue; pastel colour per data type.

## 0.4.0
* **Quick batch** tab (first tab) and `nmrmetab quick`: pick samples, set groups (or guess them from names),
  click Run -> processing, dataset/binning, identification + quantification, statistics and graphs
  (spectra overlay, per-compound boxplots, grouped bars, PCA, volcano - fold-change bars when there are no
  replicates - and clustered heatmap). Editable titles / axis labels / font size; save everything to a folder.
* **Presets**: every batch setting (processing, dataset, identification, statistics, graphs incl. labels)
  can be edited, saved by name (`~/.nmrmetab/presets`), reloaded, shared as JSON, or copied from the tabs;
  `nmrmetab preset list|new|show|delete`.
* **GC-MS module** (`nmrmetab.gcms`, GC-MS tab, `nmrmetab gcms`): ANDI/AIA netCDF, mzML, mzXML readers;
  TIC peak detection with AMDIS-like deconvolution; Kovats RI from an alkane ladder (auto-detected or CSV);
  NIST-style match / reverse match factors with RI penalty, confidence and MSI levels; head-to-tail plots;
  cross-sample alignment, area table with total / internal-standard normalisation -> Statistics tab.
  Public EI libraries downloadable in one click: MoNA FiehnLib (TMS metabolites + RI), MoNA GC-MS
  (~20k spectra), MoNA volatiles, MoNA predicted, MassBank (GC-EI); HMDB GC-MS spectra and NIST/other MSP
  exports importable.
* **Colour**: ggplot2-style graph themes (grey panel, theme_bw, minimal, pastel, dark) and R palettes
  (ggplot2 hue - identical to R's defaults -, ggsci npg/lancet/jco, RColorBrewer Paired, vivid);
  coloured window themes (View -> Window colour theme).
* Mouse wheel no longer changes drop-down lists, and only changes spin boxes after they were clicked,
  so scrolling a settings panel cannot alter settings by accident.
* The reference compound (DSS/TSP) is excluded from compound statistics.

## 0.3.0
* New identification method: spectral-shape correlation (peak-picking independent).
* Calibrated evidence fusion (logistic model trained on standard mixtures, leave-one-out validated):
  far fewer false compounds at high confidence; noisy-OR still available.
* Tested defaults for every setting + "Restore recommended defaults"; benchmark recall@n+2 0.60 -> 0.64
  (HAIRD standards 5/5).
* "?" help button on every setting, balloon explanation when a setting is changed (Help menu toggle),
  Help -> all settings explained.
* Export labelled spectra (metabolites marked on the peaks they were identified from) and labelled HSQC plots.
* Colour palettes (incl. colour-blind safe), heatmap colour maps, custom per-group and bar/volcano colours.

## 0.2.0
* GUI: clicking a sample immediately shows its spectrum (1D processed on the fly, 2D opens in the 2D tab).
* Libraries: all BMRB entries parsed with solvent; experimental HSQC peak lists; KEGG organism
  tagging for any organism; sample-type panels; HMDB peak-list / CSV importers; user libraries
  in ~/.nmrmetab loaded automatically; organism / panel / solvent / source selectors in GUI + CLI.
* 2D: automatic 1H/13C axis referencing against the library, phase-insensitive peak picking.
* Benchmark recall@n+2 0.52 -> 0.60.

## 0.1.0
* Core: Bruker/Varian/JCAMP/NMRPipe/Spinsolve/text readers, recursive experiment scan,
  apodization, FT, TopSpin/automatic/manual phasing, water filter, 7 baseline methods,
  referencing, alignment, exclusion, 9 normalisations, 5 binning methods, exports.
* BMRB-derived library (~1400 compounds) with multiplets, 13C/HSQC, COSY/TOCSY.
* Identification: peak matching, constrained greedy profiling with concentrations,
  HSQC/TOCSY matching, STOCSY, consensus confidence + MSI levels, in-house standards.
* Quantification: integrals, internal standard, PULCON, deconvolution, calibration/LOD/LOQ.
* Statistics: univariate + FDR, PCA, PLS-DA, OPLS-DA, clustering, ROC, random forest.
* CLI (`nmrmetab`), PySide6 desktop app (`nmrmetab-gui`, Windows exe), 102 tests,
  standards benchmark with leave-one-out tuned scoring.
