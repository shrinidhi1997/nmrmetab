# Changelog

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
