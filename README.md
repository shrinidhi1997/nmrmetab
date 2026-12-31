# nmrmetab

**1D and 2D NMR metabolomics — from raw vendor data to identified, quantified
metabolites and statistics.**  desktop application (Windows `.exe`) for NMR metabolomics.

```
raw FID / ser  ──►  processing  ──►  dataset  ──►  identification  ──►  quantification  ──►  statistics
(Bruker, Varian,    apodization      alignment     peak matching          integrals            t-test/ANOVA + FDR
 JCAMP, NMRPipe,    FT, phasing      exclusion     targeted profiling     internal standard    PCA / PLS-DA / OPLS-DA
 Spinsolve, CSV)    baseline         normalisation HSQC / TOCSY / COSY    deconvolution        heatmaps, ROC, RF
                    referencing      binning       STOCSY, consensus+MSI  calibration, LOD/LOQ trajectories, STOCSY
```

## Install

| Who | How |
|---|---|
| Researchers on Windows | download `nmrmetab-<version>-windows.zip` from release section on the right side of this page, unzip, run `nmrmetab.exe` (no Python needed); `nmrmetab-cli.exe` in the same folder runs the command-line tools |
| Python users (scripting) | `pip install "git+https://github.com/shrinidhi1997/nmrmetab"` |
| Python users + GUI | `pip install "nmrmetab[gui] @ git+https://github.com/shrinidhi1997/nmrmetab"` then `nmrmetab-gui` |
| Developers | `pip install -e ".[gui,dev]"` then `pytest` |

Python ≥ 3.10. Core dependencies: nmrglue, NumPy, SciPy, pandas, scikit-learn,
statsmodels, matplotlib. GUI: PySide6-Essentials, pyqtgraph.

## Desktop application

The app opens on a **start screen** asking which data you are adding - **1H NMR**, **2D NMR** or **GC-MS** -
each with its own workflow tabs (processing first, then identification / quantification, a **Quick batch**
and **Statistics**). **Results & graphs** collects every graph made in the session at full size: scroll
through them, or view one, two or four per page, and save any or all of them. The bar at the top switches
between the data types and the results at any time. *View → Window colour theme* offers soft, sage & peach,
lavender, warm sand and soft-dark looks.


`nmrmetab-gui` (or `nmrmetab.exe`) opens one window with a **Samples** panel and tabs:

1. **Samples** – *Open folder* scans recursively for Bruker / Varian / JCAMP
   experiments (1D and 2D, any nesting depth). Edit `group`, `time`, `batch`
   inline, import a groups CSV, or *Auto-group* from sample names (regex).
2. **Processing** – window (exponential, Gaussian, sine/sine², cosine,
   Traficante), zero filling, time-domain water suppression, phasing (TopSpin
   phases, automatic: peak-based / ACME / entropy / max-real, or manual with live
   p0/p1 sliders and pivot), baseline (arPLS, ALS, airPLS, polynomial, SNIP,
   Whittaker, median), referencing (DSS, TSP, TMS, alanine, lactate, glucose,
   formate, creatinine, TopSpin, custom). Preview one, then *Process all*.
3. **Dataset & binning** – overlay / stack viewer coloured by any metadata,
   exclusion regions (add from the zoomed view), alignment (icoshift, global,
   peak), normalisation (PQN, total area, reference region, vector, median, max,
   quantile, sample weight/OD), binning (uniform, intelligent/adaptive,
   optimized, peak-based, custom) → feature table; export CSV / Excel /
   MetaboAnalyst.
4. **Identification** – peak picking (SNR / relative / absolute threshold,
   minimum distance, prominence, smoothing, shoulder detection), classic
   peak-list matching, Chenomx-style targeted profiling with concentrations,
   evidence fusion with confidence, category and MSI level, confidence slider,
   click a compound to overlay its fitted signal. *Profile all* builds a
   samples × compounds concentration table for statistics.
5. **Quantification** – editable integration regions, absolute concentrations
   via internal standard, lineshape deconvolution (Lorentz/Gauss/pseudo-Voigt),
   calibration curves with R², LOD, LOQ.
6. **Statistics** – subset by metadata, choose groups; normalise / transform
   (log, glog, …) / scale (auto, Pareto, range, VAST, level); Welch / Student /
   Mann-Whitney / paired / Wilcoxon, ANOVA / Kruskal + Tukey, FDR (BH, BY),
   Bonferroni, Holm; volcano, PCA (Hotelling T² ellipses, outliers), loadings,
   PLS-DA (CV Q², accuracy, VIP, permutation test), OPLS-DA (S-plot), clustered
   heatmap, boxplots, ROC/AUC, correlation matrix, dendrogram, random forest,
   time trajectories, STOCSY, full-resolution loadings spectra. Save figures as
   PNG / PDF / SVG / TIFF (300 dpi).
7. **2D** – HSQC / HMBC / TOCSY / COSY / NOESY: TopSpin `2rr` or full
   processing from `ser` (QF, States, States-TPPI, echo-antiecho, TPPI),
   contour controls, 2D peak picking, library matching (edited-HSQC sign aware),
   overlay of a compound's expected cross peaks.
8. **Library** – browse/search ~1400 BMRB compounds, simulated spectrum at any
   field / line width, add **in-house standards** from your own spectra, import
   peak tables (HMDB, Chenomx exports, notes).

Projects (`.nmrproj`) save samples, settings, processed spectra and results.

## Quick batch analysis (a few clicks)

1. *Open folder* (Samples panel) - the **Quick batch** tab lists the included 1D samples.
2. Type a **group** for each sample (or *Guess groups from names*: `ctrl_1, ctrl_2, trt_1` -> ctrl, trt).
3. Click **Run batch analysis**.

Everything runs with the recommended defaults (or the selected preset): processing, alignment, PQN,
binning, identification + quantification of every sample, Welch t-test / ANOVA with FDR, PCA. Graphs:
spectra overlay, per-compound **boxplots**, grouped **bar chart**, **PCA**, **volcano** (fold-change bars
when a group has a single sample), clustered **heatmap**. *Edit titles & axis labels…* changes any graph
text and font size; *Theme & colours…* switches ggplot2 / theme_bw / minimal / dark looks and R palettes;
*Save all results…* writes CSV tables, figures (PNG/PDF/SVG) and the preset used.

**Presets**: *Edit settings…* exposes every setting (processing, dataset, identification, statistics,
graphs); *Save preset…* stores it by name (`~/.nmrmetab/presets/<name>.json`), the preset list reloads it,
*Take settings from tabs* copies what you tuned in the Processing / Dataset / Identification tabs.
Command line: `nmrmetab quick --root <folder> --guess-groups --preset <name> --out results`.

## GC-MS

The **GC-MS** tab (and `nmrmetab gcms analyse`) processes EI GC-MS runs:

* **Formats**: ANDI/AIA netCDF (`.cdf`, exported by Agilent ChemStation/MassHunter, Shimadzu, Thermo,
  Leco), mzML, mzXML. Agilent ChemStation `.D` folders (`DATA.MS`) are read directly;
  other vendor files (Thermo `.raw`, MassHunter `.d`) are converted through ProteoWizard `msconvert`; Shimadzu
  `.qgd` must be exported to netCDF in GCMSsolution.
* **Peaks**: Savitzky-Golay smoothing, top-hat baseline, TIC peak detection (S/N, width), AMDIS-like
  deconvolution (model ion, apex coincidence, profile correlation), areas.
* **Retention index**: Kovats/van den Dool from an n-alkane ladder (auto-detected from an alkane run or a
  CSV `carbon,rt_min`); Fiehn RI supported for FiehnLib.
* **Library search**: NIST-style match factor and reverse match (0-999, m/z^1.3·I^0.53 weighting with the
  ratio term), RI penalty, probability, confidence, MSI level 2 when spectrum and RI agree; head-to-tail
  spectrum plot for every hit; labelled TIC figure.
* **Libraries** (stored in `~/.nmrmetab/gcms`): one-click download of **MoNA RTX5 FiehnLib** (1,118
  TMS-derivatised metabolites with RI - the standard for GC-TOF metabolomics), **MoNA GC-MS** (~20,000
  experimental EI spectra), MoNA volatiles, MoNA predicted spectra, **MassBank** (GC-EI records).
  **HMDB** GC-MS spectra: download the spectra zip in a browser and *Import HMDB…*. **NIST / Wiley** are
  commercial and cannot be redistributed: export your licensed library to MSP with NIST `lib2nist` and
  *Import MSP…*.
* **Batch**: peaks aligned across runs (by name, otherwise RT/RI + spectral similarity) -> compounds x
  samples area table, raw / total / internal-standard (e.g. ribitol) normalised -> *Send table to
  Statistics* for PCA, volcano, heatmap, boxplots.

* **Authentic standard**: analyse a run of the 37-component FAME mix measured with the same method and click
  *Use selected run (37-FAME mix)*; sample peaks that agree in retention time **and** spectrum get MSI level 1.
  This separates what spectra alone cannot (iso-branched / straight-chain esters, chain lengths, double bonds).
* The batch runs in its own process: the window stays usable, *Stop analysis* ends it, unreadable files are
  skipped and listed.

```
nmrmetab gcms fetch --source fiehnlib,mona-gcms
nmrmetab gcms analyse runs/ --reference FAME_mix.mzML --exclude-mz 40,44,207,281
nmrmetab gcms analyse runs/ --alkanes alkanes.csv --normalise internal_standard --istd ribitol --plot
```

## When something goes wrong

*Help → Error log* (Ctrl+L) or `nmrmetab errors --full` shows every error with the operation, the file, the source
line and the traceback - also freezes and sessions that ended in a crash. *Copy report* gives the text for a bug
report. The log stays on your computer (`~/.nmrmetab/logs`).

## Reference libraries

| Source | What you get | How |
|---|---|---|
| **BMRB** (bundled) | 1,914 compounds; 640 measured in water/D2O used by default; 1D multiplets, ¹³C, 1,354 with HSQC peaks (757 from experimental HSQC lists), COSY/TOCSY spin systems; solvent recorded (D2O, H2O, DMSO, CDCl3, …) | built in; *Library → Update BMRB library from the internet* or `nmrmetab library update-bmrb` |
| **Organisms** (KEGG) | per-compound tags for any KEGG organism (E. coli, human, mouse, rat, yeasts, B. subtilis, Pseudomonas, Staphylococcus, M. tuberculosis, Arabidopsis, rice, maize, fly, worm, zebrafish, algae, fungi …) from the organism's genes → enzymes → reactions → compounds; cached for offline use | *Library → Fetch organism*; `nmrmetab library fetch-organism eco hsa sce` (or `all`) |
| **Sample-type panels** | metabolites typically seen in serum/plasma, urine, CSF, saliva, culture media, bacterial / yeast / plant / tissue extracts, fecal water | *Identification → Library → sample type*; `--panel urine` |
| **HMDB** | 1D peak lists and 2D HSQC lists (academic use) | HMDB blocks automated downloads: download the *NMR peak lists* zip from hmdb.ca in a browser, then *Library → Import HMDB NMR peak lists*; `nmrmetab library import-hmdb <zip>` |
| **Your standards** | exact multiplets at your field/pH (MSI level 1) | *Library → Add in-house standard*; `nmrmetab library add-standard` |

Extra libraries are stored in `~/.nmrmetab/` and loaded automatically. In the
Identification and 2D tabs choose **organism**, **sample type**, **solvent** and
**sources**. 2D HSQC matching automatically corrects uncalibrated ¹H/¹³C axes
(offset found by cross-correlation with the library) and can pick peaks
phase-insensitively when the processed 2D spectrum is not perfectly phased.

## Defaults, help and figures

* Every setting starts at a tested default (tuned on standard mixtures), so running with no changes
  gives good results; *Identification → Restore recommended defaults* resets them.
* Each setting has a **?** button explaining what it does and what changing it does; with
  *Help → Explain settings when changed* a short explanation pops up whenever you change one.
* *Identification → Export labelled spectrum…* writes the spectrum with every identified metabolite
  labelled on the peaks it was identified from (PNG/PDF/SVG/TIFF, 300 dpi, + a label table);
  *2D → Export labelled 2D plot…* does the same for HSQC.
* *View → Colours…* (or *Statistics → Colours…*): palettes (incl. colour-blind safe), heatmap colour
  maps, volcano/bar/line colours and a colour for each group.
* Graphs use a ggplot2-like look by default (grey panel, R's default hue colours); *View → Graph
  theme* switches to theme_bw, minimal, pastel, classic or dark. *View → Window colour theme*
  colours the application itself (colourful, teal & coral, purple, dark, plain).
* The mouse wheel never changes a drop-down list, and changes a number box only after you clicked
  into it, so scrolling through settings cannot change them by accident.

## Command line

```bash
nmrmetab scan  "D:/NMR/my study" --out experiments.csv     # find all experiments
nmrmetab quick --root "D:/NMR/study" --guess-groups --dss 0.5 --out quick   # everything, one command
nmrmetab preset list                                                   # saved batch presets
nmrmetab gcms fetch --source fiehnlib                                  # public GC-MS library
nmrmetab gcms analyse gcms_runs/ --plot --out gcms_results             # GC-MS batch
nmrmetab config --out settings.json                                   # every tunable parameter
nmrmetab process --root "D:/NMR/run1" --config settings.json --format csv,jcamp --plot
nmrmetab batch   --list experiments.csv --groups groups.csv --out batch    # matrix + bins + MetaboAnalyst
nmrmetab identify "D:/NMR/mix01/1" --ref-mM 0.5 --out ident          # match + profile + consensus
nmrmetab quantify --list experiments.csv --ref-mM 0.5 --out quant          # concentrations for all samples
nmrmetab quantify --list experiments.csv --regions regions.csv --ref-mM 0.5  # region integrals
nmrmetab stats batch/binned_table.csv --groups groups.csv --a control --b RH100 --permutations 200
nmrmetab 2d "D:/NMR/sample01-HSQC/9" --processed --organism eco --out hsqc
nmrmetab identify "D:/NMR/urine01/1" --panel urine --organism hsa --ref-mM 0.5
nmrmetab library search alanine
nmrmetab library add-standard "D:/NMR/ALA-STD-1H/1" --name "L-Alanine (in-house)" \
         --regions 1.44:1.50:3,3.74:3.81:1 --out my_standards.json.gz
```

`groups.csv` has a `sample_id` column plus any of `group`, `time`, `batch`, ….

## Python API

```python
import nmrmetab as nm
from nmrmetab.core.pipeline import PipelineConfig, process_spectrum, build_dataset
from nmrmetab.core.binning import bin_spectra
from nmrmetab.identify import identify
from nmrmetab import stats, viz

exps = nm.find_experiments("D:/NMR/my study")
cfg = PipelineConfig()
spectra = [process_spectrum(nm.read(e["path"]), cfg.processing) for e in exps if e["ndim"] == 1]
ds = build_dataset(spectra, cfg.dataset)                  # align, exclude, PQN
table, bins = bin_spectra(ds, "optimized", width=0.02)

res = identify(spectra[0], reference={"ppm": 0, "nH": 9, "conc_mM": 0.5})
print(res["consensus"].head(20))                          # compound, confidence, MSI level, mM

pca = stats.pca(table)
viz.scores(pca.scores, ds.meta["group"], explained=pca.explained).savefig("pca.png")
```

## Methods (short)

See [docs/METHODS.md](docs/METHODS.md) for details and references.

* **Reference library** – built from public BMRB metabolomics entries
  (≈1400 compounds). Using the assigned shifts *and* the covalent bond table
  it derives exact proton counts per multiplet, attached ¹³C shifts (HSQC, with
  CH/CH₂/CH₃ type), COSY/TOCSY spin systems, pH-sensitivity flags (wider
  tolerances for groups near N, carboxylates, phosphates, imidazoles), and the
  real multiplet line pattern from BMRB's experimental transition lists
  (first-order simulation from topology when missing).
* **Peak matching** (classic) – every multiplet may move within its own
  tolerance; scores: proton coverage, shift error, intensity-ratio
  consistency, uniqueness, information content (singlets are weak evidence).
* **Targeted profiling** (Chenomx/ASICS-like, new) – constrained greedy
  "matching pursuit": each candidate is shifted per multiplet onto the
  residual and given the largest amplitude its multiplets allow without
  overshooting the data (all multiplets must be present), ranked by explained
  signal × peak-matching prior, then a joint bounded least-squares refit
  with a smooth baseline and backward elimination of compounds lacking unique
  evidence. Amplitudes are per proton → mM with DSS/TSP.
* **2D** – HSQC C–H pair matching, TOCSY/COSY spin-system matching.
* **STOCSY** – driver-peak correlation across samples + library matching of
  the correlated peak set.
* **Consensus** – noisy-OR evidence fusion → confidence (0–1), category, MSI
  level (1 needs an in-house standard plus orthogonal 1D + 2D evidence).

## Validation

* 197 automated tests (synthetic ground truth, real Bruker data when present,
  headless GUI workflow). Run `pytest`; real-data tests are marked `realdata`.
* Processing reproduces TopSpin exactly (correlation 1.000 with TopSpin's own
  `1r` when using its phases); automatic phasing is within a few degrees on
  most spectra.
* `benchmarks/standards_benchmark.py` measures identification on standard
  mixtures of known composition (HAIRD, SWEPF, MOLPG, ACCTPY). Weights were
  tuned with leave-one-standard-out cross-validation (`benchmarks/tune_match.py`).
  Treat confidences as rankings to review — confirm important identifications
  with 2D data or spiking.

## Building the Windows app and the PyPI package

```bash
pip install -e ".[gui,dev]"
pyinstaller packaging/nmrmetab.spec --noconfirm          # -> dist/nmrmetab/nmrmetab.exe + nmrmetab-cli.exe
python -m build && twine check dist/*.whl dist/*.tar.gz  # -> wheel + sdist
twine upload dist/*.whl dist/*.tar.gz                     # needs your PyPI token
```

## Running the tests

```bash
pip install -e ".[gui,dev]"
pytest -q                      # synthetic-data tests run everywhere
```

Tests marked `realdata` use real spectra and are skipped unless you point them at a
data folder: set `NMRMETAB_TEST_DATA=/path/to/data`, or put that path on the first
line of `tests/local_data_root.txt` (ignored by git). The 2D tests also need
`NMRMETAB_TEST_2D` (or the second line of that file): the HSQC sample folder, relative to the data folder. `benchmarks/standards_benchmark.py`
reads the same setting.

## Security and privacy

* Project files (`.nmrproj`) are a zip of JSON plus NumPy arrays read with pickles
  disabled, so opening a project from someone else cannot run code. Projects saved by
  nmrmetab 0.5.0 and earlier used Python pickle; the app opens those only after a
  warning, and saving them again converts them to the safe format.
* nmrmetab collects no usage data. It only connects to the internet when you ask it to
  download reference data: BMRB (`api.bmrb.io`), GISSMO (`gissmo.bmrb.io`),
  MoNA (`mona.fiehnlab.ucdavis.edu`), MassBank (GitHub releases), RECETOX and Zenodo (`zenodo.org`),
  MetaboLights (`ebi.ac.uk`) and KEGG (`rest.kegg.jp`). Downloads are stored in
  `~/.nmrmetab/`.
* Each release lists the SHA-256 checksums of its files. The Windows executable is not code-signed, so
  Windows SmartScreen may ask for confirmation on first start.

## Citing / data sources

Reference spectra: BioMagResBank — Ulrich E.L. et al., *Nucleic Acids Res.*
2008, 36, D402–D408. File reading: nmrglue — Helmus & Jaroniec, *J. Biomol. NMR*
2013. Please cite these alongside nmrmetab.

Other data sources used when you download them: MoNA (MassBank of North America),
MassBank Europe, the Fiehn GC-MS library, and the KEGG REST API. KEGG data are free
for academic use only (see <https://www.kegg.jp/kegg/legal.html>); NIST mass-spectral
libraries are commercial and are never bundled.

License: BSD-3-Clause.
