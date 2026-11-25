"""Help text for every GUI setting (shown by the "?" buttons and, optionally,
as a balloon whenever a setting is changed).

Keys are "Group title/label" (or just the label / check-box text). Each entry
says what the setting does, the recommended default, and what changing it does.
"""

HELP = {
    # ------------------------------------------------------------- processing
    "Input/Use TopSpin-processed data (pdata 1r)":
        "Read the spectrum exactly as processed in TopSpin (1r/1i) instead of processing the raw FID here.\n"
        "Default: off (raw FID is processed with the settings below, so all samples are treated identically).\n"
        "Turn on if you phased/baseline-corrected carefully in TopSpin and want to keep that.",
    "Apodization / FT/window":
        "Window function multiplied onto the FID before Fourier transform.\n"
        "Default: exponential (best sensitivity for metabolomics).\n"
        "gaussian / sine bells sharpen lines (better resolution, more noise); none keeps raw resolution.",
    "Apodization / FT/LB":
        "Line broadening in Hz for the exponential window.\n"
        "Default: 0.3 Hz. Higher (1-2 Hz) = smoother, less noise, broader peaks; lower = sharper peaks, more noise. "
        "Negative values with the Gaussian window narrow the lines.",
    "Apodization / FT/GB":
        "Gaussian window: position of the Gaussian maximum as a fraction of the acquisition time.\n"
        "Default 0.1. Only used when window = gaussian.",
    "Apodization / FT/zero fill x":
        "Zero filling to the next power of two times this factor.\n"
        "Default 2. Higher gives a smoother-looking spectrum (more points), no new information; 1 = fastest.",
    "Solvent/Time-domain water suppression":
        "Removes a large water signal from the FID (convolution difference filter).\n"
        "Default: off. Turn on for zg30 / zg spectra without presaturation where water dominates; "
        "leave off for zgpr / noesypr1d (already suppressed).",
    "Solvent/water at": "Position of the water/solvent line to remove (ppm). Default 4.70.",
    "Solvent/filter width":
        "Width of the water filter (Hz). Default 40. Larger removes broader water but also attenuates "
        "metabolite signals close to 4.7 ppm.",
    "Phase/mode":
        "How the spectrum is phased.\n"
        "topspin (default): use the phases stored by TopSpin (exact); falls back to auto if missing.\n"
        "auto: automatic phasing (method below). manual: use p0/p1 and the sliders (live preview).\n"
        "magnitude: phase-free magnitude spectrum (broad lines, not for quantification).",
    "Phase/auto method":
        "Algorithm for automatic phasing.\n"
        "peaks (default): per-peak phase + robust fit; works with large water signals.\n"
        "acme / entropy_minneg: classic entropy minimisation (good for clean, water-suppressed spectra).\n"
        "peaks_acme: peaks followed by a local entropy refinement.",
    "Phase/|p1| max":
        "Largest first-order phase the automatic method may use (degrees). Default 90. "
        "After digital-filter removal p1 should be small; raise only if spectra have strong rolling phase.",
    "Phase/ignore regions":
        "ppm ranges ignored while phasing (e.g. the water region 4.4-5.2). Large distorted signals here would "
        "otherwise mislead the automatic phasing.",
    "Phase/p0": "Zero-order phase (degrees) for manual mode; rotates all peaks equally. Use the slider for live preview.",
    "Phase/p1": "First-order phase (degrees) for manual mode; changes linearly across the spectrum (pivot = left edge or the pivot ppm).",
    "Phase/use pivot": "Apply the first-order phase around the pivot ppm instead of the left edge (easier manual phasing).",
    "Baseline/method":
        "Baseline correction.\n"
        "arpls (default): robust automatic smooth baseline, rarely distorts peaks.\n"
        "als / airpls: similar Whittaker smoothers; polynomial: fit through signal-free points; "
        "snip / median: for very wavy baselines; none: keep as is.",
    "Baseline/lambda":
        "Smoothness of Whittaker-type baselines. Default 1e6. Larger = stiffer, flatter baseline (safer for "
        "broad peaks); smaller = follows curvature more closely but can eat into broad signals.",
    "Baseline/poly order": "Polynomial order for the polynomial baseline. Default 5; higher follows more curvature.",
    "Referencing/compound":
        "Signal used to set the chemical-shift scale.\n"
        "DSS / TSP (default DSS): singlet at 0.000 ppm. If absent, choose alanine, lactate, glucose (5.233 doublet), "
        "formate, creatinine or 'topspin' (keep TopSpin's referencing). custom: any target below.",
    "Referencing/custom target": "Target ppm of the reference signal in custom mode.",
    "Referencing/search window": "Half-width (ppm) around the target in which the reference peak is searched.",
    "Show spectrum when a sample is clicked":
        "When on (default) clicking a sample loads and processes it with the current settings and shows it immediately.",
    # ------------------------------------------------------------- dataset
    "View/mode": "overlay: all spectra on top of each other; stack: vertically offset.",
    "View/colour by": "Metadata column used to colour spectra (group, time, batch) or one colour per sample.",
    "View/stack offset": "Vertical offset between stacked spectra as a fraction of the maximum.",
    "Range / exclusions/ppm min": "Lowest ppm kept in the dataset. Default -0.5.",
    "Range / exclusions/ppm max": "Highest ppm kept in the dataset. Default 10.",
    "Range / exclusions/exclude":
        "ppm ranges set to zero before normalisation/binning, e.g. DSS (-0.5-0.5), water (4.65-4.95), "
        "solvents/additives such as DMSO (2.6-2.8). Zoom on the plot and press 'Add zoomed range'.",
    "Alignment/method":
        "Corrects small peak shifts between samples (pH, ionic strength).\n"
        "icoshift (default): aligns short segments independently. global: one shift per spectrum. "
        "peak: aligns one chosen signal. none: no alignment.",
    "Alignment/target": "Reference spectrum for alignment: median (default, robust), mean, or the most typical sample.",
    "Alignment/max shift":
        "Largest shift allowed (ppm). Default 0.02. Increase for pH-sensitive samples (citrate, histidine); "
        "too large may align the wrong peaks.",
    "Alignment/segment width": "Approximate icoshift segment width (ppm); boundaries are placed at spectral minima.",
    "Alignment/peak region": "Region containing the reference signal for 'peak' alignment.",
    "Normalisation/method":
        "Corrects for dilution / biomass differences between samples.\n"
        "pqn (default): probabilistic quotient normalisation, robust to large single changes.\n"
        "total: total area; reference: area of a region (internal standard); weight: by a metadata column "
        "(OD, dry weight); vector/max/median/quantile: alternatives; none: raw.",
    "Normalisation/reference region": "Region integrated for 'reference' normalisation (e.g. DSS at 0 ppm).",
    "Normalisation/weight column": "Metadata column with sample weight, OD600 or volume for 'weight' normalisation.",
    "Binning/method":
        "Divides spectra into buckets (features for statistics).\n"
        "uniform (default): equal width; optimized: boundaries moved to spectral minima (avoids splitting peaks); "
        "intelligent: adaptive widths; peaks: one bucket per peak; custom: your regions.",
    "Binning/width": "Bucket width in ppm. Default 0.01 (fine). 0.04 gives fewer, more robust features.",
    "Binning/slack": "Optimized/intelligent binning: how far boundaries may move (fraction of width) / split threshold.",
    "Binning/min size": "Minimum bucket size for intelligent binning (ppm).",
    "Binning/custom regions": "Regions for custom binning, e.g. '1.30-1.36, 3.02-3.05'.",
    "show aligned/normalised dataset": "Show the processed dataset (after alignment/normalisation) instead of raw processed spectra.",
    # ------------------------------------------------------------- identification
    "Peak picking/method": "threshold (default): local maxima above the threshold; derivative: also finds shoulders.",
    "Peak picking/threshold mode":
        "snr (default): threshold in multiples of the noise standard deviation; relative: fraction of the "
        "largest peak; absolute: intensity units.",
    "Peak picking/threshold":
        "Minimum peak height. Default 8 x noise. Lower (3-5) finds weak metabolites but more noise peaks; "
        "higher (15-30) keeps only strong, reliable peaks.",
    "Peak picking/min distance": "Minimum separation between peaks (Hz). Default 0.5. Larger merges close multiplet lines.",
    "Peak picking/prominence": "Minimum prominence (x noise) a peak must stand above its surroundings. Default 3.",
    "Peak picking/smoothing": "Savitzky-Golay smoothing window (points) before picking; 0 = off (default).",
    "Peak picking/exclude": "Regions ignored by peak picking (water, DSS).",
    "Peak-list matching":
        "Classic method: library multiplets are compared with the picked peak list (coverage, shift error, "
        "intensity ratios). Default on.",
    "Spectral-shape correlation":
        "New method: each compound's simulated multiplets are slid over the real spectrum and their line shapes "
        "correlated (independent of peak picking; separates look-alikes by fine structure). Default on.",
    "Targeted profiling (full-spectrum fit, Chenomx-like)":
        "Fits whole compound spectra to the sample (Chenomx-style) and reports concentrations (mM with an "
        "internal standard). Slower; default on.",
    "Methods/evidence fusion":
        "How the methods are combined into one confidence.\n"
        "calibrated (default): logistic model trained on standard mixtures - confidence approximates the "
        "probability of a correct identification. noisy-OR: older rule, ranks well but inflates confidences.",
    "Library/organism":
        "Restrict candidates to compounds occurring in this organism's metabolism (KEGG). Default: any. "
        "Choosing your organism removes many implausible candidates (higher precision).",
    "Library/sample type":
        "Restrict to metabolites typically observed in this sample type (urine, serum, culture media ...). "
        "Default: any. Very effective for biofluids.",
    "Library/solvent":
        "Use only reference spectra measured in this solvent. Default aqueous (D2O/H2O) - shifts in DMSO or "
        "CDCl3 differ and cause false matches.",
    "Library/sources": "Which libraries to search: BMRB (bundled) and HMDB / imported / in-house libraries.",
    "in-house standards only": "Search only the standards you measured yourself (MSI level-1 evidence).",
    "include predicted (DFT) entries": "Include BMRB theoretical (computed) spectra. Default on.",
    "Matching / tuning/tolerance scale":
        "Multiplies every multiplet's allowed shift tolerance (0.03 ppm, 0.05 pH-sensitive, 0.12 imidazole). "
        "Default 1. Increase (1.5-2) for poorly referenced or unusual-pH samples; decrease for strict matching.",
    "Matching / tuning/line tolerance":
        "How close an experimental peak must be to a predicted multiplet line (ppm). Default 0.004. "
        "Increase for broad lines / low field.",
    "Matching / tuning/min coverage":
        "Minimum fraction of a compound's protons whose multiplets must be found. Default 0.5. Higher = stricter.",
    "Matching / tuning/candidates":
        "Number of best peak-matching candidates passed to profiling. Default 120. More = slower, rarely better.",
    "Matching / tuning/singlet penalty":
        "Down-weights compounds identified only by few/simple signals: confidence x (1 - b^information). "
        "Default 0.7. Lower (0.3-0.5) favours singlet metabolites (formate, acetate, succinate); higher is stricter.",
    "Profiling/mode":
        "stepwise (default): greedy fit that only accepts compounds whose multiplets are all present (fewer false "
        "positives). nnls: joint non-negative least squares of all candidates.",
    "Profiling/line width":
        "Line width of the simulated templates (Hz). 0 = estimate automatically from DSS or strong peaks (default).",
    "Eliminate unsupported compounds":
        "After fitting, removes compounds whose signals are not backed by the data or are fully explained by "
        "other compounds. Default on.",
    "Profiling/min unique evidence":
        "Minimum fraction of a compound's protons in multiplets where it dominates the fit. Default 0.2.",
    "Quantitative reference/conc.":
        "Concentration of the internal standard (DSS/TSP) in mM. 0 = report relative amounts only. "
        "Set it to get absolute concentrations.",
    "Quantitative reference/protons": "Number of protons of the reference signal (DSS/TSP = 9).",
    "Quantitative reference/position": "Chemical shift of the reference signal (0.000 for DSS/TSP).",
    "Report/confidence":
        "Only compounds with at least this confidence are listed and labelled. Default 0.5; 0.8 = high confidence.",
    # ------------------------------------------------------------- quantification
    "Integration/method": "sum (default) or Simpson's rule for region integrals.",
    "local linear baseline": "Subtract a straight line between the region edges before integrating (recommended).",
    "absolute (internal standard)": "Convert integrals to mM using the standard region, its protons and concentration.",
    "Integration/standard from": "Start of the internal-standard region (ppm).",
    "Integration/standard to": "End of the internal-standard region (ppm).",
    "Integration/standard protons": "Protons of the internal standard signal (DSS/TSP = 9).",
    "Integration/standard conc.": "Internal standard concentration (mM).",
    "Deconvolution (selected sample, plot region)/line shape": "Lorentzian (default, NMR), Gaussian, or pseudo-Voigt.",
    "Deconvolution (selected sample, plot region)/lines": "Number of lines to fit; 0 = from peak picking.",
    "Deconvolution (selected sample, plot region)/start FWHM": "Starting line width for the fit (Hz).",
    "Calibration curve/table": "Table holding the measured signal (integrals, concentrations or bins).",
    "Calibration curve/feature": "Column (compound/region) to calibrate.",
    "Calibration curve/known conc. column": "Sample metadata column with the known (spiked) concentrations.",
    "Calibration curve/weighting": "none (default), 1/x or 1/x² weighting for heteroscedastic data.",
    "through origin": "Force the calibration line through zero.",
    # ------------------------------------------------------------- statistics
    "Data/table": "Feature table to analyse: bins, integrals, concentrations, or a loaded file.",
    "Data/subset by": "Analyse only samples whose metadata column has the values given below (e.g. medium = MOPS).",
    "Data/keep values": "Comma-separated values to keep for the subset column.",
    "Data/group column": "Metadata column defining the groups to compare.",
    "Data/group A": "Reference group (e.g. control); fold changes are B / A.",
    "Data/group B": "Comparison group (e.g. treated).",
    "Pre-treatment/normalise": "Extra row normalisation before statistics (usually none - already done for bins).",
    "Pre-treatment/transform": "log2 (default) makes intensities more symmetric; glog handles zeros; none = raw.",
    "Pre-treatment/scaling":
        "pareto (default, standard in NMR metabolomics), auto (unit variance - all features equal weight), "
        "range, vast, level, mean-centring or none.",
    "Univariate/test":
        "welch (default, unequal variances), student t, mannwhitney (non-parametric), paired / wilcoxon for paired samples.",
    "Univariate/correction":
        "Multiple-testing correction: fdr_bh (default, Benjamini-Hochberg), fdr_by, bonferroni, holm, none.",
    "Univariate/|log2FC| ≥": "Fold-change threshold for the volcano plot (1 = two-fold).",
    "Univariate/alpha": "Significance level (default 0.05).",
    "use adjusted p": "Use FDR-adjusted p values for significance (recommended).",
    "Multivariate/components": "Number of PLS / OPLS components. Default 2.",
    "Multivariate/permutations": "Number of label permutations for the PLS-DA validation test. Default 100 (more = slower, more precise p).",
    "Multivariate/x axis PC": "Principal component on the x axis.",
    "Multivariate/y axis PC": "Principal component on the y axis.",
    "label points": "Write sample names next to points.",
    "Multivariate/top N": "Number of features shown in heatmaps, boxplots and labels.",
    "Feature / time / STOCSY/feature": "Feature for ROC or time-trajectory plots.",
    "Feature / time / STOCSY/time column": "Metadata column with time points.",
    "Feature / time / STOCSY/STOCSY driver": "ppm of the driver peak for STOCSY.",
    "Run/analysis": "Choose the analysis / graph to produce.",
    # ------------------------------------------------------------- 2D
    "Experiment/2D data": "2D experiment to display (from the Samples list).",
    "Use TopSpin-processed 2rr (recommended)": "Use the TopSpin-processed 2D spectrum; otherwise process the raw ser file here.",
    "Experiment/apodization": "Window for both dimensions when processing raw 2D data (sine_squared default).",
    "Experiment/sine shift": "Sine-bell shift (0.5 = cosine bell, default).",
    "Display/start level": "Lowest contour level in multiples of the noise. Default 6; lower shows weaker peaks (and noise).",
    "Display/factor": "Ratio between successive contour levels. Default 1.4.",
    "Display/levels": "Number of contour levels.",
    "show negative contours": "Show negative peaks (red) - CH2 groups in edited HSQC.",
    "Peaks & matching/threshold": "2D peak picking threshold (x noise). Default 8.",
    "phase-insensitive peak picking": "Pick peaks on the magnitude envelope - use when the 2D spectrum is not perfectly phased.",
    "multiplicity-edited HSQC (CH2 negative)": "Require CH2 peaks to be negative and CH/CH3 positive when matching.",
    "auto-reference 1H/13C to the library":
        "Finds and corrects a global offset of the 1H and 13C axes (common for uncalibrated 13C). Default on.",
    "Peaks & matching/tol 1H": "1H tolerance for HSQC/TOCSY matching (ppm). Default 0.03.",
    "Peaks & matching/tol F1": "Indirect-dimension tolerance (13C ppm for HSQC). Default 0.5.",
    # ------------------------------------------------------------- library
    "Simulation/field": "Spectrometer frequency used to simulate library spectra.",
    "Simulation/line width": "Line width of the simulated library spectrum.",
    # ------------------------------------------------------------- quick batch
    "3. Quick options/Identify && quantify metabolites":
        "Identify and quantify metabolites in every sample (match + shape + profiling, calibrated confidence).\n"
        "Default: on. Needed for per-compound boxplots / volcano on compounds; off = statistics on spectral bins only "
        "(much faster).",
    "3. Quick options/DSS concentration":
        "Concentration of the DSS/TSP internal standard in the NMR tube.\n"
        "Default 0 = relative units (area per proton). Enter e.g. 0.5 mM to get absolute concentrations in mM.",
    "3. Quick options/statistics on":
        "compounds = concentrations of identified metabolites (targeted); bins = spectral buckets (untargeted).\n"
        "Default: compounds (falls back to bins if fewer than 2 compounds are quantified).",
    "3. Quick options/save to":
        "Optional folder: tables (CSV), every figure and the preset used are written here after the run.",
    # ------------------------------------------------------------- GC-MS
    "Peak detection/smoothing (scans)":
        "Savitzky-Golay smoothing of the TIC and ion traces before peak picking.\n"
        "Default 5 scans. Larger = fewer noise peaks but merged neighbours; 0 = off.",
    "Peak detection/baseline":
        "Baseline removed from every ion trace. tophat (default) = morphological opening, robust to column bleed "
        "drift; median = running median; none = raw.",
    "Peak detection/baseline window":
        "Width of the baseline filter. Default 30 s; must be several times wider than a peak.",
    "Peak detection/min S/N":
        "Minimum peak height relative to the TIC noise. Default 10. Lower finds trace compounds (more false peaks).",
    "Peak detection/min width":
        "Peaks narrower than this are treated as spikes. Default 0.6 s.",
    "Peak detection/Deconvolve co-eluting peaks":
        "AMDIS-like deconvolution: only ions whose own apex coincides with the peak apex and whose profile "
        "correlates with the model ion form the spectrum. Default on - cleaner spectra, better match factors.",
    "Peak detection/min ion correlation":
        "Correlation an ion profile needs with the model ion to be kept in the deconvolved spectrum. Default 0.8.",
    "Peak detection/ignore m/z":
        "Masses removed before detection and matching, e.g. 207, 281 (siloxane column bleed) or 73, 147 "
        "(TMS reagent ions, if they dominate). Default: none.",
    "Peak detection/RT window":
        "Only detect peaks inside this retention-time range (minutes), e.g. 4-25 to skip the solvent front.",
    "Retention index/RI system":
        "kovats = retention index from an n-alkane ladder (NIST, Golm, most libraries); fiehn = FAME-based "
        "Fiehn RI used by FiehnLib. Library RIs are only compared when the systems agree.",
    "Retention index/first alkane C":
        "Carbon number of the first alkane found by 'Detect alkanes in run' (e.g. C10).",
    "Identification and table/min match factor":
        "Lowest NIST-style match factor (0-999) accepted as an identification. Default 600; >800 = good, "
        ">900 = excellent.",
    "Identification and table/RI window":
        "Retention-index difference tolerated before the score is penalised (Kovats units). Default 20.",
    "Identification and table/Use retention index in scoring":
        "Combine spectrum and retention index (MSI level 2 when both agree). Default on when a ladder is set.",
    "Identification and table/min confidence":
        "Peaks below this confidence are aligned as 'unknown RT x' features instead of by name. Default 0.5.",
    "Identification and table/normalise areas":
        "none = raw areas; total = each run sums to 1; internal_standard = divide by the internal standard's "
        "area (e.g. ribitol), the usual GC-MS quantification.",
    "Identification and table/internal standard":
        "Name (part of) of the internal-standard feature used for 'internal_standard' normalisation.",

}


def help_for(group_title: str | None, label: str | None) -> str | None:
    if not label:
        return None
    label = label.strip()
    return HELP.get(f"{group_title}/{label}") or HELP.get(label)
