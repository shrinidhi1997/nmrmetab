# nmrmetab — methods

## 1. Data import
* Bruker raw (`fid`, `ser`) via nmrglue; the digital filter (GRPDLY / DECIM /
  DSPFVS) is removed. Processed TopSpin data (`pdata/N/1r,1i`, `2rr`) is read
  with its own axis (`OFFSET`, `SW_p`, `SF`).
* Varian/Agilent, JCAMP-DX (spectra and FIDs), NMRPipe, Magritek Spinsolve,
  two-column text/CSV.
* `find_experiments` walks any folder tree and classifies experiments from the
  pulse program (zg30, zgpr, noesypr1d, cpmg, hsqc*, hmbc*, cosy*, mlev/dipsi
  (TOCSY), noesy, roesy, jres, 13C).

## 2. 1D processing
* **Apodization**: exponential (`exp(-π·LB·t)`), Lorentz-to-Gauss (Bruker GM),
  shifted sine / sine² / cosine bells, Traficante.
* **Zero filling** to the next power of two × factor; **FT** with first-point
  scaling 0.5 and Bruker sign convention (verified against TopSpin `1r`,
  r = 1.000).
* **Phasing** (TopSpin sign convention; PHC1 pivot at the left edge):
  * `topspin` – reuse PHC0/PHC1 stored in `procs` (exact).
  * `peaks` (default automatic) – a running-median complex background is
    removed (this cancels the far-reaching dispersive tail of unsuppressed
    water), each strong line's phase is read at its sub-point centre where the
    dispersion component vanishes, and p0/p1 are fitted by robust circular
    regression; a first-order term is kept only if it explains the line phases
    clearly better (model selection).
  * `acme` (Chen et al. 2002), `entropy_minneg`, `max_real`, `peak_minima`.
* **Water**: optional convolution-difference time-domain filter (Marion et
  al. 1989) for spectra without presaturation.
* **Baseline**: arPLS (Baek 2015), ALS (Eilers 2005), airPLS (Zhang 2010) with a
  banded Whittaker solver; iterative Chebyshev polynomial on auto-detected
  signal-free points; SNIP; rolling median; Whittaker through noise points.
* **Referencing**: DSS/TSP/TMS singlet (sub-point parabolic peak), alanine /
  lactate / glucose doublets, formate, creatinine, custom target, or TopSpin's
  own referencing. A minimum SNR guards against referencing to noise; if the
  standard is absent the TopSpin referencing is used.

## 3. Dataset
* Interpolation to a common axis; **alignment**: icoshift-style segment
  cross-correlation with automatic segment boundaries at minima of the target
  (median / mean / most-correlated spectrum), global shift, or reference-peak.
* **Exclusion** regions (zeroed or dropped).
* **Normalisation**: PQN (Dieterle 2006), total area, reference region,
  vector, max, median, quantile, sample weight.
* **Binning**: uniform, adaptive intelligent binning (De Meyer 2008),
  optimized bucketing (Sousa 2013), peak-based, custom. Buckets integrate area.
* **Transforms / scaling** for statistics: log, log2, log10, glog, sqrt, cbrt;
  mean-centring, auto (UV), Pareto, range, VAST, level.

## 4. Reference library (BMRB-derived)
For each BMRB `bmse` entry: assigned shifts + covalent bonds → protons grouped
by parent heavy atom (diastereotopic pairs split, symmetric groups merged) →
*clusters* with exact nH, attached ¹³C shift and CH/CH₂/CH₃ type. Multiplet
lines come from the experimental transition list (heights normalised, Hz
offsets so they transfer across fields); otherwise a first-order binomial
pattern from the number of vicinal protons (marked `*`). Tolerances: 0.03 ppm,
0.05 ppm for pH-sensitive groups, 0.12 ppm for sp² CH next to ring nitrogen.
Entries without assignments are built from their peak lists with proton counts
distributed by multiplet area (tag `nH-estimated`). De-duplication keys on the
InChI connectivity + relative stereo (enantiomers merged, diastereomers kept).
E. coli flags come from KEGG pathway membership.

## 5. Identification
* **Peak matching**: per cluster, candidate shifts align each multiplet line
  with experimental peaks inside the tolerance; the shift with the largest
  matched line intensity is kept. Confidence =
  (0.4·coverage + 0.1·shift + 0.2·ratio)/0.7 × (1 − b^information), b = 0.7.
  *information* counts a singlet as 1 and each extra resolved line as 0.5.
  Weights were chosen by leave-one-standard-out grid search.
* **Targeted profiling**: templates = Lorentzian multiplets (area = nH) at the
  measured line width (DSS FWHM or median of strong peaks). Constrained greedy
  selection (see README) → joint bounded least squares (`scipy.lsq_linear`,
  sparse) with hat-function baseline → per-cluster re-shifting (3 iterations) →
  metrics: cluster support, explained fraction, local R², unique evidence, SNR,
  shift score → backward elimination. Concentration
  `C = A_compound / (A_ref / nH_ref) · C_ref`.
* **2D**: HSQC pair matching with elliptical tolerance (ΔH/tol_H)² + (ΔC/tol_C)² ≤ 1
  and optional edited-HSQC sign; TOCSY/COSY pairs from topology.
* **STOCSY** (Cloarec 2005) and STOCSY-assisted identification.
* **Library-based referencing** when no internal standard is present.
* **Fusion**: confidence = 1 − Π(1 − w_i c_i), match w = 1.0, profile 0.3,
  HSQC 0.8, TOCSY 0.6. MSI level 1 requires an in-house standard and ≥ 2
  orthogonal evidences; level 2 ≥ 0.8; level 3 ≥ 0.5; else 4.

## 6. Quantification
Region integrals (sum or Simpson, local linear baseline), internal-standard
concentrations, PULCON factor (NS, RG, P1, T), lineshape deconvolution
(Lorentzian/Gaussian/pseudo-Voigt + linear baseline, `least_squares`),
calibration (OLS / weighted 1/x, 1/x², optional origin) with LOD = 3.3 s/S and
LOQ = 10 s/S.

## 7. Statistics
Two-group (Welch, Student, Mann–Whitney, paired t, Wilcoxon) with fold change,
Cohen's d and BH/BY/Bonferroni/Holm; ANOVA/Kruskal with Tukey HSD; Shapiro
normality. PCA with Hotelling T² limit and Q residuals; PLS-DA (sklearn PLS,
stratified CV Q², CV accuracy, VIP, permutation p-values); OPLS-DA (Trygg &
Wold 2002) with S-plot; hierarchical clustering, k-means, ROC/AUC, random
forest importance, time-course summaries.
