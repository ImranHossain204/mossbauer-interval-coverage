# Interval coverage for hyperfine parameters in folded Mössbauer spectra

Code, archived spectra and result files for

> I. Hossain, M. K. Roly and A. Billah, *Interval coverage for hyperfine parameters in folded Mössbauer spectra*, manuscript submitted to *Measurement Science and Technology* (2026).

The study asks how often least-squares intervals for ⁵⁷Fe hyperfine parameters contain the true value when spectra are acquired as on a constant-acceleration spectrometer (Poisson counts on 1,024 raw channels, linearly folded to 512). It covers the covariance induced by folding, finite absorber thickness, weakly populated second sites, and simulator-trained neural estimates, and applies the methods to archived spectra of annealed and Y-substituted LaFeO₃.

Repository: <https://github.com/ImranHossain204/mossbauer-interval-coverage>

## Contents

| Path | What it holds |
|---|---|
| `fold.py`, `gls.py` | The 1,024 → 512 fold, its covariance A diag(λ) Aᵀ, AR(p)-GLS (Yule–Walker, exact innovations, BIC order) |
| `simulator.py`, `models.py`, `forward.py` | Acquisition-pipeline simulator; distribution (D) and two-sextet (T) models, thin and thick absorber; fitting with variable projection |
| `make_datasets.py`, `gen_calib.py` | Simulated training / validation / test sets and the separate calibration sets (seeds as in table 3 of the paper) |
| `eval_classical.py`, `eval_profile.py`, `raw_benchmark.py`, `bic_common.py`, `verify_rerun.py` | Coverage studies (sections 3.2–3.4, 3.6) |
| `calib_conditional.py`, `calib_factors.py`, `calib_bin_table.py` | Recalibration of second-site intervals (section 3.5, table 6) |
| `nets.py`, `train_all.py`, `eval_neural.py`, `neural_shift.py`, `prior_shift.py`, `eval_rq1.py`, `report_rq1.py` | Neural estimators, their coverage and prior shifts (section 3.7, appendix A) |
| `real_week2.py`, `real_thickness.py`, `real_neural.py`, `fit_real_week1.py` | Analysis of the archived spectra (section 3.8, table 7) |
| `noise_check.py`, `provenance_check.py`, `read_real.py`, `priors.py` | Raw-count checks, provenance of the archived records, parsers |
| `report_rq.py`, `make_figures.py`, `make_figures2.py` | Tables and figures from `results/` |
| `smoke_test.py` | One-minute check that a checkout reproduces the paper |
| `spectra/` | Archived spectra: raw 1,024-channel counts, WMOSS folded exports (`ex.txt`) and WMOSS fit outputs, one folder per record |
| `results/` | Result files behind every table and figure |
| `figures/` | The paper's figures (PNG and PDF) |
| `logs/` | Run logs of the review-round, robustness and verification runs |

### Spectra

| Folder | Record | Use in the paper |
|---|---|---|
| `LaFeO3_600`, `LaFeO3_800` | raw counts + folded export | fitted; raw counts used for the Poisson check |
| `LaFeO3_1000` | folded export (the raw file was overwritten by a copy of the fold) | fitted |
| `LaFeO3_1200` | folded export under the 1200 °C label holds the 1000 °C counts re-folded at FP 512.34 (not used); `LFO 1200.txt` is the raw 1200 °C record, folded and fitted here | raw file fitted |
| `La0.875Y0.125FeO3`, `La0.75Y0.25FeO3` | raw counts + folded export | fitted |
| `La…Dy…FeO3` (four) | raw counts + folded export | used only to test the noise model; the Dy series is analysed in Hossain et al. (submitted to *Physica B*), data at <https://doi.org/10.5281/zenodo.25741238> |

Room-temperature transmission spectra, VT400 constant-acceleration spectrometer, nominal 50 mCi ⁵⁷Co/Rh source; fold point 512.11, 0.04476 mm s⁻¹ per channel, zero velocity at channel 254.06 (header values). No calibration standard, absorber thickness or source line width was recorded. Section 2.1 and table 1 of the paper give the provenance of each record. The WMOSS settings files (`*.spi`, `hq.po`) are kept as found in the archive.

## Installation

Python ≥ 3.10.

```bash
git clone https://github.com/ImranHossain204/mossbauer-interval-coverage
cd mossbauer-interval-coverage
pip install -r requirements.txt
python smoke_test.py
```

`smoke_test.py` checks that the fold reproduces the archived folded spectra, that the raw counts are Poisson (dispersion 0.83–1.21, figure 1c), and that the first test spectra regenerated from their seeds match the stored truths and refit to the stored estimates. It needs no simulated data set and ends with `SMOKE TEST PASSED`.

## Reproducing the paper

All scripts are run from the repository root. The result files in `results/` are those used in the paper, so tables and figures can be regenerated without the simulations (steps 5–6 for the simulated sets need the data sets of step 1).

1. **Simulated sets** (about 214 MB in `data/`, not tracked):
   `python make_datasets.py` — four generators, 24,000 / 2,000 / 600 spectra each.
   `python gen_calib.py T_calib_thin 1500` and `python gen_calib.py T_calib_thick 800` — calibration sets (fresh seeds, never used for testing).
2. **Coverage under the correct and the wrong model** (sections 3.3–3.4):
   `python eval_classical.py <generator> <analysis> <noise> [n]`, e.g. `python eval_classical.py D_thick thin fold 300`.
   Generators `D_thin D_thick T_thin T_thick`; analysis `thin` or `thick`; noise `fold` or `indep`.
   Truth-free starts: `MOSS_NOTRUTH=1 MOSS_TAG=notruth__ python eval_classical.py …`.
   Amplitude bound: `MOSS_AMAX=5 MOSS_TAG=amax5__ python eval_classical.py D_thin thick fold 150`.
   Profile intervals: `python eval_profile.py T_thin thin 150`.
3. **Raw versus folded** (section 3.2): `python raw_benchmark.py Dthin 200`, `Tthin 200`, `Dthick 120`.
4. **BIC with an identical likelihood** (section 3.4): `python bic_common.py D_thick 200`, `python bic_common.py D_thin 200`.
5. **Recalibration** (section 3.5): fit the calibration sets with `python eval_classical.py T_calib_thin thin fold 1500` and `python eval_classical.py T_calib_thick thick fold 800`, then `python calib_conditional.py thin`, `python calib_conditional.py thick`, then `python calib_bin_table.py`.
6. **Robustness** (section 3.6): `python verify_rerun.py <cell> [n]` (cells such as `Dthin_thin`, `Tthin_thin`, `Dthick_thick`) with `MOSS_FP=512.0` or `512.5` (fold point), or `MOSS_BMIN=5e4 MOSS_BMAX=2.5e5` (count level).
7. **Networks** (section 3.7, appendix A; needs PyTorch): `python train_all.py`, then `python eval_neural.py`, `python neural_shift.py`, `python eval_rq1.py <generator>`, `python report_rq1.py`. Networks are written to `models_w2/`.
8. **Archived spectra** (section 3.8, table 7): `python real_week2.py`, `python real_thickness.py`, `python real_neural.py` (needs the networks).
9. **Tables and figures**: `python report_rq.py`, `python make_figures.py`, `python make_figures2.py`.

Environment variables: `MOSS_FP` (fold point, default 512.11), `MOSS_BMIN` / `MOSS_BMAX` (baseline-count prior), `MOSS_AMAX` (upper bound on the absorption amplitude, default 0.5), `MOSS_GSRC` (source FWHM in mm s⁻¹, default 0.12), `MOSS_TAG` (prefix of the result file), `MOSS_NOTRUTH=1` (six prior-draw starts, no truth start).

The paper's runs used Python 3.13, NumPy 2.x, SciPy 1.x and Matplotlib 3.x on CPU. Fits are deterministic given the seeds; network training is not bit-reproducible across hardware.

## Licence

Code: MIT (`LICENSE`). Spectra, result files and figures: CC BY 4.0 (`LICENSE-DATA`).

## Citation

Please cite the paper (see `CITATION.cff`). The Dy-substituted series and the fold reconstruction it introduced are described in Hossain, Billah and Roly, *Hyperfine field trends and spectral model identifiability in nominal La₁₋ₓDyₓFeO₃*, submitted to *Physica B: Condensed Matter* (2026), with data at <https://doi.org/10.5281/zenodo.25741238>.

## Acknowledgements

The spectra were recorded at the Materials Science Division, Atomic Energy Centre, Dhaka, Bangladesh Atomic Energy Commission, on samples synthesised at the Department of Chemistry, Jagannath University. The original experimental programme was supported by the University Grants Commission of Bangladesh through Jagannath University.
