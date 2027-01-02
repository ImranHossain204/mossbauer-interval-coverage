# Interval coverage for hyperfine parameters in folded Mössbauer spectra

Code, archived spectra and result files for

> I. Hossain, M. K. Roly and A. Billah, *Interval coverage for hyperfine parameters in folded Mössbauer spectra*, manuscript in preparation for *Measurement Science and Technology* (2026).

The study asks how often least-squares intervals for ⁵⁷Fe hyperfine parameters contain the true value when spectra are acquired as on a constant-acceleration spectrometer (Poisson counts on 1,024 raw channels, linearly folded to 512). It covers the covariance induced by folding, finite absorber thickness, weakly populated second sites, and simulator-trained neural estimates, and applies the methods to archived spectra of annealed and Y-substituted LaFeO₃.

Repository: <https://github.com/ImranHossain204/mossbauer-interval-coverage>

## Contents

| Path | What it holds |
|---|---|
| `fold.py`, `gls.py` | The 1,024 → 512 fold, its covariance A diag(λ) Aᵀ, AR(p) generalised least squares (Yule–Walker, exact innovations, BIC order) |
| `simulator.py`, `models.py`, `forward.py` | Simulator (ranges of table 2); field-distribution (D) and two-site (T) models, thin and thick absorber; fitting with a linearly solved background |
| `make_datasets.py`, `gen_calib.py` | Simulated training, validation, test and calibration spectra from recorded seeds (table S1) |
| `prior_starts.py` | Coverage, thickness and calibration fits, all from six random starts (sections 3.3–3.5) |
| `raw_exchange.py`, `raw_benchmark.py` | Raw counts against folded spectra (section 3.2, supplementary section S2) |
| `bic_common.py`, `eval_profile.py` | BIC with one likelihood for both models (section 3.4); profile intervals (section 3.3) |
| `low_counts.py` | The test spectra again at low counts, paired with the main test, with the same starts and the same BIC (section 3.6, table S17) |
| `site_order.py` | Exchanged site labels, fits with ordered fields, weights without the off-diagonal terms of the fold covariance (section S8) |
| `eval_classical.py`, `report_rq.py`, `verify_rerun.py` | The fit used everywhere and fits started from the truth (sections S3, S4); fold points and new seeds (section 3.6) |
| `edge_check.py` | Rule of the archived folds for the first channel, and its effect on the coverage (section 2.1, supplementary section S7) |
| `noise_check.py` | Raw counts and fold noise (sections 2.2, 3.1, figure 1) |
| `real_week2.py`, `real_profiles.py`, `fit_real_week1.py` | Measured spectra: fits, likelihood profiles, source width (section 3.7, table 5, tables S11, S12) |
| `nets.py`, `train_all.py`, `eval_neural.py`, `neural_shift.py`, `eval_rq1.py`, `report_rq1.py`, `real_neural.py` | Neural networks and optimiser starts (supplementary sections S3, S6) |
| `provenance_check.py`, `read_real.py`, `priors.py`, `paths.py` | Provenance of the archived records (section 2.1), parsers, paths |
| `paper_results.py`, `make_tables.py`, `make_figures.py` | Every results table and figure of the paper and its supplement, from `results/` |
| `smoke_test.py` | Quick check that a checkout reproduces the paper |
| `spectra/` | Archived spectra: raw 1,024-channel counts, WMOSS folded exports (`ex.txt`) and WMOSS fit outputs, one folder per record |
| `results/` | Result files behind every table and figure |
| `tables/` | Tables 3–5 and S2–S17 as CSV, and `numbers_in_text.txt` with the main numbers quoted in the text |
| `figures/` | Figures 1–6, S1 and S2 (PDF and PNG) |
| `logs/` | Printed output of the robustness, new-seed and network runs |

Which file is behind what:

| In the paper | Computed from |
|---|---|
| Figure 1 | `results/noise_parts.npz` |
| Table 3, tables S2, S3 | `results/raw_exchange__*.npz`; the AR(p) and OLS columns from `results/rawbench__*.npz` |
| Figure 2, table S4 | `results/prior_starts__*.npz` |
| Figure 3 | `results/prior_starts__D_thick__*.npz`, `results/bic_common__*.npz`, `results/real_profiles.npy` |
| Table 4, figure 4, tables S6–S10 | `results/prior_starts__T_*.npz` |
| Table 5, figures 5, 6, tables S11, S12 | `results/real_week2.npy`, `results/real_profiles.npy` |
| Table S5 | `results/rq1__*.npz` |
| Profile intervals (section 3.3, table S15) | `results/profile_prior__T_thin__thin.npz` |
| Model chosen by BIC (section 3.4, table S16) | `results/bic_common__*.npz`, `results/prior_starts__D_*.npz` |
| Low counts (section 3.6, table S17) | `results/low_counts__*.npz` |
| Section S8 | `results/native__*.npz`, `results/ordered__*.npz`, `results/diag__*.npz` |
| Section S7, table S14 | `results/edge_archive.npz`, `results/edge__*.npz` |
| Section S4 | `results/D_*__thick__fold.npz`, `results/amax5__*.npz` |
| Table S13, figures S1, S2 | `results/neural_shift.npz`, `results/real_neural.npy` |
| Fold points and new seeds (section 3.6) | `logs/fp512.*`, `logs/new_seeds_*` |
| Network accuracy for the distribution model (section S6) | `logs/eval_neural_D.log` |

### Spectra

| Folder | Record | Use in the paper |
|---|---|---|
| `LaFeO3_600`, `LaFeO3_800` | raw counts + folded export | fitted; raw counts used for the Poisson check |
| `LaFeO3_1000` | folded export (the surviving file with the raw name holds the fold) | fitted |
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

`smoke_test.py` checks that the fold reproduces the archived folded spectra, that the raw counts are Poisson (dispersion 0.83–1.21, figure 1(c)), that the first test spectra regenerated from their seeds match the stored truths and refit to the stored estimates, and that `tables/` agrees with `results/`. It takes a few seconds, needs no simulated data set and ends with `SMOKE TEST PASSED`.

## Reproducing the paper

All scripts are run from the repository root. The files in `results/` are those behind the paper, so step 1 alone regenerates its tables and figures.

1. **Tables and figures**: `python make_tables.py`, `python make_figures.py`. The figures use Times New Roman, or Liberation Serif when it is not installed.
2. **Noise** (sections 2.2, 3.1): `python noise_check.py`; provenance of the records: `python provenance_check.py`.
3. **Raw counts against folded spectra** (section 3.2): `python raw_benchmark.py Dthin 200`, `Dthick 120`, `Tthin 200`, then `python raw_exchange.py` with the same arguments.
4. **Coverage, thickness and calibration** (sections 3.3–3.5): `python prior_starts.py`. The spectra are generated from their seeds, and every fit starts from six random draws.
5. **BIC with one likelihood** (section 3.4), needs the sets of step 8: `python bic_common.py D_thick 200`, `python bic_common.py D_thin 200`.
6. **Low counts** (section 3.6): `python low_counts.py`. **Site labels and weights** (section S8): `python site_order.py`. **Other fold points** (section 3.6): `python verify_rerun.py <cell> [n]` (cells `Dthin_thin`, `Dthick_thin`, `Dthick_thick`, `Tthin_thin`) with `MOSS_FP=512.0` or `512.5`; without it the script repeats the main cells with new seeds. `MOSS_NOTRUTH=1` fits the same spectra from six random starts (logs `*_prior_starts.log`).
   Profile intervals (section 3.3): `python eval_profile.py 150`. First folded channel (section S7): `python edge_check.py archive coverage`.
7. **Measured spectra** (section 3.7): `python real_week2.py`, `python real_profiles.py`, and `python real_neural.py` (needs the networks).
8. **Simulated sets** (about 214 MB in `data/`, not tracked): `python make_datasets.py` makes 24,000 training, 2,000 validation and 600 test spectra for each of the four generators. Steps 5, 9 and 10 read them.
9. **Fits started from the truth, amplitude bound** (sections S3, S4): `python eval_classical.py <generator> <analysis> fold [n]`, e.g. `python eval_classical.py D_thick thick fold 200`; `MOSS_AMAX=5 MOSS_TAG=amax5__ python eval_classical.py D_thin thick fold 150`.
10. **Networks** (section S6, table S5; needs PyTorch): `python train_all.py`, then `python eval_neural.py`, `python neural_shift.py`, `python eval_rq1.py <generator>`, `python report_rq1.py`. Networks are written to `models_w2/`; the trained ones are available from the corresponding author.

Environment variables: `MOSS_FP` (fold point, default 512.11), `MOSS_EDGE=periodic` (the rule of the archived folds for the first channel; the simulations of the paper use the default, `clamp`), `MOSS_BMIN` / `MOSS_BMAX` (range of the baseline counts), `MOSS_AMAX` (upper bound on the absorption amplitude, default 0.5), `MOSS_GSRC` (source line width in mm s⁻¹, default 0.12), `MOSS_TAG` (prefix of the result file), `MOSS_NOTRUTH=1` (six random starts instead of the truth and two).

The paper's runs used Python 3.13, NumPy 2.x, SciPy 1.x and Matplotlib 3.x on CPU; its tables and figures were written with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2. Fits are deterministic given the seeds, up to the tolerance of the optimiser; network training is not bit-reproducible across hardware.

## Licence

Code: MIT (`LICENSE`). Spectra, result files and figures: CC BY 4.0 (`LICENSE-DATA`).

## Citation

Please cite the paper (see `CITATION.cff`). The Dy-substituted series and the fold reconstruction it introduced are described in Hossain, Billah and Roly, *Hyperfine field trends and spectral model identifiability in nominal La₁₋ₓDyₓFeO₃*, submitted to *Physica B: Condensed Matter* (2026), with data at <https://doi.org/10.5281/zenodo.25741238>.

## Acknowledgements

The spectra were recorded at the Materials Science Division, Atomic Energy Centre, Dhaka, Bangladesh Atomic Energy Commission, on samples synthesised at the Department of Chemistry, Jagannath University. The original experimental programme was supported by the University Grants Commission of Bangladesh through Jagannath University.
