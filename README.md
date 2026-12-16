# PB-03 model package: hydrogen uptake in graphite with two trapping sites

Code, input data, settings and posterior samples behind the results, tables and figures of the article "Diffusion-with-Trapping Model for Hydrogen Uptake in Graphite with Two Types of Trapping Sites and Bayesian Parameter Estimation" (J. Liu, A. Bhat, L. Vergari; submitted to the Journal of Nuclear Materials, December 2026): adsorption isotherms of IG-110 and A3 at 700 °C (Wu et al. 2020) and the POCO AXF-5Q temperature series (Causey et al. 1986). In this package, "PB-03" refers to this article: the PB-03 results, setups and chains are those reported in it.

The package is self-contained: all paths are relative to this folder.

**To simulate new scenarios or fit new data, see [GUIDE.md](GUIDE.md)** (tools `code/simulate.py`, `code/fit.py`, `code/summarize.py`; Section 9 below). This README describes how the PB-03 results were produced.

## 1. Requirements

Python 3.10 or newer and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

Versions used to produce the stored results: numpy 2.5.4, pandas 3.0.6, numba 0.68.1, emcee 3.1.6, matplotlib 3.11.2, scipy 1.18.1. numba is required; the solver is compiled on first use (about 10–20 s).

## 2. Quick start

From this folder (or from anywhere, giving the path to `run_all.py`):

| Command | What it does | Time (one core) |
|---|---|---|
| `python run_all.py --test` | Installation test: 30 sampling steps on a temporary copy of the A3 case; nothing stored is changed | ~1 min |
| `python run_all.py` | Rebuilds all figures and all manuscript numbers from the stored chains in `chains/` | ~5 min |
| `python run_all.py --resample` | Re-runs all posterior sampling from the parameter ranges (13500 steps per case), then rebuilds everything | ~2 h |
| `python run_all.py --resample --steps 4500` | Shorter re-sampling (check convergence, Section 6) | ~40 min |

`--resample` moves the existing chains to `chains_previous/<date_time>/` before sampling, so earlier results are never overwritten.

## 3. Folder contents

```
run_all.py            driver (Section 2)
requirements.txt
code/
  pm.py                    model and solver (Section 4); data loading and pore-gas term
  sample_isotherm.py       posterior sampling, one isotherm case
  sample_causey.py         posterior sampling, POCO AXF-5Q temperature series
  figures_isotherms.py     Figures 1–4 and S1–S4; writes results/D.npy
  figures_causey.py        Figure 5; POCO summary and validation; writes results/causey_vals.json
  check_timestep.py        Δt = 4 s vs 1 s check by importance reweighting; writes results/dtcheck.json
  manuscript_values.py     every number in the manuscript text and tables; writes results/vals.json
  simulate.py              forward simulation of any schedule of steps (GUIDE.md, Section 4)
  fit.py                   Bayesian fit of any uptake data set (GUIDE.md, Section 5)
  summarize.py             convergence, posterior table and figures of a fit (also works on the PB-03 chains)
  gt.py                    shared helpers of the three tools above
  test_tools.py            checks that the tools reproduce the PB-03 code exactly
data/
  IG110.csv, A3.csv     isotherms of Wu et al. 2020 (33 points each)
  Causey1986.csv        POCO AXF-5Q retention of Causey et al. 1986 (9 points)
setups/
  example_fit_A3.json, example_fit_POCO.json   templates for new fits (GUIDE.md)
  setup_IG110_R10.json  IG-110, grain diameter 20 µm (main text)
  setup_A3_R5.json      A3, grain diameter 10 µm (main text)
  setup_A3_R50.json     A3, grain diameter 100 µm (Supplementary Information)
  setup_Causey_A.json   POCO AXF-5Q, grain diameter 10 µm
scenarios/              example scenario files for simulate.py (GUIDE.md)
runs/                   outputs of simulate.py and summarize.py (not tracked by git)
chains/                 stored posterior samples (chain_<case>.npy, lnp_<case>.npy)
results/                stored outputs of the post-processing
figures/                stored figures (PNG 600 dpi and PDF)
```

Figure file names follow the manuscript numbering (`Fig1_…` to `Fig5_…`, `FigS1_…` to `FigS4_…`).

## 4. Model (summary; full description in the manuscript, Section 2)

- Spherical grain of radius R_g; atomic hydrogen dissolved in the grain diffuses with D = D0·exp(−E_T/k_BT) and is trapped and detrapped at two sites (Trap 1, Trap 2) with densities φ1, φ2.
- Surface condition: Sieverts' law, C_s = K_S·P^1/2, K_S = exp(ΔS_S/k_B)·exp(−ΔH_S/k_BT), with ΔS_S fixed at −1.25×10⁻³ eV/K per H (−29.0 k_B/H2).
- Trapping rate constant D/a², detrapping prefactor D0/a² (detailed balance, no trapping entropy), detrapping energy E_DT,i = 2E_T + ΔH_S − ΔH_i (per H2); a = 2.464×10⁻¹⁰ m.
- Numerics: finite volumes on a radial mesh graded towards the surface (64 nodes), backward Euler in time, trapping eliminated analytically, Newton iteration with the Thomas algorithm.
- Measured H/C = grain uptake + H2 gas in the pores, H/C_pore = 2·ε·P/(RT) / (ρ_bulk/M_C), with ε the total porosity and ρ_bulk the bulk density of the sample (setup keys `porosity` and `rho_bulk`, Section 6).
- Isotherms: each pressure step lasts 300 s at 973 K and starts from the end state of the previous step.
- POCO AXF-5Q: each temperature is simulated separately from an empty grain (0.66 Pa, 5400 s; 16 h at 1373 K and 66 Pa at 1473 K for the two validation points).

## 5. Input data

- `IG110.csv`, `A3.csv`: columns `HC` (measured H/C, appm), `P` (Pa), `t` (s, step duration), `T` (K), `err` (experimental error bar, appm, plotted in the figures but not used in the fits). Source: Wu et al., J. Nucl. Mater. 528 (2020) 151802, Supplementary Material, sheet "1 Hydrogen Uptake"; error bars computed as H/C × (volume error / volume) from the same sheet.
- `Causey1986.csv`: columns `HC` (D/C, appm), `P` (Pa), `t` (s), `T` (K). Source: Causey, Baskes, Wilson, J. Vac. Sci. Technol. A 4 (1986) 1189.

## 6. Settings and how to change them

Each `setups/setup_<case>.json` contains everything the sampler and the post-processing need:

| Key | Meaning |
|---|---|
| `tag` | case name; chains are written to `chains/chain_<tag>.npy` and `chains/lnp_<tag>.npy` |
| `data` | data file in `data/` (`IG110`, `A3` or `Causey1986`) |
| `R` | grain radius (m) |
| `D0` | diffusion prefactor (m²/s): IG-110 4.745×10⁻⁴ (mean of ISO-88 and ISO-880U), A3 4.0×10⁻⁶ (HTGR matrix), POCO AXF-5Q 9.3×10⁻⁵; Dolan, PhD thesis, MIT 2020, Table 2.14 |
| `porosity` | total porosity (fraction): IG-110 0.223, A3 0.25, POCO AXF-5Q 0.20 |
| `rho_bulk` | bulk density (kg/m³): IG-110 1770, A3 1700, POCO AXF-5Q 1830 |
| `walkers`, `seed`, `dt` | number of walkers, random seed, time step during sampling (s) |
| `ranges` | parameter ranges; they are both the prior bounds and the region in which the walkers start (uniform for energies, log-uniform for site densities and noise). `ET` (eV/H), `dHS_H2` (eV/H2), `phi1_appm`, `phi2_appm`, `DH1`, `DH2` (eV/H2), `s_pct` (relative noise, %), `a_appm` (absolute noise floor, POCO only) |

No pre-optimised starting point is used: the only inputs of the estimation are these settings. The figure labels of the isotherm cases are set in `LABELS` near the top of `code/figures_isotherms.py`.

To sample one case by hand (from the package root):

```
python code/sample_isotherm.py setups/setup_A3_R5.json 13500
python code/sample_causey.py setups/setup_Causey_A.json 13500
```

A run resumes an existing chain with the same `tag` up to the requested number of steps; to start over, move or delete `chains/chain_<tag>.npy` and `chains/lnp_<tag>.npy`, or give the case a new `tag`.

Convergence: the first third of each chain is discarded as burn-in. The PB-03 chains have 13500 steps: with 4500 steps, one walker of the A3 (d = 10 µm) and POCO chains reached the posterior mode only after the burn-in. `manuscript_values.py` prints a WARNING if a walker reaches the posterior mode (log-posterior within 15 of the maximum) only after the burn-in, or if more than 0.1% of the post-burn-in samples are outside that region (run more steps), or if a statement made in the manuscript text no longer holds for new results. Figures 1 and S1 show the log-posterior of all walkers.

## 7. Stored chains

- Isotherm chains (`IG110_R10`, `A3_R5`, `A3_R50`; 13500 steps × 28 walkers) are stored in the coordinates used by the sampler: (E_T + ΔH_S, ΔH_S, log10(φ1 + φ2), log10(φ1/φ2), ΔH1, ΔH2, log10 s), with ΔH_S and E_T in eV/H and φ as fractions (not appm). `conv()` in `code/figures_isotherms.py` converts them to (E_T, ΔH_S, log10 φ1, log10 φ2, ΔH1, ΔH2, log10 s); `load(tag)` returns the converted samples after burn-in.
- The POCO chain (`Causey_A`; 13500 steps × 32 walkers) is stored directly as (E_T, ΔH_S, log10 φ1, log10 φ2, ΔH1, ΔH2, log10 s, log10 a), same units.
- Sampling uses Δt = 4 s for the isotherms; all reported predictions use Δt = 1 s (`check_timestep.py` quantifies the difference).

## 8. Outputs

- `figures/`: Figures 1–5 and S1–S4 of the manuscript.
- `results/vals.json`: every number quoted in the manuscript text and in Tables 3–5 and S1, as formatted strings, keyed by case (`IG_`, `A3_`, `AL_` = A3 with 100-µm grains, `C_` = POCO) and quantity.
- `results/causey_vals.json`, `results/dtcheck.json`, `results/D.npy`: intermediate results used by `manuscript_values.py`.

Results of a re-run differ slightly from the stored ones (Monte Carlo sampling noise), typically in the last digit of the reported medians and interval bounds.

## 9. General tools

`code/simulate.py`, `code/fit.py` and `code/summarize.py` use the same solver through `pm.sim_steps`, which accepts a different pressure, temperature and duration for every step and can start each step from the previous state (`sequential`) or from an empty grain (`independent`). `pm.sim` and the PB-03 scripts are unchanged. `python code/test_tools.py` checks that `sim_steps` gives bit-identical results to `sim` and to the POCO runs, and that the log-posterior of `fit.py` equals those of `sample_isotherm.py` and `sample_causey.py`. Usage: [GUIDE.md](GUIDE.md).

## 10. License and citation

The code is released under the MIT License (see [LICENSE](LICENSE)). Citation metadata (authors, affiliations, ORCIDs) are in [CITATION.cff](CITATION.cff).
