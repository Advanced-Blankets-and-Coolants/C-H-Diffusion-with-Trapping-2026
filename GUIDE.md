# Hydrogen in graphite with two trapping sites: guide to simulating scenarios and fitting data

This guide explains how to use the model code of the article "Diffusion-with-Trapping Model for Hydrogen Uptake in Graphite with Two Types of Trapping Sites and Bayesian Parameter Estimation" (J. Liu, A. Bhat, L. Vergari, University of Illinois Urbana-Champaign; referred to as PB-03 below) for two jobs:

- **Simulate a scenario:** predict hydrogen (tritium) uptake or release in graphite for any sequence of pressures, temperatures and durations. You can use parameters you choose, the best fit of an existing data set, or the full posterior of a fit, which propagates its uncertainty.
- **Fit data:** estimate the model parameters from measured uptake (isotherms, isobars, time series) by Bayesian inference, then check convergence and see which parameters the data constrain.

Section 8 gives the steps as checklists. Everything here was run and checked on 2026-12-16.

| I want to... | Command (run from the package's top folder, the one that holds `run_all.py`) | Section |
|---|---|---|
| install and check the code | `pip install -r requirements.txt`, then `python code/test_tools.py` | 2 |
| simulate a scenario | `python code/simulate.py scenarios/<file>.json --check-dt` | 4 |
| fit a data set | `python code/fit.py setups/<file>.json 4500` | 5 |
| summarize a fit (also a PB-03 fit) | `python code/summarize.py setups/<file>.json` | 5.5 |
| reproduce the PB-03 manuscript results | `python run_all.py` | README.md |

---

## 1. The model in one page

A graphite grain is a sphere of radius *R*. H2 in the pores is in equilibrium with the gas. At the grain surface, hydrogen dissolves as atoms following Sieverts' law. Inside the grain, the atoms diffuse and are trapped and detrapped at two site populations:

- **Trap 1:** deep sites (non-reconstructed edges, in-crystallite defects).
- **Trap 2:** shallower sites (reconstructed crystallite edges).

The measured H/C is the sum of four inventories: gas in the pores, mobile (dissolved) H, Trap 1 and Trap 2. The full description is in the PB-03 manuscript, Section 2. The equations that matter for using the code:

- Diffusion: D = D0 exp(−E_T / k_B T).
- Solubility: K_S = exp(ΔS_S / k_B) exp(−ΔH_S / k_B T), with ΔS_S fixed at −29.0 k_B per H2.
- Trapping rate constant: D / a², with a = 2.464×10⁻¹⁰ m.
- Detrapping rate constant: (D0 / a²) exp(−E_DT,i / 2k_B T), with E_DT,i = 2E_T + ΔH_S − ΔH_i (detailed balance).
- Pore gas: ideal gas in the total porosity.

### Parameters and units

Mixing per-H and per-H2 energies is the most common mistake, so check the units column.

| Name in files | Symbol | Unit | Meaning |
|---|---|---|---|
| `ET` | E_T | eV/H | activation energy of inter-crystallite diffusion (and of trapping) |
| `dHS_H2` | ΔH_S | eV/H2 | enthalpy of dissociative solution |
| `phi1_appm`, `phi2_appm` | φ1, φ2 | appm (H/C × 10⁶) | densities of Trap 1 and Trap 2 sites |
| `DH1`, `DH2` | ΔH1, ΔH2 | eV/H2 | trapping enthalpies relative to H2 gas (ΔH1 < ΔH2 by definition) |
| derived | E_T + ΔH_S/2 | eV/H | the energy combination a single isotherm constrains |
| derived | E_DT,1, E_DT,2 | eV/H2 | detrapping activation energies |

### Material inputs

These are fixed, not fitted.

| Name | Unit | PB-03 values |
|---|---|---|
| `R` (grain radius) | m | IG-110 1×10⁻⁵; A3 5×10⁻⁶ (also 5×10⁻⁵); POCO AXF-5Q 5×10⁻⁶ |
| `D0` | m²/s | IG-110 4.745×10⁻⁴; A3 4.0×10⁻⁶; POCO AXF-5Q 9.3×10⁻⁵ (Dolan, MIT PhD thesis 2020, Table 2.14) |
| `porosity` (total) | fraction | IG-110 0.223; A3 0.25; POCO AXF-5Q 0.20 |
| `rho_bulk` | kg/m³ | IG-110 1770; A3 1700; POCO AXF-5Q 1830 |

All isotopes are treated as H; the code has no isotope effects.

---

## 2. Getting the code and installing it

The code is in the GitHub repository **Advanced-Blankets-and-Coolants/C-H-Diffusion-with-Trapping-2026**:

```
git clone https://github.com/Advanced-Blankets-and-Coolants/C-H-Diffusion-with-Trapping-2026
cd C-H-Diffusion-with-Trapping-2026
pip install -r requirements.txt
python code/test_tools.py      # < 1 min; must end with "ALL PASS"
```

You need Python 3.10 or newer. numba compiles the solver the first time you use it, which takes about 10–20 s.

`test_tools.py` checks that the general tools give results identical to the code behind the PB-03 results. If it prints FAIL, do not use the tools until the cause is found.

---

## 3. What is in the folder

```
code/simulate.py      forward simulation of a scenario (Section 4)
code/fit.py           Bayesian fit of a data set (Section 5)
code/summarize.py     convergence check, posterior table and figures of a fit (Section 5.5)
code/gt.py            shared helpers (parameter names, data reading, predictions, posterior loading)
code/pm.py            solver: pm.sim (PB-03) and pm.sim_steps (general schedules)
code/test_tools.py    consistency checks
scenarios/            example scenario files
setups/               fit settings: the four PB-03 cases (setup_*.json) and two templates (example_fit_*.json)
data/                 data sets: IG110.csv, A3.csv (Wu et al. 2020), Causey1986.csv
chains/               posterior samples (the four PB-03 chains are tracked by git; new chains stay local)
runs/                 outputs of simulate.py and summarize.py (not tracked by git)
```

The other scripts in `code/` (`sample_*.py`, `figures_*.py`, `manuscript_values.py`, ...) reproduce the PB-03 manuscript. They are described in README.md; you do not need them for new work.

---

## 4. Simulating a scenario

### 4.1 Scenario file

A scenario is a JSON file, usually saved in `scenarios/`. Three examples are included.

**`example_IG110_whatif_trap1.json`** uses explicit material and parameters:

```json
{
 "name": "example_IG110_whatif_trap1",
 "material": {"R": 1e-5, "D0": 4.745e-4, "porosity": 0.223, "rho_bulk": 1770},
 "parameters": {"ET": 2.2, "dHS_H2": 0.517, "phi1_appm": 50.0, "phi2_appm": 134.9, "DH1": -4.682, "DH2": -2.1},
 "mode": "sequential",
 "dt": 1,
 "steps_csv": "data/IG110.csv",
 "x_axis": "P"
}
```

**`example_A3_soak_20Pa.json`** propagates the posterior of the A3 fit (shortened here):

```json
{
 "name": "example_A3_soak_20Pa",
 "setup": "setups/setup_A3_R5.json",
 "parameters": "posterior",
 "n_draws": 100,
 "mode": "sequential",
 "dt": 10,
 "steps": [{"P": 20, "T": 973, "t": 3600}, {"P": 20, "T": 973, "t": 7200}, "..."]
}
```

| Key | Required | Meaning |
|---|---|---|
| `name` | yes | run name; outputs go to `runs/sim_<name>/` |
| `steps` or `steps_csv` | yes | the schedule: a list of `{"P": Pa, "T": K, "t": s}`, or a CSV file with columns `P`, `T`, `t` (extra columns are ignored). An optional `dt` column or key sets the time step of each step. |
| `mode` | no (default `sequential`) | `sequential`: each step continues from the end of the previous one (one sample with a history). `independent`: each step starts from an empty grain (a fresh sample per step, as in Causey et al. 1986). |
| `parameters` | yes, unless `setup` is given | a dict of the six parameters (Section 1), `"map"` (best sample of the fit in `setup`), or `"posterior"` (`n_draws` random samples of that fit; the default when `setup` is given) |
| `setup` | for `"map"` and `"posterior"` | a fit setup (e.g. `setups/setup_A3_R5.json`); it supplies the material and the fitted chain |
| `material` | if there is no `setup` | `R`, `D0`, `porosity`, `rho_bulk`. With a `setup`, it can override `porosity` and `rho_bulk` only (see 4.2). |
| `n_draws`, `seed` | no (200, 3) | number of posterior samples and random seed |
| `dt` | no (1 s) | solver time step (s), see 4.4 |
| `Ng` | no (64) | radial nodes |
| `x_axis` | no | plot axis: `time`, `P`, `T` or `step` |
| `burn` | no | burn-in steps to discard from the chain (default: the first third) |

### 4.2 Choosing the parameters

- **`"posterior"`** is the default choice for predictions from a fit. Each draw is a parameter set consistent with the data, so the spread of the results shows what the data do not pin down. The output gives the median and the 95% interval of each inventory.
- **`"map"`** is the single best sample: quick, but it hides the uncertainty. Use it for profiles (`--profiles`), for exploring, or when the posterior is narrow.
- **An explicit dict** is for what-if studies and for literature parameters. You must also give `material`.

With `"map"` or `"posterior"`, `R` and `D0` cannot be changed. Uptake depends on D0 exp(−E_T/k_BT)/R², so a fit constrains E_T only for the R and D0 it used. For another grain size or D0, refit (Section 5).

### 4.3 Writing the schedule

- **Isotherm:** one step per pressure, same T, `sequential`.
- **Isobar with a fresh sample per temperature:** one step per T, `independent`.
- **Long exposure:** several steps at the same P and T with increasing durations (e.g. 1 h, 2 h, 3 h, 6 h, ..., 14 d). The results then show the uptake versus time.
- **Desorption or outgassing:** steps with `"P": 0` (vacuum at the grain surface) after loading steps, `sequential`.
- **Temperature ramp (TDS-like heating):** a staircase of short isothermal steps. `example_POCO_load_and_heat.json` loads POCO AXF-5Q at 0.66 Pa and 1473 K for 1.5 h, then heats in vacuum in 50-K steps of 10 min. Make the staircase finer until the result stops changing.

### 4.4 Run and checks

```
python code/simulate.py scenarios/example_A3_soak_20Pa.json --check-dt
python code/simulate.py scenarios/example_POCO_load_and_heat.json --check-dt --profiles
```

- `--check-dt` repeats the run with half the time step (best-fit or given parameters) and prints the largest change in total H/C. Keep it below about 1% of the peak value; otherwise lower `dt`. Time steps of 1–10 s were adequate in all the examples, including the 30-day A3 soak at dt = 10 s; try larger values for long runs only with this check.
- `--profiles` writes the radial profiles of mobile H and of the occupancy of each site at the end of every step (`profiles.csv`). It uses the given parameters, or the best fit when `parameters` is `"map"` or `"posterior"`.
- **Run time:** about 1.7 µs per solver time step with 64 nodes, so time ≈ 1.7 µs × (total duration / dt) × number of draws. The A3 example (30 days at dt = 10 s, 100 draws) takes about 45 s. The script prints the number of solver steps before it starts.

### 4.5 Outputs (`runs/sim_<name>/`)

- `results.csv`: one row per step with `P`, `T`, `t`, `elapsed_s` and the inventories `mobile`, `trap1`, `trap2`, `pore`, `total` (appm). With a posterior it also has `<inventory>_ci95_low` and `_high`. The `total` interval is the one to quote. The Trap 1 and Trap 2 intervals can be very wide when the data do not separate the two sites, and the component medians do not add up to the total median.
- `plot.png`: inventories versus time (or P, T) and the schedule.
- `scenario.json` (copy of the input), `dt_check.json`, `profiles.csv` (if requested).

### 4.6 What the examples give

| Scenario | Result |
|---|---|
| `example_A3_soak_20Pa` | A3 at 20 Pa and 973 K: 19 [15, 20] appm after 1 h, 80 [60, 84] appm after 1 day, plateau at 119 [82, 144] appm (median [95%]) after 5–8 days, almost all in the trapping sites. The wide lower bound comes from draws with weakly bound Trap 2 sites, which are only partly occupied at 20 Pa (Section 6). Halving dt changes the result by less than 0.001%. |
| `example_POCO_load_and_heat` | 12.6 appm loaded (10.6 Trap 1, 1.9 Trap 2). During heating, Trap 2 empties from about 1150 K, and part of its H is retrapped in Trap 1. Trap 1 empties from about 1350 K, and almost nothing is left after the 1723 K step. |
| `example_IG110_whatif_trap1` | IG-110 isotherm with 50 appm of Trap 1 sites instead of the best-fit 0.4 appm: 39.7 appm at 22 kPa, against 34.7 appm for the best fit (measured: 38.7 appm). |

---

## 5. Fitting a data set

### 5.1 Data file

Use a CSV file in `data/`, one row per measured point:

```
HC,P,t,T
9.56,256.8,300,973
18.98,524.7,300,973
```

| Column | Unit | Meaning |
|---|---|---|
| `HC` | appm | measured H/C of the sample (pore gas included; the model adds it) |
| `P` | Pa | H2 (or D2, T2) pressure during the step |
| `t` | s | duration of the step |
| `T` | K | temperature |
| `dt` | s (optional) | solver time step for that row |
| `err` | appm (optional) | experimental error: kept for plots, not used by the fit |

The rows must describe the experiment exactly:

- **Isotherm on one sample** (`mode: sequential`): rows in the order of the experiment, each starting from the end of the previous one. `t` is the time the sample spent at that pressure, not the instrument's equilibration criterion.
- **Separate samples per point** (`mode: independent`): one row per sample.
- **Several experiments on separate samples in one data set** cannot be mixed in one file yet. Fit them separately, or ask for a joint-fit option.

### 5.2 Setup file

Copy `setups/example_fit_A3.json` (isotherm) or `setups/example_fit_POCO.json` (independent samples), then change the `tag`, the `data` file, the material and the ranges.

| Key | Meaning |
|---|---|
| `tag` | name of the fit: chains go to `chains/chain_<tag>.npy` and summaries to `runs/fit_<tag>/`. Use a new tag for every new setup. |
| `data` | data file (Section 5.1) |
| `mode` | `sequential` or `independent` (Section 5.1) |
| `noise` | `relative` (residuals proportional to the data; fitted relative noise `s`) or `mixed` (variance a² + (s·HC)², for data spanning orders of magnitude or with values near zero; needs a range for `a_appm`) |
| `dt` | solver time step during sampling (s). PB-03 used 4 s for isotherms with 300-s steps and 10 s for 1.5-h steps. Check it afterwards (Section 5.5). |
| `R`, `D0`, `porosity`, `rho_bulk` | material inputs (Section 1) |
| `walkers`, `seed` | number of walkers (default: 4 per fitted parameter) and random seed |
| `ranges` | prior ranges: `ET`, `dHS_H2`, `phi1_appm`, `phi2_appm`, `DH1`, `DH2`, `s_pct` (and `a_appm` for mixed noise) |

### 5.3 Choosing the ranges

The ranges are both the priors (uniform for energies, log-uniform for site densities and noise) and the region where the walkers start. There is no pre-optimized starting point; this is a lab requirement, so that the result does not depend on a previous solution and others can reuse it.

Base each range on literature, and state why in the paper. The PB-03 ranges, with their motivation (manuscript Table 2):

| Parameter | Range | Basis |
|---|---|---|
| E_T | 1–3 eV/H | activation energies of inter-crystallite diffusion of H in graphite |
| ΔH_S | +0.5 to +4.5 eV/H2 | enthalpy of solution of atomic H in the graphite lattice estimated by Kanashenko (about +2.5 eV/H2) ± 2.0 eV/H2; dissolution is endothermic, and the negative literature values describe the overall uptake |
| ΔH1 | −4.8 to −4.2 eV/H2 | chemisorption enthalpies of Trap 1 sites |
| ΔH2 | −2.7 to −2.1 eV/H2 | chemisorption enthalpies of Trap 2 sites |
| φ1, φ2 | 0.1–700 appm | covers previous estimates and uptakes up to several hundred appm |
| s | 0.5–30% (0.5–50% for POCO) | relative noise of the data |
| a | 0.01–3 appm | absolute noise floor (mixed noise only) |

A parameter whose posterior fills its whole range is not constrained by the data. Widening its range then changes the answer, so report it as unconstrained (Section 5.6).

### 5.4 Running

```
python code/fit.py setups/my_fit.json 100            # test: under a minute; check that it runs and the log-posterior rises
python code/fit.py setups/my_fit.json 4500 --cores 4 # full run; resumes the chain from step 100
```

- A full run of 4500 steps takes about 20–25 min on one core for the PB-03 cases (about 10 ms per log-posterior evaluation). `--cores N` divides this roughly by N.
- 4500 steps is a starting point. If `summarize.py` warns that a walker reached the mode after the burn-in, run the same command with more steps: the chain resumes where it stopped (the PB-03 chains needed 13500 steps).
- The chain is saved every 250 steps. Running the command again with a larger number of steps resumes it.
- `fit.py` refuses to resume a chain whose setup or data file has changed, and refuses tags used by the PB-03 chains. Use a new tag.

### 5.5 Summary and convergence checks

```
python code/summarize.py setups/my_fit.json
```

It prints the posterior table and writes to `runs/fit_<tag>/`:

- `summary.csv` and `summary.json`: median, 95% interval, mean and SD of each parameter and derived quantity, with D and K_S at the median data temperature;
- `posterior_samples.csv`;
- `prediction.csv`: the fit at every data point, recomputed at `--dt` (default 1 s) with a 95% band;
- `convergence.png`, `fit.png`, `posteriors.png`.

Accept a fit only if:

1. **No WARNING is printed.** The script warns when a walker reaches the posterior mode only after the burn-in (the first third), when walkers are still far from the mode at the last step or more than 0.1% of the post-burn-in samples are far from it, or when there are fewer than about 500 effective samples. The fix is more steps.
2. **`convergence.png` shows all walkers flat after the shaded burn-in.**
3. **The fit at Δt = 1 s (`fit.png`, `prediction.csv`) matches the data** without systematic residual trends, or the trends are discussed. The PB-03 isotherms show some trend (under-prediction at the highest pressures).

`summarize.py` also works on the PB-03 chains. For example, `python code/summarize.py setups/setup_A3_R5.json` reproduces the A3 column of manuscript Table 3.

### 5.6 Reading the posterior

- **The table marks intervals that reach a prior bound.** "Lower and upper bound (posterior ~ prior)" means the data do not constrain that parameter.
- **A single isotherm constrains E_T + ΔH_S/2, not E_T or ΔH_S separately.** For A3: 1.90 [1.88, 1.92] eV/H. E_T and ΔH_S then trade off inside their ranges.
- **The total site density is constrained only when uptake fills a large part of the grain.** This was the case for A3 (126 [109, 155] appm) but not for IG-110, where the site density and E_T + ΔH_S/2 are correlated.
- **A single isotherm does not separate Trap 1 from Trap 2 or determine their enthalpies.** A temperature series does better: POCO gave Trap 1 at 12.8 [8.3, 15.6] appm.
- **E_T + ΔH_S/2 shifts by k_BT ln f when D0/R² changes by a factor f.** Values fitted with different D0 or R are therefore not directly comparable. The same holds for the step duration: a factor f in t shifts E_T by k_BT ln f.
- **E_DT,i inherits the width of the ΔH_i range** when ΔH_i is unconstrained. Report it as following from the prior, not as a measurement.

---

## 6. Limits on predictions

- **Temperature.** A fit at one temperature constrains E_T + ΔH_S/2 at that temperature only. Predictions at other temperatures depend on E_T and ΔH_S separately and on ΔH_1 and ΔH_2, which such a fit does not determine. Use `"posterior"` so that the bands show this. Expect wide bands and say that they come from the prior ranges.
- **Pressure.** Below the fitted pressure range, how full each site can get depends on its trapping enthalpy. At 973 K, Trap 1 sites (ΔH1 ≤ −4.2 eV/H2) are full at equilibrium even at 20 Pa. For Trap 2, the equilibrium occupancy is 0.95–0.999 at 22 kPa but 0.38–0.96 at 20 Pa across the ΔH2 range of −2.1 to −2.7 eV/H2 (model calculation). Low-pressure predictions therefore depend on ΔH2, which isotherms at 0.25–22 kPa do not constrain. The posterior bands include this, but only within the prior range. Check the occupancies with `--profiles`.
- **Time.** Fitted uptake rates assume that the step durations in the data file are right; an error in `t` shifts E_T (Section 5.6).
- **Material.** R, D0, porosity and density are inputs. Results for another grade need its own values and, normally, its own fit.
- **Physics not in the model:**
  - isotope effects (D0 is not rescaled for D or T);
  - molecular adsorption (a term linear in P);
  - grain-size distributions;
  - slow transport between grains or through closed pores;
  - Trap 1 filling through Trap 2;
  - surface-limited (recombination or adsorption) kinetics.

  ΔS_S is fixed. Treat results that depend on any of these as hypotheses.

---

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| first run pauses 10–20 s | numba compiles the solver once; later runs use the cache |
| `could not find valid starting points` | the ranges allow no valid model (e.g. DH1 ≥ DH2, or zero-width ranges); check `ranges` |
| `belongs to the PB-03 results` / `different setup` | use a new `tag` (Section 5.4) |
| `R and D0 cannot be changed` | the posterior is tied to its R and D0: refit (Section 4.2) |
| `--check-dt` asks to reduce dt | lower `dt` (globally or per step with a `dt` column) and rerun |
| `--cores N` fails to start worker processes | run the command from a terminal (not an interactive console), or use `--cores 1` |
| results differ slightly between two runs of the same fit | Monte Carlo noise, typically in the last digit of the medians; a different `seed` shows it |

---

## 8. Step-by-step checklists

### 8.1 Set up

1. Get the code (Section 2).
2. In the package's top folder, run `pip install -r requirements.txt`, then `python code/test_tools.py`. Do not go on unless it prints ALL PASS.

### 8.2 Simulate a scenario

1. Write the scenario as a schedule: P (Pa), T (K), duration (s) per step, `sequential` or `independent`, and the source of the parameters. For IG-110, A3 or POCO AXF-5Q, start from `"posterior"` of the matching PB-03 fit.
2. Write `scenarios/<name>.json` and run it with `--check-dt`. Lower `dt` until the check passes.
3. If T differs from the fitted temperature, or P is far outside the fitted range, read Section 6 and report the posterior band rather than the MAP alone.
4. Report:
   - the totals with their 95% interval at the times of interest;
   - the split between sites only if the posterior separates them;
   - the plot;
   - the files (results.csv, plot.png, scenario.json).

### 8.3 Fit data

1. Check where the data come from: units (H/C in appm, P in Pa, T in K), isotope, the step durations actually used, and whether the points come from one sample in sequence or from separate samples. Record the source in the setup `comment`.
2. Write `data/<name>.csv` and `setups/<name>.json` from a template. Take R, D0, porosity and density from the literature, stating the source; take the ranges from Section 5.3 unless there is a reason to change them, and state it. Never start the walkers from a previous best fit.
3. Run 100 steps as a test, then the full run (4500 steps or more). Then run `summarize.py`.
4. Apply the acceptance criteria of Section 5.5. If they fail, run more steps; do not lower the standard.
5. Report:
   - the posterior table as median [95% CI];
   - which parameters are constrained and which follow the prior (Section 5.6);
   - the derived E_T + ΔH_S/2 and E_DT,i with their caveats;
   - the fit figure, convergence and time-step checks.
   Label every number computed here as a model result, not a measurement.
6. Keep the PB-03 chains and setups unchanged. New chains stay local (git ignores them); keep the `runs/fit_<tag>/` folder and the setup together with the results.

### 8.4 Changing the code

`pm.sim` and the `sample_*.py`, `figures_*.py` and `manuscript_values.py` scripts produce the published results; do not change them. Extend `pm.sim_steps`, `gt.py` or the three tools instead. Rerun `python code/test_tools.py` and `python run_all.py --test` after any change. Commit to a branch, not to `main`.
