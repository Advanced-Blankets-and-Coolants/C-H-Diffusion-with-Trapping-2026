"""Forward simulation of a scenario: any sequence of steps (pressure, temperature, duration), with fixed parameters or with
the full posterior of a fit. See GUIDE.md, Section 4.

Usage (paths relative to the current folder or to the package root):
    python code/simulate.py scenarios/<scenario>.json [--check-dt] [--profiles]

  --check-dt   repeat the run with half the time step (best-fit or given parameters) and report the largest change
  --profiles   also write radial profiles (mobile H and site occupancies) at the end of every step (single parameter set)

Writes runs/sim_<name>/: results.csv, plot.png, scenario.json (copy of the input), profiles.csv (with --profiles).
"""
import sys, os, json, time, argparse
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("scenario"); ap.add_argument("--check-dt", action="store_true"); ap.add_argument("--profiles", action="store_true")
args = ap.parse_args()
SCEN = os.path.abspath(args.scenario) if os.path.isfile(args.scenario) else args.scenario
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import gt

sc = gt.read_json(SCEN); name = sc["name"]
cfg = gt.read_json(sc["setup"]) if "setup" in sc else {}
override = sc.get("material", {})
mat = gt.material(cfg, override)
mode = sc.get("mode", "sequential"); dt = float(sc.get("dt", 1.0)); Ng = int(sc.get("Ng", 64))
steps = gt.read_steps(sc["steps"] if "steps" in sc else sc["steps_csv"])
par_spec = sc.get("parameters", "posterior" if cfg else None)
if par_spec is None:
    sys.exit("give 'parameters' (a dict of " + ", ".join(gt.PARAMS) + ") or a 'setup' whose posterior should be used")

draws = None
if isinstance(par_spec, dict):
    miss = [k for k in gt.PARAMS if k not in par_spec]
    if miss:
        sys.exit(f"parameters missing: {miss}")
    point = {k: float(par_spec[k]) for k in gt.PARAMS}; label = "given parameters"
else:
    if not cfg:
        sys.exit("'parameters': 'posterior' or 'map' needs a 'setup' with a fitted chain")
    if any(k in override and float(override[k]) != float(cfg[k]) for k in ("R", "D0")):
        sys.exit("R and D0 cannot be changed when using a fitted posterior: the fit constrains E_T + dH_S/2 for the R and D0 "
                 "of its setup (uptake depends on D0 exp(-E_T/kT)/R^2). Refit with the new R or D0 instead.")
    post, l, _, _, _ = gt.load_posterior(cfg, sc.get("burn"))
    point = post.iloc[int(np.argmax(l))][gt.PARAMS].to_dict(); label = "best fit (MAP)"
    if par_spec == "posterior":
        rng = np.random.default_rng(int(sc.get("seed", 3)))
        draws = post.iloc[rng.choice(len(post), min(int(sc.get("n_draws", 200)), len(post)), replace=False)][gt.PARAMS]
        label = f"posterior ({len(draws)} draws)"
    elif par_spec != "map":
        sys.exit("'parameters' must be a dict, 'posterior' or 'map'")

out = os.path.join(gt.ROOT, "runs", f"sim_{name}"); os.makedirs(out, exist_ok=True)
json.dump(sc, open(os.path.join(out, "scenario.json"), "w"), indent=1)
nmodel = float(np.sum(steps.t.values / (steps.dt.values if "dt" in steps else dt))) * (1 if draws is None else len(draws))
print(f"{name}: {len(steps)} steps, mode {mode}, dt {dt:g} s, {label}; {nmodel:.3g} solver time steps", flush=True)
t0 = time.time()

res = steps[["P", "T", "t"]].copy()
res["elapsed_s"] = np.cumsum(steps.t.values) if mode == "sequential" else steps.t.values
comps = ["mobile", "trap1", "trap2", "pore", "total"]
if draws is None:
    r = gt.predict(point, steps, mat, mode, dt, Ng, prof=args.profiles)
    pr, profs = r if args.profiles else (r, None)
    for k in comps:
        res[k] = pr[k].values
else:
    preds = [gt.predict(d.to_dict(), steps, mat, mode, dt, Ng) for _, d in draws.iterrows()]
    for k in comps:
        a = np.array([p[k].values for p in preds])
        res[k] = np.median(a, 0); res[f"{k}_ci95_low"], res[f"{k}_ci95_high"] = np.percentile(a, [2.5, 97.5], 0)
    if args.profiles:
        profs = gt.predict(point, steps, mat, mode, dt, Ng, prof=True)[1]
res.to_csv(os.path.join(out, "results.csv"), index=False)
print(f"done in {time.time() - t0:.0f} s", flush=True)

if args.profiles:
    rows = []
    phi = np.array([point["phi1_appm"], point["phi2_appm"]]) * 1e-6
    for i, (mesh, c, Tr) in enumerate(profs):
        for j in range(len(mesh)):
            rows.append({"step": i, "r_um": mesh[j] * 1e6, "r_over_R": mesh[j] / mesh[-1], "mobile_appm": c[j] * 1e6,
                         "occupancy_trap1": Tr[0, j] / phi[0], "occupancy_trap2": Tr[1, j] / phi[1]})
    pd.DataFrame(rows).to_csv(os.path.join(out, "profiles.csv"), index=False)

if args.check_dt:
    ref = gt.predict(point, steps, mat, mode, dt, Ng).total.values
    half = gt.predict(point, steps.drop(columns=["dt"], errors="ignore"), mat, mode,
                      (steps.dt.values / 2) if "dt" in steps else dt / 2, Ng).total.values
    dmax = float(np.max(np.abs(half - ref))); rel = dmax / max(float(np.max(np.abs(ref))), 1e-30)
    print(f"time-step check ({label if draws is None else 'best fit'}): halving dt changes the total H/C by at most "
          f"{dmax:.3g} appm ({100 * rel:.3f}% of its largest value)" + ("" if rel < 0.01 else "  -> reduce dt"), flush=True)
    json.dump({"dt": dt, "max_change_appm": dmax, "max_change_relative_to_peak": rel}, open(os.path.join(out, "dt_check.json"), "w"), indent=1)

# plot
xa = sc.get("x_axis", "time" if mode == "sequential" else ("T" if steps["T"].nunique() > 1 else "P"))
x = {"time": res.elapsed_s.values / 3600, "P": res.P.values, "T": res["T"].values, "step": np.arange(len(res))}[xa]
xl = {"time": "time (h)", "P": "H$_2$ pressure (Pa)", "T": "temperature (K)", "step": "step"}[xa]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for k, c, lab in [("total", "k", "total"), ("trap1", "C1", "Trap 1"), ("trap2", "C2", "Trap 2"), ("mobile", "C9", "mobile H"), ("pore", "0.6", "H$_2$ in pores")]:
    ax[0].plot(x, res[k], "o-" if len(x) < 40 else "-", color=c, ms=3, lw=1, label=lab)
if draws is not None:
    ax[0].fill_between(x, res["total_ci95_low"], res["total_ci95_high"], color="k", alpha=0.12, lw=0, label="total, 95% interval")
if xa == "time" and x.min() > 0 and x.max() / x.min() > 100:
    ax[0].set_xscale("log")
ax[0].set_xlabel(xl); ax[0].set_ylabel("H/C (appm)"); ax[0].legend(frameon=False, fontsize=7)
ax[0].set_title(f"{name}: {label}" + (" (lines: medians of each inventory)" if draws is not None else ""), fontsize=8)
a2 = ax[1]; tt = np.concatenate([[0], np.cumsum(steps.t.values)]) / 3600
a2.step(tt, np.concatenate([[steps["T"].values[0]], steps["T"].values]), where="pre", color="C3"); a2.set_ylabel("T (K), solid", color="C3")
a3 = a2.twinx(); a3.step(tt, np.concatenate([[steps.P.values[0]], steps.P.values]), where="pre", color="C0", ls="--"); a3.set_ylabel("P (Pa), dashed", color="C0")
a2.set_xlabel("time (h)" + ("" if mode == "sequential" else ", steps run independently"))
a2.set_title("schedule", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(out, "plot.png"), dpi=200); plt.close(fig)
last = res.iloc[-1]
print(f"end of last step: total {last.total:.4g} appm (Trap 1 {last.trap1:.4g}, Trap 2 {last.trap2:.4g}, mobile {last.mobile:.3g}, "
      f"pores {last.pore:.3g})" + (f"; total 95% interval [{last.total_ci95_low:.4g}, {last.total_ci95_high:.4g}]" if draws is not None else ""))
print(f"files in {os.path.relpath(out)}")
