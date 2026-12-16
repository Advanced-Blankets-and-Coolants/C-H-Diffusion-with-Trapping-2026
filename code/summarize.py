"""Summary of a fit: convergence, posterior table, fit with 95% credible band, site breakdown. See GUIDE.md, Section 5.

Usage (paths relative to the current folder or to the package root):
    python code/summarize.py setups/<my_fit>.json [--burn STEPS] [--draws 200] [--dt 1]

Works for chains written by fit.py and for the stored PB-03 chains (e.g. setups/setup_A3_R5.json).
Writes runs/fit_<tag>/: summary.csv, summary.json, posterior_samples.csv, prediction.csv, convergence.png, fit.png, posteriors.png
"""
import sys, os, json, argparse
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("setup")
ap.add_argument("--burn", type=int, default=None, help="burn-in steps to discard (default: first third)")
ap.add_argument("--draws", type=int, default=200, help="posterior draws for the credible band (default 200)")
ap.add_argument("--dt", type=float, default=1.0, help="time step (s) of the reported predictions (default 1)")
args = ap.parse_args()
SETUP = os.path.abspath(args.setup) if os.path.isfile(args.setup) else args.setup
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, emcee
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import gt

cfg = gt.read_json(SETUP); tag = cfg["tag"]
lpost = gt.LogPost(cfg); data = lpost.data; mat = lpost.mat
df, l, ch, lp, burn = gt.load_posterior(cfg, args.burn)
nsteps, nw = lp.shape
out = os.path.join(gt.ROOT, "runs", f"fit_{tag}"); os.makedirs(out, exist_ok=True)
warn = []

# ---- convergence
thr = lp.max() - 15                                         # mode region: within 15 of the best log-posterior
reach = max(int(np.argmax(lp[:, w] > thr)) for w in range(nw)) if (lp > thr).any(axis=0).all() else None   # step by which every walker has reached it
if reach is None or (lp[-1] < thr).any():
    warn.append("some walkers are still far from the posterior mode at the last step: run more steps")
elif np.mean(lp[burn:] < thr) > 1e-3:
    warn.append("more than 0.1% of the post-burn-in samples are far from the posterior mode: run more steps")
elif reach >= burn:
    warn.append(f"the slowest walker reaches the mode at step {reach}, after the burn-in ({burn}): run more steps or raise --burn")
try:
    tau = float(np.max(emcee.autocorr.integrated_time(ch[burn:], tol=0)))
except Exception:
    tau = float("nan")
neff = (nsteps - burn) * nw / tau if np.isfinite(tau) else float("nan")
if np.isfinite(tau) and ((nsteps - burn) < 20 * tau or neff < 500):
    warn.append(f"post-burn-in chain ({nsteps - burn} steps, {neff:.0f} effective samples) is short compared with the "
                f"autocorrelation time ({tau:.0f} steps): intervals are approximate; run more steps")

# ---- posterior table
Tref = float(np.median(data["T"]))
D, Ks = gt.D_KS(df, Tref, mat["D0"])
full = pd.concat([df, gt.derived(df)], axis=1); full[f"D_at_{Tref:.0f}K"] = D; full[f"KS_at_{Tref:.0f}K"] = Ks
r = cfg["ranges"]; rows = []
logs = {"phi1_appm", "phi2_appm", "s_pct", "a_appm"}
for k in full.columns:
    v = full[k].values; q = np.percentile(v, [2.5, 50, 97.5])
    row = {"parameter": k, "unit": gt.UNITS.get(k, "m2/s" if k.startswith("D_") else "mol m-3 Pa-1/2" if k.startswith("KS") else ""),
           "median": q[1], "ci95_low": q[0], "ci95_high": q[2], "mean": v.mean(), "sd": v.std()}
    if k in r:
        a, b = r[k]; f = (np.log10 if k in logs else (lambda z: z))
        w = f(b) - f(a); frac = (f(q[2]) - f(q[0])) / w; row["prior_low"], row["prior_high"] = a, b
        row["ci95_fraction_of_prior"] = round(float(frac), 2)
        near = [s for s, hit in (("lower", f(q[0]) - f(a) < 0.05 * w), ("upper", f(b) - f(q[2]) < 0.05 * w)) if hit]
        row["at_prior_bound"] = " and ".join(near)
    rows.append(row)
tab = pd.DataFrame(rows); tab.to_csv(os.path.join(out, "summary.csv"), index=False)
thin = max(1, len(df) // 5000); df.iloc[::thin].to_csv(os.path.join(out, "posterior_samples.csv"), index=False)

# ---- posterior predictive (credible band of the model) at the reporting time step
rng = np.random.default_rng(3); idx = rng.choice(len(df), min(args.draws, len(df)), replace=False)
preds = [gt.predict(df.iloc[i][gt.PARAMS].to_dict(), data, mat, lpost.mode, args.dt, lpost.Ng) for i in idx]
stack = {k: np.array([p[k].values for p in preds]) for k in ["mobile", "trap1", "trap2", "pore", "total"]}
pred = data.copy()
for k, a in stack.items():
    pred[f"{k}_median"] = np.median(a, 0)
pred["total_ci95_low"], pred["total_ci95_high"] = np.percentile(stack["total"], [2.5, 97.5], 0)
pred["residual_appm"] = pred["total_median"] - pred["HC"]
pred.to_csv(os.path.join(out, "prediction.csv"), index=False)
mape = float(np.mean(np.abs(pred.residual_appm / pred.HC)) * 100); mae = float(np.mean(np.abs(pred.residual_appm)))
imax = int(np.argmax(l)); best = df.iloc[imax][gt.PARAMS].to_dict()
summary = {"tag": tag, "setup": os.path.relpath(SETUP, gt.ROOT) if SETUP.startswith(gt.ROOT) else SETUP,
           "data": cfg["data"], "mode": lpost.mode, "noise": lpost.noise, "steps": nsteps, "walkers": nw, "burn_in": burn,
           "slowest_walker_reaches_mode_at": reach, "autocorrelation_time": tau, "effective_samples": neff,
           "max_log_posterior": float(lp.max()), "MAP_parameters": best, "median_prediction_MAPE_pct": mape, "median_prediction_MAE_appm": mae,
           "prediction_dt_s": args.dt, "Tref_for_D_and_KS_K": Tref, "warnings": warn,
           "table": tab.replace({np.nan: None}).to_dict(orient="records")}
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)

# ---- figures
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in"})
fig, a = plt.subplots(figsize=(5, 2.6))
a.plot(lp, color="0.6", lw=0.3); a.plot(np.median(lp, 1), color="C0", lw=1.2); a.axvspan(0, burn, color="0.92", lw=0)
a.set_ylim(np.percentile(lp[burn:], 0.5) - 15, lp.max() + 3); a.set_xlabel("step"); a.set_ylabel("log-posterior")
a.set_title(f"{tag}: walkers (grey), median (blue), burn-in shaded", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(out, "convergence.png"), dpi=200); plt.close(fig)

xk = "P" if data.P.nunique() > 1 and data["T"].nunique() == 1 else "T" if data["T"].nunique() > 1 else "t"
xl = {"P": "H$_2$ pressure (Pa)", "T": "temperature (K)", "t": "step duration (s)"}[xk]
x = data[xk].values; o = np.argsort(x)
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
ax[0].fill_between(x[o], pred.total_ci95_low.values[o], pred.total_ci95_high.values[o], color="C0", alpha=0.25, lw=0, label="95% credible band")
ax[0].plot(x[o], pred.total_median.values[o], color="C0", label="posterior median")
ax[0].plot(x, data.HC, "ko", mfc="w", ms=4, label="data"); ax[0].set_xlabel(xl); ax[0].set_ylabel("H/C (appm)"); ax[0].legend(frameon=False)
ax[1].axhline(0, color="k", lw=0.6); ax[1].plot(x, pred.residual_appm, "o", color="C0", ms=4)
ax[1].set_xlabel(xl); ax[1].set_ylabel("median prediction - data (appm)")
bot = np.zeros(len(x))
for k, c, lab in [("pore", "0.8", "H$_2$ in pores"), ("mobile", "C9", "mobile H"), ("trap1", "C1", "Trap 1"), ("trap2", "C2", "Trap 2")]:
    v = pred[f"{k}_median"].values[o]; ax[2].fill_between(x[o], bot, bot + v, color=c, lw=0, label=lab); bot = bot + v
ax[2].plot(x[o], data.HC.values[o], "ko", mfc="w", ms=4); ax[2].set_xlabel(xl); ax[2].set_ylabel("H/C (appm), posterior medians"); ax[2].legend(frameon=False)
for a in ax:
    if xk == "P" and x.max() / max(x.min(), 1e-12) > 100:
        a.set_xscale("log")
fig.suptitle(f"{tag} ({lpost.mode}, Δt = {args.dt:g} s)", fontsize=9); fig.tight_layout(); fig.savefig(os.path.join(out, "fit.png"), dpi=200); plt.close(fig)

cols = ["phi1_appm", "phi2_appm", "phi_tot_appm", "ET", "dHS_H2", "ET_plus_dHS_half", "DH1", "DH2", "EDT1", "EDT2", "s_pct"] + (["a_appm"] if "a_appm" in full else [])
nc = 4; nr = int(np.ceil(len(cols) / nc)); fig, ax = plt.subplots(nr, nc, figsize=(10, 2.0 * nr))
for a, k in zip(ax.flat, cols):
    v = full[k].values; lg = k in logs or k == "phi_tot_appm"
    bins = np.logspace(np.log10(v.min()), np.log10(v.max()), 40) if lg else 40
    a.hist(v, bins=bins, color="C0", alpha=0.7); a.set_yticks([]); a.set_xlabel(f"{k} ({gt.UNITS.get(k, '')})")
    if lg:
        a.set_xscale("log")
    if k in r:
        a.axvspan(*r[k], color="0.9", zorder=-1)
    for qv, ls in zip(np.percentile(v, [2.5, 50, 97.5]), ["--", "-", "--"]):
        a.axvline(qv, color="k", lw=0.7, ls=ls)
for a in list(ax.flat)[len(cols):]:
    a.axis("off")
fig.suptitle(f"{tag}: marginal posteriors (grey band = prior range; lines = median and 95% interval)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(out, "posteriors.png"), dpi=200); plt.close(fig)

# ---- console report
print(f"\n{tag}: {nsteps} steps x {nw} walkers, burn-in {burn}; slowest walker at the mode from step {reach if reach is not None else '(not yet)'}; "
      f"autocorrelation time {tau:.0f} steps, ~{neff:.0f} effective samples")
print(f"median prediction (dt = {args.dt:g} s): mean absolute error {mae:.2f} appm ({mape:.1f}% of the data on average)\n")
for _, q in tab.iterrows():
    def f(v):
        return f"{v:.3g}" if abs(v) < 1e-3 or abs(v) >= 1e4 else f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
    b = q.get("at_prior_bound"); c = ""
    if isinstance(b, str) and b:
        c = f"   interval reaches the {b} prior bound" + (" (posterior ~ prior: not constrained)" if "and" in b else "")
    print(f"  {q['parameter']:<18s} {f(q['median']):>10s} [{f(q['ci95_low'])}, {f(q['ci95_high'])}] {q['unit']}{c}")
for w in warn:
    print("WARNING:", w)
print(f"\nfiles in {os.path.relpath(out)}")
