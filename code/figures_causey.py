"""Figure 5 (POCO AXF-5Q) from the stored chain, posterior summary and validation against the two unfitted observations;
writes results/causey_vals.json. Usage: python code/figures_causey.py setups/setup_Causey_A.json 0. See README.md."""
import numpy as np, emcee, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import pm, figures_isotherms as F, sample_causey as C
from matplotlib.ticker import NullFormatter, LogLocator
OI = F.OI; OUT = F.OUT; Tk = C.df["T"].values; y = C.y
ch = np.load("chains/chain_Causey_A.npy"); lp = np.load("chains/lnp_Causey_A.npy"); burn = ch.shape[0]//3; f = ch[burn:].reshape(-1, 8); lf = lp[burn:].reshape(-1)
try: tau = emcee.autocorr.integrated_time(ch[burn:], quiet=True)
except Exception: tau = np.full(8, np.nan)
rng = np.random.default_rng(1); dr = f[rng.choice(len(f), 150, replace=False)]
parts = np.array([[C.run_one(x[:6], 0.66, 5400.0, T, 10.0, parts=True) for T in Tk] for x in dr]); tot = parts.sum(axis=2) + C.PORE
b = np.percentile(tot, [2.5, 50, 97.5], axis=0); pm_ = np.median(parts, axis=0)
pg = lambda P, T: float(pm.pore_HC(P, T, C.cfg['porosity'], C.cfg['rho_bulk']))
ratio = np.array([(C.run_one(x[:6], 66.0, 5400.0, 1473.0, 10.0) + pg(66.0, 1473.0))/(C.run_one(x[:6], 0.66, 5400.0, 1473.0, 10.0) + pg(0.66, 1473.0)) for x in dr])
h16 = np.array([C.run_one(x[:6], 0.66, 57600.0, 1373.0, 30.0) + pg(0.66, 1373.0) for x in dr])
def q(x, n=2): p = np.percentile(x, [50, 2.5, 97.5]); return f"{p[0]:.{n}f} [{p[1]:.{n}f}, {p[2]:.{n}f}]"
ET, dH = f[:, 0], f[:, 1]
print(f"steps {ch.shape[0]} tau max {np.nanmax(tau):.0f} n_eff ~ {(ch.shape[0]-burn)*ch.shape[1]/np.nanmax(tau):.0f} max lnpost {lf.max():.2f}")
for k, v, n in [("phi1", 1e6*10**f[:, 2], 1), ("phi2", 1e6*10**f[:, 3], 1), ("DH1", f[:, 4], 2), ("DH2", f[:, 5], 2), ("ET", ET, 2), ("dHS_H2", 2*dH, 2), ("ET+dHS/2", ET + dH, 2),
                ("EDT1", 2*(ET + dH) - f[:, 4], 2), ("EDT2", 2*(ET + dH) - f[:, 5], 2), ("s%", 100*10**f[:, 6], 1), ("a appm", 10**f[:, 7], 2)]: print(f"{k:>9}: {q(v, n)}")
print("ratio 66/0.66 Pa 1473 K:", q(ratio), "| 16 h 1373 K:", q(h16, 1), "| median-band MAE %.2f appm" % np.mean(np.abs(b[1] - y)), "| mobile max %.4f appm" % pm_[:, 0].max(), "| parts 1474 K", np.round(pm_[5], 2))
import json
P3 = lambda x: [float(v) for v in np.percentile(x, [50, 2.5, 97.5])]
json.dump(dict(phi1=P3(1e6*10**f[:, 2]), phi2=P3(1e6*10**f[:, 3]), DH1=P3(f[:, 4]), DH2=P3(f[:, 5]), ET=P3(ET), dHS=P3(2*dH), ES=P3(ET + dH), EDT1=P3(2*(ET + dH) - f[:, 4]), EDT2=P3(2*(ET + dH) - f[:, 5]),
               s=P3(100*10**f[:, 6]), a=P3(10**f[:, 7]), ratio=P3(ratio), h16=P3(h16), mae=float(np.mean(np.abs(b[1] - y))), mobmax=float(pm_[:, 0].max()), taumax=float(np.nanmax(tau)),
               neff=float((ch.shape[0]-burn)*ch.shape[1]/np.nanmax(tau)), maxlp=float(lf.max()), steps=int(ch.shape[0])), open("results/causey_vals.json", "w"))
T1C, T2C = F.OCC[0][0], F.OCC[1][0]; POCO = "0.25"                   # trap colours as in Figure 3; POCO in grey (blue/vermillion are IG-110/A3)
fig = plt.figure(figsize=(7.0, 6.1)); sf_top, sf_bot = fig.subfigures(2, 1, height_ratios=[2.8, 3.3], hspace=0.02)   # one figure file: (a)-(b) on top, (c)-(i) below
ax = sf_top.subplots(1, 2, gridspec_kw=dict(wspace=0.28))
ax[0].fill_between(Tk, b[0], b[2], color=POCO, alpha=0.18, lw=0, label="95% credible band"); ax[0].plot(Tk, b[1], color=POCO, lw=1.2, label="Posterior median")
ax[0].plot(Tk, y, "o", ms=3.4, mfc="white", mec="k", mew=0.7, label="Experiment", zorder=5)
ax[0].plot([1373], [16.0], "s", ms=4, mfc="k", mec="k", mew=0.9, label="16 h, 1373 K (not fitted)", zorder=5)
ax[0].plot([1473], [13.18], "^", ms=4.5, mfc="k", mec="k", mew=0.9, label="66 Pa, 1473 K (not fitted)", zorder=5)
ax[0].set_xlabel("Temperature (K)"); ax[0].set_ylabel("[H/C] (appm)"); ax[0].set_ylim(0, 30); ax[0].legend(loc="upper left", fontsize=7.5)
st = ax[1].stackplot(Tk, pm_[:, 0], pm_[:, 1], pm_[:, 2], colors=[OI["sky"], T1C, T2C], lw=0, alpha=0.9, labels=["Mobile (dissolved) H", "Trap 1", "Trap 2"])
ax[1].plot(Tk, y, "o", ms=3, mfc="white", mec="k", mew=0.6, label="Experiment"); h, l = ax[1].get_legend_handles_labels(); ax[1].legend(h[::-1], l[::-1], loc="upper left", fontsize=7.5)
ax[1].set_xlabel("Temperature (K)"); ax[1].set_ylabel("[H/C] (appm)"); ax[1].set_ylim(0, 30); ax[1].set_yticks(ax[0].get_yticks()); ax[1].set_ylim(0, 30)
for a, s_ in zip(ax, ["(a)", "(b)"]): a.text(-0.16, 1.02, s_, transform=a.transAxes, fontweight="bold", fontsize=9, va="bottom")
pan = [("$\\phi_1$ (appm)", 1e6*10**f[:, 2], True, T1C), ("$\\phi_2$ (appm)", 1e6*10**f[:, 3], True, T2C), ("$\\Delta H_1$ (eV/H$_2$)", f[:, 4], False, T1C),
       ("$\\Delta H_2$ (eV/H$_2$)", f[:, 5], False, T2C), ("$E_T+\\Delta H_S/2$ (eV/H)", ET + dH, False, POCO), ("$E_{DT,1}$ (eV/H$_2$)", 2*(ET + dH) - f[:, 4], False, T1C),
       ("$E_{DT,2}$ (eV/H$_2$)", 2*(ET + dH) - f[:, 5], False, T2C)]
gs = sf_bot.add_gridspec(2, 8, hspace=0.62, wspace=0.5, top=0.93, bottom=0.12)      # (c)-(f) on top, (g)-(i) centred below
axs = [sf_bot.add_subplot(gs[0, 2*j:2*j + 2]) for j in range(4)] + [sf_bot.add_subplot(gs[1, 2*j + 1:2*j + 3]) for j in range(3)]
lgx = np.concatenate([x for _, x, lg, _ in pan if lg]); lgb = np.logspace(np.log10(lgx.min()), np.log10(lgx.max()), 30)   # (c), (d): common x range
from matplotlib.ticker import MaxNLocator
for k, (a, (nm, x, lg, c)) in enumerate(zip(axs, pan)):
    if k == 0:                                                                                         # (c): axis fitted to the data, 40 bins over the shown range
        F.tight_log(a, x, ticks=(5, 10, 15, 20), xlim=(4.3, 24)); bins = np.logspace(np.log10(4.3), np.log10(24), 41)
    else:
        bins = lgb if lg else 30
    hh = a.hist(x, bins=bins, color=c, alpha=0.75, lw=0)[0]; (a.set_xscale("log") if lg and k != 0 else None); a.set_xlabel(nm, fontsize=7.5); a.set_yticks([])
    a.set_ylim(0, 1.08*hh.max())
    if lg and k != 0: a.xaxis.set_minor_formatter(NullFormatter()); a.xaxis.set_major_locator(LogLocator(base=10, numticks=4)); a.set_xlim(lgb[0]/1.3, lgb[-1]*1.3)
    if not lg: a.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    qq = np.percentile(x, [2.5, 50, 97.5]); [a.axvline(v, color="k", lw=0.7, ls=ls) for v, ls in zip(qq, ["--", "-", "--"])]
    a.text(0.0, 1.04, "(" + "cdefghi"[k] + ")", transform=a.transAxes, va="bottom", fontweight="bold", fontsize=8); a.tick_params(labelsize=7.5)
fig.savefig(OUT + "Fig5_causey.png"); fig.savefig(OUT + "Fig5_causey.pdf"); print("fig5 done")
