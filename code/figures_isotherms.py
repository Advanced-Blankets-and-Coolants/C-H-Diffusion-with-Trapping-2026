"""Figures 1-4 and S1-S4 (isotherms) from the stored chains; also writes results/D.npy (predictions of 200 posterior draws).
Usage: python code/figures_isotherms.py. See README.md."""
import sys, os, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd, pm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import NullFormatter, LogLocator, FixedLocator, NullLocator, FuncFormatter, FixedFormatter, MaxNLocator
kB, T, NC = 8.617e-5, 973.0, 188160.0
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8,
    "axes.linewidth": 0.6, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 3, "ytick.major.size": 3, "legend.fontsize": 7, "legend.frameon": False, "lines.linewidth": 1.0,
    "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42, "mathtext.default": "regular"})
OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", sky="#56B4E9", verm="#D55E00", purple="#CC79A7", grey="#999999", yellow="#F0E442", navy="#000080")
LABELS = {"IG110_R10": "IG-110", "A3_R5": "A3 (d = 10 µm)", "A3_R50": "A3 (d = 100 µm)"}   # figure labels of the isotherm cases
cases = {t: (pm.setup(t)["data"], pm.setup(t)["R"], lab) for t, lab in LABELS.items()}
OUT = "figures/"; os.makedirs(OUT, exist_ok=True)
EB = dict(fmt="o", ms=3.0, mfc="white", mec="k", mew=0.6, ecolor="0.45", elinewidth=0.6, capsize=1.4, capthick=0.6, zorder=5)
def plabel(ax, s): ax.text(-0.16, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")
def conv(x):
    sg = 1.0/(1.0 + 10.0**(-x[..., 3]))
    return np.stack([x[..., 0] - x[..., 1], x[..., 1], x[..., 2] + np.log10(sg), x[..., 2] + np.log10(1 - sg), x[..., 4], x[..., 5], x[..., 6]], -1)
def load(tag):
    """chains are stored in sampled coordinates; returned in theta = (E_T, dH_S eV/H, log10 phi1, log10 phi2, DH1, DH2, log10 s)."""
    ch = conv(np.load(f"chains/chain_{tag}.npy")); lp = np.load(f"chains/lnp_{tag}.npy")
    burn = ch.shape[0]//3; f = ch[burn:].reshape(-1, ch.shape[2]); l = lp[burn:].reshape(-1); return ch, lp, burn, f, l
def run_parts(th, P, R, dt=1.0, grid=64):
    o = pm.sim(th[0], th[1], 10**th[2], 10**th[3], th[4], th[5], P, R, dt=dt, Ng=grid)
    return np.column_stack([o.sum(1), o])            # total (grain), mobile, trap 1, trap 2 (appm)
def occ_eq(th, P):
    Cs = np.exp((-th[1] + T*pm.DSS)/(kB*T))*np.sqrt(P); E = th[0] + th[1] - 0.5*np.array([th[4], th[5]])
    return [Cs/(Cs + np.exp((th[0] - e)/(kB*T))) for e in E]   # Kt*Cs/(Kt*Cs + kdt), Kt = D/a2, kdt = (D0/a2) exp(-E/kT)
D0 = {t: pm.setup(t)["D0"] for t in cases}
def prep(tag):
    pm.D0 = D0[tag]
    grade, R, lab = cases[tag]; Pa, y, PORE, ERR = pm.load(pm.setup(tag)); P = Pa/1e3
    ch, lp, burn, f, lf = load(tag); rng = np.random.default_rng(3); draws = f[rng.choice(len(f), 200, replace=False)]
    inv, occ, occeq = [], [], []
    for th in draws:
        r = run_parts(th, Pa, R); inv.append(r); occ.append([r[:, 2]/(1e6*10**th[2]), r[:, 3]/(1e6*10**th[3])]); occeq.append(occ_eq(th, Pa))
    inv, occ, occeq = map(np.array, (inv, occ, occeq)); tot = inv[:, :, 0] + PORE; b = np.percentile(tot, [2.5, 50, 97.5], axis=0)
    thm = f[np.argmax(lf)]; var = {}
    for k, kw in [("MAP", (1.0, 64)), ("Δt = 0.5 s", (0.5, 64)), ("Δt = 2 s", (2.0, 64)), ("32 nodes", (1.0, 32)), ("128 nodes", (1.0, 128))]:
        var[k] = run_parts(thm, Pa, R, *kw)[:, 0] + PORE
    mm = np.median(inv, axis=0)
    print(f"{tag}: MAPE(median) {100*np.mean(np.abs(b[1]-y)/y):.2f}% | 22 kPa pore/mobile/T1/T2 {PORE[-1]:.1f}/{mm[-1,1]:.2f}/{mm[-1,2]:.1f}/{mm[-1,3]:.1f} appm | trapped total median {np.median(inv[:,-1,2]+inv[:,-1,3]):.1f} "
          f"[{np.percentile(inv[:,-1,2]+inv[:,-1,3],2.5):.1f}, {np.percentile(inv[:,-1,2]+inv[:,-1,3],97.5):.1f}] mobile [{np.percentile(inv[:,-1,1],2.5):.3f}, {np.percentile(inv[:,-1,1],97.5):.2f}] | "
          f"occ end T1 {np.median(occ[:,0,-1]):.2f} T2 {np.median(occ[:,1,-1]):.2f}; first step T1 {np.median(occ[:,0,0]):.3f} T2 {np.median(occ[:,1,0]):.3f}; eq end T1 {np.median(occeq[:,0,-1]):.2f} T2 {np.median(occeq[:,1,-1]):.2f}; eq first T2 {np.median(occeq[:,1,0]):.2f} | "
          f"pred total end {b[1][-1]:.1f} meas {y[-1]:.1f} | resid range {np.min(b[1]-y):.1f}..{np.max(b[1]-y):.1f} appm | MAP variants max dev % " + ", ".join(f"{k} {100*np.max(np.abs(v/var['MAP']-1)):.2f}" for k, v in list(var.items())[1:]), flush=True)
    return dict(lab=lab, P=P, y=y, e=ERR, PORE=PORE, inv=inv, occ=occ, occeq=occeq, b=b, var=var, f=f, ch=ch, lp=lp, burn=burn)
def conv_panel(a, d, col, lab, k):
    lp, burn = d["lp"], d["burn"]; a.axvspan(0, burn, color="0.92", lw=0)
    a.plot(lp, color="0.55", lw=0.25, alpha=0.6); a.plot(np.median(lp, axis=1), color=col, lw=1.2)
    a.set_ylim(np.percentile(lp[burn:], 0.5) - 12, lp.max() + 4); a.set_xlim(0, lp.shape[0]); a.set_xlabel("MCMC step")
    a.text(0.97, 0.05, lab, transform=a.transAxes, ha="right", fontsize=7)
    a.text(burn/2, a.get_ylim()[0] + 0.06*(a.get_ylim()[1] - a.get_ylim()[0]), "burn-in", ha="center", fontsize=6.5, color="0.4")
def inner_ticks(lo, hi, frac=0.12, minsep=0.4):
    """two round tick values inside (lo, hi), at least `minsep` of the range apart and kept away from the inset corners;
    returns (ticks, decimals). Fewest decimals first, so the labels stay short and do not run into each other."""
    a, b = lo + frac*(hi - lo), hi - frac*(hi - lo)
    for d in range(0, 5):
        for base in (5, 2, 1):
            st = base*10.0**(-d); c = np.arange(np.ceil(a/st - 1e-9)*st, b + 1e-12, st)
            if len(c) >= 2 and c[-1] - c[0] >= minsep*(hi - lo): return np.array([c[0], c[-1]]), d
    return np.array([round(0.5*(a + b), 4)]), 4
def zoom_inset(a0, d, col, box):
    """inset magnifying the overlapping prediction lines (posterior median, MAP and MAP variants) around the pressure where the
    MAP variants differ most; box = inset position in axes fraction (x0, y0, w, h)."""
    P, y, b, var = d["P"], d["y"], d["b"], d["var"]; cs = [OI["orange"], OI["purple"], OI["green"], OI["sky"]]
    V = np.array(list(var.values())); j = int(np.argmax(V.max(0) - V.min(0))); j = min(max(j, 1), len(P) - 2)
    L = np.array([b[1]] + list(V)); spread = L[:, j].max() - L[:, j].min()
    slope = max(abs(V[0, j] - V[0, j - 1])/(P[j] - P[j - 1]), abs(V[0, j + 1] - V[0, j])/(P[j + 1] - P[j]))
    w = float(np.clip(1.2*spread/slope, 0.01, 0.5*min(P[j] - P[j - 1], P[j + 1] - P[j])))   # rise across the window ~ line spread
    x0, x1 = P[j] - w, P[j] + w
    vals = np.concatenate([[np.interp(x_, P, l) for x_ in (x0, P[j], x1)] for l in L])
    lo, hi = vals.min(), vals.max(); pad = 0.12*(hi - lo)
    ins = a0.inset_axes(box)
    ins.fill_between(P, b[0], b[2], color=col, alpha=0.22, lw=0); ins.plot(P, b[1], color=col, lw=1.3); ins.plot(P, var["MAP"], color="k", lw=0.7)
    for (k, v), ls, cc in zip(list(var.items())[1:], [(0, (4, 2)), (0, (1, 1.5)), (0, (6, 2, 1, 2)), (0, (3, 1, 1, 1, 1, 1))], cs):
        ins.plot(P, v, ls=ls, color=cc, lw=0.9)
    ins.set_xlim(x0, x1); ins.set_ylim(lo - pad, hi + pad); ins.tick_params(labelsize=7.5, length=2, pad=1.5)
    for ax_, (l0, l1) in ((ins.xaxis, (x0, x1)), (ins.yaxis, (lo - pad, hi + pad))):
        tk, nd = inner_ticks(l0, l1); ax_.set_major_locator(FixedLocator(tk)); ax_.set_major_formatter(FuncFormatter(lambda v, p, nd=nd: f"{v:.{nd}f}"))
    a0.indicate_inset_zoom(ins, edgecolor="0.35", lw=0.6)
    return ins
def fit_panels(a0, a1, d, col, legend, leg_cols=None, legloc="lower right", legkw=None):
    """legend: draw the legend in this panel; leg_cols: colors of all panels sharing it (band and median shown side by side)."""
    P, y, b, var = d["P"], d["y"], d["b"], d["var"]; lc = leg_cols or [col]
    a0.fill_between(P, b[0], b[2], color=col, alpha=0.22, lw=0)
    a0.plot(P, b[1], color=col, lw=1.3); a0.plot(P, var["MAP"], color="k", lw=0.7, label="MAP (Δt = 1 s, 64 nodes)")
    cs = [OI["orange"], OI["purple"], OI["green"], OI["sky"]]
    for (k, v), ls, cc in zip(list(var.items())[1:], [(0, (4, 2)), (0, (1, 1.5)), (0, (6, 2, 1, 2)), (0, (3, 1, 1, 1, 1, 1))], cs):
        a0.plot(P, v, ls=ls, color=cc, lw=0.8, label="MAP, " + k)
    a0.errorbar(P, y, yerr=d["e"], label="Experiment", **EB)
    a0.set_ylim(0, None); a0.set_xlim(0, P.max()*1.03); a0.text(0.03, 0.95, d["lab"] + ", 700 °C", transform=a0.transAxes, ha="left", va="top", fontsize=7.5)
    if legend:
        h, l = a0.get_legend_handles_labels()
        band = tuple(Patch(facecolor=c, alpha=0.22, lw=0) for c in lc); med = tuple(Line2D([], [], color=c, lw=1.3) for c in lc)
        H, L = [band, med] + h, ["95% credible band", "Posterior median"] + l
        if legkw and legkw.get("ncol", 1) > 1: H, L = H[-1:] + H[:-1], L[-1:] + L[:-1]       # experiment first, so the long labels share one column
        a0.legend(H, L, loc=legloc, fontsize=6.3, **dict(dict(handlelength=2.3), **(legkw or {})),
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)})
    a1.axhline(0, color="k", lw=0.5); a1.fill_between(P, b[0] - y, b[2] - y, color=col, alpha=0.22, lw=0)
    a1.plot(P, b[1] - y, "o", ms=2.4, color=col); a1.plot(P, var["MAP"] - y, "x", ms=2.8, color="k", mew=0.6)
    for (k, v), cc in zip(list(var.items())[1:], cs): a1.plot(P, v - y, "_", ms=4.5, color=cc, mew=0.8)
    a1.set_xlabel("H$_2$ pressure (kPa)")
OCC = [(OI["purple"], "Trap 1"), (OI["green"], "Trap 2")]
SUM = dict(facecolor=OI["green"], alpha=0.55, hatch="////", edgecolor=OI["purple"], lw=0)   # Trap 1 + Trap 2 (split not identified)
def site_panels(a, a2, d):
    P, y, PORE, mm = d["P"], d["y"], d["PORE"], np.median(d["inv"], axis=0)
    tr = np.median(d["inv"][:, :, 2] + d["inv"][:, :, 3], axis=0)      # Trap 1 / Trap 2 split is not identified: show their sum
    st = a.stackplot(P, PORE, mm[:, 1], tr, colors=["#d9d9d9", OI["sky"], OI["green"]], lw=0, alpha=0.9)
    st[2].set(**SUM)
    a.errorbar(P, y, yerr=d["e"], **dict(EB, ms=2.8))
    a.set_xlabel("H$_2$ pressure (kPa)"); a.set_ylabel("[H/C] (appm)"); a.set_xlim(0, P.max()*1.02); a.set_ylim(0, 1.13*(y + d["e"]).max())
    idx = np.arange(0, len(P), 4); w = 0.75
    for i, (cc, nm) in enumerate(OCC):
        bp = a2.boxplot([d["occ"][:, i, j] for j in idx], positions=P[idx] + (i - 0.5)*w, widths=w, patch_artist=True, showfliers=False, manage_ticks=False, whis=(5, 95),
                        medianprops=dict(color="k", lw=0.7), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
        for p_ in bp["boxes"]: p_.set_facecolor(cc); p_.set_alpha(0.7)
        a2.plot(P, np.median(d["occeq"][:, i, :], axis=0), color=cc, lw=1.2, ls=(0, (4, 1.5)))
    a2.set_xlabel("H$_2$ pressure (kPa)"); a2.set_ylabel("Grain-averaged occupancy (–)"); a2.set_ylim(-0.02, 1.2); a2.set_yticks(np.arange(0, 1.01, 0.2)); a2.set_xlim(-0.6, P.max() + 1.5)
    for ax_ in (a, a2): ax_.text(0.97, 0.96, d["lab"], transform=ax_.transAxes, ha="right", va="top", fontsize=7.5)
def site_legend(fig, y, loc="center"):
    """one legend box for all panels of Figures 3 / S2, placed at figure height y."""
    H = [Patch(facecolor="#d9d9d9", alpha=0.9, lw=0), Patch(**SUM), fig.axes[0].errorbar([], [], yerr=[], **dict(EB, ms=3.5))]   # mobile H is too small to see
    L = ["H$_2$ in pores", "Trap 1 + Trap 2", "Experiment"]
    for i, (cc, nm) in enumerate(OCC):
        H += [Patch(facecolor=cc, alpha=0.7, edgecolor="k", lw=0.5), Line2D([], [], color=cc, lw=1.2, ls=(0, (4, 1.5)))]
        L += [f"{nm}, simulated", f"{nm}, equilibrium"]
    fig.legend(H, L, loc=loc, bbox_to_anchor=(0.5, y), ncol=4, fontsize=7.5, frameon=True, edgecolor="0.6", fancybox=False, framealpha=1, handlelength=2.0, columnspacing=1.2)
def qs(f):
    ET, dH = f[:, 0], f[:, 1]; p1, p2 = 1e6*10**f[:, 2], 1e6*10**f[:, 3]
    return dict(p1=p1, p2=p2, pt=p1 + p2, ET=ET, dHS=2*dH, sum=ET + dH, E1=2*(ET + dH) - f[:, 4], E2=2*(ET + dH) - f[:, 5])
PAN = [("p1", "$\\phi_1$ (appm)", True), ("p2", "$\\phi_2$ (appm)", True), ("pt", "$\\phi_1+\\phi_2$ (appm)", True), ("ET", "$E_T$ (eV/H)", False),
       ("dHS", "$\\Delta H_S$ (eV/H$_2$)", False), ("sum", "$E_T+\\Delta H_S/2$ (eV/H)", False), ("E1", "$E_{DT,1}$ (eV/H$_2$)", False), ("E2", "$E_{DT,2}$ (eV/H$_2$)", False)]
def tight_log(a, x, nb=30, minticks=3, ticks=None, xlim=None):
    """log x-axis fitted to the data with at least `minticks` labelled values; returns histogram bins. [Nov 12]"""
    lo, hi = x.min()/1.08, x.max()*1.08; cand = [m*10.0**e for e in range(-2, 4) for m in (1, 1.5, 2, 3, 4, 5, 6, 8)]
    inside = lambda: [v for v in cand if lo*1.04 <= v <= hi/1.04]      # labels kept clear of the frame
    tk = inside()
    if ticks is not None: tk = list(ticks); lo, hi = xlim
    while len(tk) < minticks:
        lo, hi = lo/1.08, hi*1.08; tk = inside()
    print("tight_log ticks", tk, "range %.3g-%.3g" % (lo, hi))
    a.set_xscale("log"); a.set_xlim(lo, hi); a.xaxis.set_major_locator(FixedLocator(tk)); a.xaxis.set_minor_locator(NullLocator())
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    return np.logspace(np.log10(x.min()), np.log10(x.max()), nb)
def post_fig(CS, D, name):
    Q = {t: qs(D[t]["f"]) for t, _ in CS}
    fig, axs = plt.subplots(3, 3, figsize=(7.0, 5.6), gridspec_kw=dict(hspace=0.55, wspace=0.14))
    for k, (a, (key, nm, lg)) in enumerate(zip(axs.ravel()[:8], PAN)):
        allx = np.concatenate([Q[t][kk] for t, _ in CS for kk in (("p1", "p2", "pt") if lg else (key,))])   # trap densities: common x range for (a)-(c)
        bins = np.logspace(np.log10(allx.min()), np.log10(allx.max()), 40) if lg else np.linspace(allx.min(), allx.max(), 45)
        tight = len(CS) == 1 and key == "pt"                                           # S4c: axis fitted to the data
        if tight: bins = tight_log(a, Q[CS[0][0]][key])
        for t, col in CS:
            x = Q[t][key]; hh, ee = np.histogram(x, bins=bins); a.bar(ee[:-1], hh/hh.max(), width=np.diff(ee), align="edge", color=col, alpha=0.45, lw=0)
            q = np.percentile(x, [2.5, 50, 97.5]); a.axvline(q[1], color=col, lw=1.0); [a.axvline(v, color=col, lw=0.7, ls="--") for v in (q[0], q[2])]
        if lg and not tight: a.set_xscale("log"); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xlim(bins[0]/1.3, bins[-1]*1.3); a.xaxis.set_major_locator(LogLocator(base=10, numticks=8))
        a.set_xlabel(nm); a.set_yticks([]); a.text(0.0, 1.03, "(" + "abcdefgh"[k] + ")", transform=a.transAxes, va="bottom", fontweight="bold", fontsize=8)
    a = axs[2, 2]
    for t, col in CS: a.scatter(Q[t]["pt"][::6], Q[t]["sum"][::6], s=1.5, color=col, alpha=0.35, lw=0)
    axc = axs[0, 2]; a.set_xscale("log"); a.set_xlim(axc.get_xlim()); fig.canvas.draw()          # same x axis as panel (c)
    lim = axc.get_xlim(); tk = [(t_, l_.get_text()) for t_, l_ in zip(axc.get_xticks(), axc.get_xticklabels()) if lim[0] <= t_ <= lim[1]]
    a.xaxis.set_major_locator(FixedLocator([t_ for t_, _ in tk])); a.xaxis.set_major_formatter(FixedFormatter([l_ for _, l_ in tk]))
    a.xaxis.set_minor_locator(FixedLocator([t_ for t_ in axc.xaxis.get_minorticklocs() if lim[0] <= t_ <= lim[1]])); a.xaxis.set_minor_formatter(NullFormatter())
    if len(CS) > 1:                                                                             # Figure 4 (i): zoom on the plotted samples
        pts = np.concatenate([Q[t]["pt"][::6] for t, _ in CS]); lo, hi = pts.min()/1.25, pts.max()*1.33
        a.set_xlim(lo, hi); a.xaxis.set_major_locator(FixedLocator([v for v in (20, 50, 100, 200, 500, 1000) if lo <= v <= hi]))
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}")); a.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
    a.set_xlabel("$\\phi_1+\\phi_2$ (appm)"); a.set_ylabel("$E_T+\\Delta H_S/2$ (eV/H)", labelpad=1); a.yaxis.set_label_position("right"); a.yaxis.tick_right()
    a.text(0.0, 1.03, "(i)", transform=a.transAxes, va="bottom", fontweight="bold", fontsize=8)
    fig.legend(handles=[Line2D([], [], color=c, lw=6, alpha=0.5, label=D[t]["lab"]) for t, c in CS], loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, axs[0, 0].get_position().y1 + 0.035))
    fig.text(0.095, 0.5, "Posterior density (normalized to peak)", rotation=90, va="center", fontsize=8)
    fig.savefig(OUT + name + ".png"); fig.savefig(OUT + name + ".pdf"); plt.close(fig)
if __name__ == "__main__":
    D = {t: prep(t) for t in cases}; np.save("results/D.npy", {t: {k: v for k, v in d.items() if k in ("inv", "occ", "occeq", "b", "var")} for t, d in D.items()}, allow_pickle=True)
    CS = [("IG110_R10", OI["blue"]), ("A3_R5", OI["verm"])]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.25))                                   # Figure 1
    for k, (a, (t, col)) in enumerate(zip(axs, CS)):
        conv_panel(a, D[t], col, D[t]["lab"], k); plabel(a, "(" + "ab"[k] + ")")
        if k == 0: a.set_ylabel("Log-posterior")
    fig.savefig(OUT + "Fig1_convergence.png"); fig.savefig(OUT + "Fig1_convergence.pdf"); plt.close(fig)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex="col", gridspec_kw=dict(height_ratios=[2.3, 1], hspace=0.06, wspace=0.28))   # Figure 2
    for c, (t, col) in enumerate(CS):
        fit_panels(axs[0, c], axs[1, c], D[t], col, False)
        if c == 0: axs[0, c].set_ylim(0, 1.15*axs[0, c].get_ylim()[1])                              # room for the inset above the data
        zoom_inset(axs[0, c], D[t], col, [0.13, 0.56, 0.33, 0.26] if c == 0 else [0.60, 0.11, 0.33, 0.30])
        plabel(axs[0, c], "(" + "ab"[c] + ")"); plabel(axs[1, c], "(" + "cd"[c] + ")")
    axs[0, 0].set_ylabel("[H/C] (appm)"); axs[1, 0].set_ylabel("Residual (appm)")
    h, l = axs[0, 0].get_legend_handles_labels()                                                  # one legend box above both panels
    band = tuple(Patch(facecolor=c, alpha=0.22, lw=0) for _, c in CS); med = tuple(Line2D([], [], color=c, lw=1.3) for _, c in CS)
    H, L = h[-1:] + [band, med] + h[:-1], l[-1:] + ["95% credible band", "Posterior median"] + l[:-1]
    fig.legend(H, L, loc="lower center", bbox_to_anchor=(0.5, axs[0, 0].get_position().y1 + 0.045), ncol=3, fontsize=7.5, frameon=True, edgecolor="0.6",
               fancybox=False, framealpha=1, handlelength=2.3, columnspacing=1.6, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)})
    fig.savefig(OUT + "Fig2_fit.png"); fig.savefig(OUT + "Fig2_fit.pdf"); plt.close(fig)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.7), gridspec_kw=dict(wspace=0.28, hspace=0.78))                       # Figure 3
    for r_, (t, col) in enumerate(CS):
        site_panels(axs[r_, 0], axs[r_, 1], D[t]); plabel(axs[r_, 0], "(" + "ac"[r_] + ")"); plabel(axs[r_, 1], "(" + "bd"[r_] + ")")
    g0, g1 = axs[0, 0].get_position(), axs[1, 0].get_position(); site_legend(fig, g1.y1 + 0.42*(g0.y0 - g1.y1))
    fig.savefig(OUT + "Fig3_sites.png"); fig.savefig(OUT + "Fig3_sites.pdf"); plt.close(fig)
    post_fig(CS, D, "Fig4_posteriors")                                                                              # Figure 4
    t = "A3_R50"; col = OI["verm"]                                                                                      # SI
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[2.3, 1], hspace=0.06))
    fit_panels(ax[0], ax[1], D[t], col, False); ax[0].set_ylabel("[H/C] (appm)"); ax[1].set_ylabel("Residual (appm)"); plabel(ax[0], "(a)"); plabel(ax[1], "(b)")
    zoom_inset(ax[0], D[t], col, [0.57, 0.11, 0.36, 0.32])
    h, l = ax[0].get_legend_handles_labels()                                                      # legend box above the panel, as in Figure 2
    H, L = h[-1:] + [Patch(facecolor=col, alpha=0.22, lw=0), Line2D([], [], color=col, lw=1.3)] + h[:-1], l[-1:] + ["95% credible band", "Posterior median"] + l[:-1]
    fig.legend(H, L, loc="lower center", bbox_to_anchor=(0.5, ax[0].get_position().y1 + 0.035), ncol=1, fontsize=7.5, frameon=True, edgecolor="0.6",
               fancybox=False, framealpha=1, handlelength=2.0, columnspacing=1.0)
    fig.savefig(OUT + "FigS2_fit_A3_R50.png"); fig.savefig(OUT + "FigS2_fit_A3_R50.pdf"); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.28)); site_panels(ax[0], ax[1], D[t]); site_legend(fig, ax[0].get_position().y1 + 0.06, "lower center"); plabel(ax[0], "(a)"); plabel(ax[1], "(b)")
    fig.savefig(OUT + "FigS3_sites_A3_R50.png"); fig.savefig(OUT + "FigS3_sites_A3_R50.pdf"); plt.close(fig)
    post_fig([(t, col)], D, "FigS4_posteriors_A3_R50")
    fig, a = plt.subplots(figsize=(3.4, 2.3)); conv_panel(a, D[t], col, D[t]["lab"], 0); a.set_ylabel("Log-posterior")
    fig.savefig(OUT + "FigS1_convergence_A3_R50.png"); fig.savefig(OUT + "FigS1_convergence_A3_R50.pdf"); plt.close(fig)
    print("ALL FIGS DONE", flush=True)
