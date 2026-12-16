"""All numbers quoted in the manuscript text and tables, generated from the chains (results/vals.json).
Usage: python code/manuscript_values.py (after figures_isotherms.py and figures_causey.py). See README.md."""
import json, numpy as np, emcee, pm, figures_isotherms as F
def check(cond, msg):
    if not cond: print('WARNING (statement in the manuscript text may no longer hold):', msg)
kB, T, NC = F.kB, F.T, F.NC; U = "−"
def ap(v): return f"{v:.0f}" if v >= 9.95 else f"{max(v, 0.1):.1f}"
def ap1(v): return f"{v:.0f}" if v >= 99.5 else f"{v:.1f}"
def en(v, m=U): return f"{v:.2f}".replace("-", m)
def sci(v, m=U):
    e = int(np.floor(np.log10(v))); a = v/10**e
    if round(a, 1) >= 10: a, e = a/10, e + 1
    return f"{a:.1f}×10^{{{m if e < 0 else ''}{abs(e)}}}"
def q3(x): return np.percentile(x, [50, 2.5, 97.5])
def tri(x, f): q = q3(x); return f"{f(q[0])} [{f(q[1])}, {f(q[2])}]"
def ms(x, f, g): return f"{f(np.mean(x))} ± {g(np.std(x))}"
V = {}; D = np.load("results/D.npy", allow_pickle=True).item(); taus, neffs, convs = [], [], []
for c, tag, grade in [("IG", "IG110_R10", "IG110"), ("A3", "A3_R5", "A3"), ("AL", "A3_R50", "A3")]:
    ch, lp, burn, f, lf = F.load(tag); raw = np.load(f"chains/chain_{tag}.npy")[burn:]; tau = np.nanmax(emcee.autocorr.integrated_time(raw, quiet=True))
    Pa, y, pore, _ = pm.load(pm.setup(tag)); d = D[tag]; ET, dH = f[:, 0], f[:, 1]; p1, p2 = 1e6*10**f[:, 2], 1e6*10**f[:, 3]
    Dd = F.D0[tag]*np.exp(-ET/(kB*T)); K = np.exp((-dH - 1.25e-3*T)/(kB*T))*NC; s = 100*10**f[:, 6]
    thr = lp.max() - 15; conv = max(int(np.argmax(lp[:, w] > thr)) for w in range(lp.shape[1]))   # step by which every walker has reached the mode region
    check(conv < burn, f'{tag}: slowest walker reaches the mode at step {conv}, after the burn-in ({burn}); run more steps')
    check(np.mean(lp[burn:] < thr) < 1e-3, f'{tag}: more than 0.1% of the post-burn-in samples are far from the mode')
    taus.append(tau); neffs.append(raw.shape[0]*raw.shape[1]/tau); convs.append(conv)
    sd2 = lambda v: f"{v:.2f}"; sd0 = lambda v: f"{v:.0f}"
    for k, x in [("p1", p1), ("p2", p2), ("pt", p1 + p2)]: V[f"{c}_{k}"] = tri(x, ap); V[f"{c}_{k}ms"] = ms(x, ap, sd0); V[f"{c}_{k}med"] = ap(np.median(x))
    for k, x in [("ET", ET), ("dH", 2*dH), ("ES", ET + dH), ("H1", f[:, 4]), ("H2", f[:, 5]), ("E1", 2*(ET + dH) - f[:, 4]), ("E2", 2*(ET + dH) - f[:, 5])]:
        V[f"{c}_{k}"] = tri(x, en); V[f"{c}_{k}ms"] = ms(x, en, sd2); V[f"{c}_{k}med"] = en(np.median(x)); V[f"{c}_{k}mean"] = en(np.mean(x))
    for k, x in [("D", Dd), ("K", K), ("DK", Dd*K)]: V[f"{c}_{k}"] = tri(x, sci); V[f"{c}_{k}h"] = tri(x, lambda v: sci(v, "-")); V[f"{c}_{k}med"] = sci(np.median(x), "-")
    V[f"{c}_Khi"] = float(q3(K)[2])
    V[f"{c}_s"] = tri(s, lambda v: f"{v:.1f}"); V[f"{c}_sms"] = ms(s, lambda v: f"{v:.1f}", lambda v: f"{v:.1f}"); V[f"{c}_smed"] = f"{np.median(s):.1f}"
    V[f"{c}_maxlp"] = f"{lf.max():.1f}"; b = d["b"]; res = b[1] - y
    V[f"{c}_mape"] = f"{100*np.mean(np.abs(res)/y):.1f}"; V[f"{c}_rlo"] = f"{res.min():.1f}".replace("-", U); V[f"{c}_rhi"] = f"+{res.max():.1f}"
    check(np.argmin(res) >= len(y) - 4, f'{tag}: largest under-prediction not at the highest pressures')            # largest under-prediction at the highest pressures
    inv = d["inv"]; tr = inv[:, -1, 2] + inv[:, -1, 3]; mob = inv[:, -1, 1]
    V[f"{c}_trap"] = tri(tr, ap1); V[f"{c}_mobhi"] = f"{q3(mob)[2]:.1g}" if q3(mob)[2] < 1 else f"{q3(mob)[2]:.1f}"
    fill = np.median(tr)/np.median(p1 + p2); V[f"{c}_fill"] = f"{100*fill:.0f}"; V[f"{c}_depth"] = f"{100*(1 - (1 - fill)**(1/3)):.0f}"
    occ, oq = d["occ"], d["occeq"]; o = [np.median(occ[:, i, j]) for i in (0, 1) for j in (0, -1)]   # T1 first, T1 last, T2 first, T2 last
    V[f"{c}_ofirst"] = f"{min(o[0], o[2]):.3f}–{max(o[0], o[2]):.3f}"; V[f"{c}_olast"] = f"{min(o[1], o[3]):.2f}–{max(o[1], o[3]):.2f}"
    V[f"{c}_ofirstm"] = f"{0.5*(o[0] + o[2]):.2f}"; V[f"{c}_olastm"] = f"{0.5*(o[1] + o[3]):.2f}"
    V[f"{c}_q2"] = f"{np.median(oq[:, 1, 0]):.2f}–{np.median(oq[:, 1, -1]):.2f}"; V[f"{c}_q1"] = f"{np.median(oq[:, 0, 0]):.2f}"
    var = d["var"]; dev = {k: 100*np.max(np.abs(v/var["MAP"] - 1)) for k, v in var.items() if k != "MAP"}
    V[f"{c}_dtdev"] = max(dev["Δt = 0.5 s"], dev["Δt = 2 s"]); V[f"{c}_n32"] = f"{dev['32 nodes']:.1f}"; V[f"{c}_n128"] = f"{dev['128 nodes']:.1f}"
    V[f"{c}_pore"] = f"{pore[-1]:.1f}"; V[f"{c}_y"] = f"{y[-1]:.1f}"; V[f"{c}_tau"] = f"{tau:.0f}"; V[f"{c}_neff"] = f"{raw.shape[0]*raw.shape[1]/tau:.0f}"; V[f"{c}_conv"] = conv
    V[f"{c}_steps"] = int(ch.shape[0]); V[f"{c}_fp1"] = float(np.mean(p1 > p2))
C = json.load(open("results/causey_vals.json")); h = lambda v: f"{v:.2f}"; a1 = lambda v: f"{v:.1f}"
def t3(q, f): return f"{f(q[0])} [{f(q[1])}, {f(q[2])}]"
for k, f_ in [("phi1", a1), ("DH1", h), ("DH2", h), ("ET", h), ("dHS", h), ("ES", h), ("EDT1", h), ("EDT2", h), ("ratio", h), ("h16", a1)]: V["C_" + k] = t3(C[k], f_)
V["C_phi2"] = t3(C["phi2"], ap); V["C_s"] = f"{C['s'][0]:.1f}"; V["C_a"] = f"{C['a'][0]:.2f}"; V["C_mae"] = f"{C['mae']:.2f}"; V["C_ESmed"] = h(C["ES"][0]); V["C_steps"] = C["steps"]
V["C_maxlp"] = f"{C['maxlp']:.2f}"; taus.append(C["taumax"]); neffs.append(C["neff"])
lpc = np.load("chains/lnp_Causey_A.npy"); thc = lpc.max() - 15; convc = max(int(np.argmax(lpc[:, w] > thc)) for w in range(lpc.shape[1])); check(np.mean(lpc[lpc.shape[0]//3:] < thc) < 1e-3, 'POCO: more than 0.1% of the post-burn-in samples are far from the mode'); check(convc < lpc.shape[0]//3, f'POCO: slowest walker reaches the mode at step {convc}, after the burn-in'); convs.append(convc)
V["C_conv"] = convc; V["tau_rng"] = f"{10*int(np.floor(min(taus)/10))}–{10*int(np.ceil(max(taus)/10))}"; V["neff_rng"] = f"{10*int(np.floor(min(neffs)/10))}–{10*int(np.ceil(max(neffs)/10))}"
V["conv_iso"] = int(50*np.ceil(max(convs[:2])/50)); V["conv_AL"] = int(50*np.ceil(convs[2]/50)); V["burn"] = int(F.load("A3_R5")[2]); V["conv_poco"] = int(50*np.ceil(convc/50)); V["dtdev"] = f"{max(V['IG_dtdev'], V['A3_dtdev']):.2f}"
V["Kmax"] = sci(max(V["IG_Khi"], V["A3_Khi"]), "-")
# qualitative statements used in the text
check(float(V["IG_p2med"]) > 10*float(V["IG_p1med"]), "IG-110 sites no longer attributed to Trap 2")
check(100 < float(V["A3_ptmed"]) < 160 and float(V["A3_fill"]) > 70, "A3 site density or filling outside the range described in the text")
json.dump(V, open("results/vals.json", "w"), indent=1, ensure_ascii=False)
for k in sorted(V): print(k, "=", V[k])
