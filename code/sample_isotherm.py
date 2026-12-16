"""Posterior sampling for one adsorption isotherm (Wu et al. 2020, 700 °C). Walkers start at random inside the parameter ranges of
the setup file (no pre-optimised start); the ranges are also the prior bounds. Resumes an existing chain.
Usage (from the package root): python code/sample_isotherm.py setups/setup_<case>.json <nsteps>. See README.md."""
import sys, os, json, time, numpy as np, emcee, pm
cfg = json.load(open(sys.argv[1])); nsteps = int(sys.argv[2]); tag, R, nw, DT = cfg["tag"], cfg["R"], cfg.get("walkers", 28), cfg.get("dt", 4.0)
pm.D0 = cfg.get("D0", 4e-6)
P, y, pore, _ = pm.load(cfg); N = len(y); r = cfg["ranges"]
lo = np.array([r["ET"][0], r["dHS_H2"][0]/2, np.log10(r["phi1_appm"][0]*1e-6), np.log10(r["phi2_appm"][0]*1e-6), r["DH1"][0], r["DH2"][0], np.log10(r["s_pct"][0]/100)])
hi = np.array([r["ET"][1], r["dHS_H2"][1]/2, np.log10(r["phi1_appm"][1]*1e-6), np.log10(r["phi2_appm"][1]*1e-6), r["DH1"][1], r["DH2"][1], np.log10(r["s_pct"][1]/100)])
def conv(x):
    """sampled x = (E_T + dH_S, dH_S [eV/H], log10(phi1+phi2), log10(phi1/phi2), DH1, DH2, log10 s) -> theta (unit Jacobian)."""
    sg = 1.0/(1.0 + 10.0**(-x[..., 3]))
    return np.stack([x[..., 0] - x[..., 1], x[..., 1], x[..., 2] + np.log10(sg), x[..., 2] + np.log10(1 - sg), x[..., 4], x[..., 5], x[..., 6]], -1)
def inv(th):
    return np.array([th[0] + th[1], th[1], np.log10(10**th[2] + 10**th[3]), th[2] - th[3], th[4], th[5], th[6]])
def model(th, dt=DT): return pm.sim(th[0], th[1], 10**th[2], 10**th[3], th[4], th[5], P, R, dt=dt).sum(1) + pore
def logp(x):
    with np.errstate(all="ignore"): th = conv(x)
    if not np.all(np.isfinite(th)) or np.any(th < lo) or np.any(th > hi): return -np.inf
    m = model(th)
    if not np.all(np.isfinite(m)): return -np.inf
    s = 10**th[6]; res = (m - y)/y; return float(-N*np.log(s) - 0.5*np.sum(res**2)/s**2)
if __name__ == "__main__":
    ck, cl = f"chains/chain_{tag}.npy", f"chains/lnp_{tag}.npy"; t0 = time.time()
    if os.path.exists(ck): old, oldl = np.load(ck), np.load(cl); p0 = old[-1]; done = old.shape[0]
    else:
        rng = np.random.default_rng(cfg.get("seed", 29)); p0 = []
        while len(p0) < nw:                      # random draws inside the user-provided ranges
            t = inv(rng.uniform(lo, hi))
            if np.isfinite(logp(t)): p0.append(t)
        p0 = np.array(p0); old = None; done = 0
    sampler = emcee.EnsembleSampler(nw, 7, logp, moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)])
    def save():
        c, l = sampler.get_chain(), sampler.get_log_prob()
        if old is not None: c, l = np.concatenate([old, c]), np.concatenate([oldl, l])
        np.save(ck, c); np.save(cl, l); return l
    if nsteps - done > 0:
        for i, _ in enumerate(sampler.sample(p0, iterations=nsteps - done)):
            if (i+1) % 250 == 0:
                l = save()[-1]; print(f"{tag} step {done+i+1}/{nsteps} acc {np.mean(sampler.acceptance_fraction):.2f} lnp min/med/max {l.min():.1f}/{np.median(l):.1f}/{l.max():.1f} ({time.time()-t0:.0f}s)", flush=True)
        save()
    print("DONE", tag, flush=True)
