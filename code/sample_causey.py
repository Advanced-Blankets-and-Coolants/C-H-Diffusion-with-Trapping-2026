"""Posterior sampling for the POCO AXF-5Q temperature series (Causey et al. 1986, 9 points); mixed noise a^2 + (s*y)^2.
Usage (from the package root): python code/sample_causey.py setups/setup_Causey_A.json <nsteps>. See README.md."""
import sys, os, json, time, numpy as np, pandas as pd, emcee, pm
cfg = json.load(open(sys.argv[1])) if len(sys.argv) > 1 and sys.argv[1].endswith(".json") else json.load(open("setups/setup_Causey_A.json"))
pm.D0 = cfg.get("D0", 4e-6); nsteps = int(sys.argv[2]) if len(sys.argv) > 2 else 0; TAG = cfg["tag"]; nw = cfg.get("walkers", 32); r = cfg["ranges"]
df = pd.read_csv("data/Causey1986.csv"); rows = [(q.P, q.t, q["T"], q.HC) for _, q in df.iterrows()]; y = np.array([q[3] for q in rows]); N = len(y)
def run_one(th, P, t, T, dt, parts=False):
    o = pm.sim(th[0], th[1], 10**th[2], 10**th[3], th[4], th[5], np.array([P]), cfg["R"], T=T, dwell=t, dt=dt)[0]
    return o if parts else o.sum()
PORE = pm.pore_HC([r_[0] for r_ in rows], [r_[2] for r_ in rows], cfg["porosity"], cfg["rho_bulk"])   # pore gas (~1e-4 appm)
def sim(th): return np.array([run_one(th, P, t, T, 30.0 if t > 6000 else 10.0) for P, t, T, _ in rows]) + PORE
lo = np.array([r["ET"][0], r["dHS_H2"][0]/2, np.log10(r["phi1_appm"][0]*1e-6), np.log10(r["phi2_appm"][0]*1e-6), r["DH1"][0], r["DH2"][0], np.log10(r["s_pct"][0]/100), np.log10(r["a_appm"][0])])
hi = np.array([r["ET"][1], r["dHS_H2"][1]/2, np.log10(r["phi1_appm"][1]*1e-6), np.log10(r["phi2_appm"][1]*1e-6), r["DH1"][1], r["DH2"][1], np.log10(r["s_pct"][1]/100), np.log10(r["a_appm"][1])])
def logp(x):
    if np.any(x < lo) or np.any(x > hi) or x[4] >= x[5]: return -np.inf
    m = sim(x[:6])
    if not np.all(np.isfinite(m)): return -np.inf
    s, a = 10**x[6], 10**x[7]; sig2 = a**2 + (s*y)**2
    return float(-0.5*np.sum(np.log(sig2)) - 0.5*np.sum((m - y)**2/sig2))
if __name__ == "__main__":
    ck, cl = f"chains/chain_{TAG}.npy", f"chains/lnp_{TAG}.npy"; t0 = time.time()
    if os.path.exists(ck): old, oldl = np.load(ck), np.load(cl); p0 = old[-1]; done = old.shape[0]
    else:
        rng = np.random.default_rng(cfg.get("seed", 29)); p0 = []
        while len(p0) < nw:                      # random draws inside the user-provided ranges
            t = rng.uniform(lo, hi)
            if np.isfinite(logp(t)): p0.append(t)
        p0 = np.array(p0); old = None; done = 0
    sampler = emcee.EnsembleSampler(nw, 8, logp, moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)])
    def save():
        c, l = sampler.get_chain(), sampler.get_log_prob()
        if old is not None: c, l = np.concatenate([old, c]), np.concatenate([oldl, l])
        np.save(ck, c); np.save(cl, l); return l
    if nsteps - done > 0:
        for i, _ in enumerate(sampler.sample(p0, iterations=nsteps - done)):
            if (i+1) % 250 == 0:
                l = save()[-1]; print(f"{TAG} step {done+i+1}/{nsteps} acc {np.mean(sampler.acceptance_fraction):.2f} lnp min/med/max {l.min():.1f}/{np.median(l):.1f}/{l.max():.1f} ({time.time()-t0:.0f}s)", flush=True)
        save()
    print("DONE", TAG, flush=True)
