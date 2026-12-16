"""Time-step check: posterior sampled with the model at dt = 4 s, reweighted to dt = 1 s by importance sampling; writes
results/dtcheck.json. Usage: python code/check_timestep.py. See README.md."""
import numpy as np, json, pm, figures_isotherms as F
out = {}
for tag, g, R in [("IG110_R10", "IG110", 10e-6), ("A3_R5", "A3", 5e-6), ("A3_R50", "A3", 50e-6)]:
    pm.D0 = F.D0[tag]; P, y, pore, _ = pm.load(pm.setup(tag)); N = len(y); ch, lp, burn, f, lf = F.load(tag)
    rng = np.random.default_rng(8); S = f[rng.choice(len(f), 800, replace=False)]
    def ll(th, dt):
        m = pm.sim(th[0], th[1], 10**th[2], 10**th[3], th[4], th[5], P, R, dt=dt).sum(1) + pore; s = 10**th[6]
        return -N*np.log(s) - 0.5*np.sum(((m - y)/y)**2)/s**2, m
    d = []; dm = []
    for th in S:
        l4, m4 = ll(th, 4.0); l1, m1 = ll(th, 1.0); d.append(l1 - l4); dm.append(np.max(np.abs(m1/m4 - 1)))
    d = np.array(d); w = np.exp(d - d.max()); w /= w.sum(); ess = 1/np.sum(w**2)
    def wq(x, q):
        i = np.argsort(x); c = np.cumsum(w[i]); return np.interp(q, c, x[i])
    res = dict(n=len(S), dlogL_med=float(np.median(d)), dlogL_absmax=float(np.max(np.abs(d))), ess_frac=float(ess/len(S)), dpred_max_pct=float(100*np.max(dm)))
    for nm, x in [("ES", S[:, 0] + S[:, 1]), ("ptot", 1e6*(10**S[:, 2] + 10**S[:, 3])), ("s", 100*10**S[:, 6])]:
        res[nm] = [[float(np.percentile(x, q*100)) for q in (0.5, 0.025, 0.975)], [float(wq(x, q)) for q in (0.5, 0.025, 0.975)]]
    out[tag] = res; print(tag, json.dumps(res))
json.dump(out, open("results/dtcheck.json", "w"), indent=1)
