"""Checks that the general tools reproduce the PB-03 code exactly (run: python code/test_tools.py; < 1 min).
1. pm.sim_steps == pm.sim (isotherms, sequential) and == the per-temperature runs of sample_causey.py (independent),
   on 20 posterior samples of each stored chain;
2. the log-posterior of fit.py (gt.LogPost) == those of sample_isotherm.py and sample_causey.py at the same points;
3. desorption into vacuum (P = 0) conserves the trapped inventory's sign and decreases it."""
import sys, os, importlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pm, gt

ok = True
def check(name, cond, info=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""), flush=True); ok &= bool(cond)

rng = np.random.default_rng(0)
for tag in ["IG110_R10", "A3_R5"]:
    cfg = pm.setup(tag); P, y, pore, _ = pm.load(cfg)
    post, *_ = gt.load_posterior(cfg); s = post.iloc[rng.choice(len(post), 20, replace=False)]
    dmax = 0.0
    for _, p in s.iterrows():
        pm.D0 = cfg["D0"]
        for dt in (4.0, 1.0):
            a = pm.sim(p.ET, p.dHS_H2 / 2, p.phi1_appm * 1e-6, p.phi2_appm * 1e-6, p.DH1, p.DH2, P, cfg["R"], dt=dt)
            b = pm.sim_steps(p.ET, p.dHS_H2 / 2, p.phi1_appm * 1e-6, p.phi2_appm * 1e-6, p.DH1, p.DH2, P, 973.0, 300.0, cfg["R"], dt=dt, D0v=cfg["D0"])
            dmax = max(dmax, float(np.max(np.abs(a - b))))
    check(f"sim_steps == sim, {tag} (20 samples, dt 4 and 1 s)", dmax == 0.0, f"max |diff| {dmax:.1e} appm")
    sys.argv = ["x", f"setups/setup_{tag}.json", "0"]
    si = importlib.import_module("sample_isotherm"); importlib.reload(si)
    lp = gt.LogPost(cfg); xs = [gt.inv([q.ET, q.dHS_H2 / 2, np.log10(q.phi1_appm * 1e-6), np.log10(q.phi2_appm * 1e-6), q.DH1, q.DH2, np.log10(q.s_pct / 100)]) for _, q in s.iloc[:8].iterrows()]
    pm.D0 = cfg["D0"]
    d = max(abs(si.logp(x) - lp(x)) for x in xs)
    check(f"fit.py log-posterior == sample_isotherm.py, {tag}", d < 1e-9, f"max |diff| {d:.1e}")

cfg = pm.setup("Causey_A"); sys.argv = ["x", "setups/setup_Causey_A.json", "0"]
sc = importlib.import_module("sample_causey"); importlib.reload(sc)
ch = np.load("chains/chain_Causey_A.npy"); x = ch[ch.shape[0] // 3:].reshape(-1, 8); x = x[rng.choice(len(x), 10, replace=False)]
lp = gt.LogPost(cfg); data = lp.data; dmax = 0.0; dl = 0.0
for xi in x:
    pm.D0 = cfg["D0"]
    a = np.array([sc.run_one(xi[:6], q.P, q.t, q["T"], 10.0, parts=True) for _, q in data.iterrows()])
    b = pm.sim_steps(*xi[:2], 10 ** xi[2], 10 ** xi[3], *xi[4:6], data.P.values, data["T"].values, data.t.values, cfg["R"], mode="independent", dt=10.0, D0v=cfg["D0"])
    dmax = max(dmax, float(np.max(np.abs(a - b))))
    dl = max(dl, abs(sc.logp(xi) - lp(gt.inv(xi))))
check("sim_steps (independent) == sample_causey.py per-temperature runs (10 samples)", dmax == 0.0, f"max |diff| {dmax:.1e} appm")
check("fit.py log-posterior == sample_causey.py", dl < 1e-9, f"max |diff| {dl:.1e}")

p = dict(ET=2.19, dHS_H2=1.23, phi1_appm=12.9, phi2_appm=36.0, DH1=-4.34, DH2=-2.42)
mat = gt.material(cfg)
st = gt.read_steps([{"P": 0.66, "T": 1473, "t": 5400}] + [{"P": 0.0, "T": T, "t": 600} for T in range(1073, 1874, 100)])
r = gt.predict(p, st, mat, "sequential", 10.0)
tot = r[["mobile", "trap1", "trap2"]].sum(axis=1).values
check("desorption steps (P = 0) release hydrogen monotonically", np.all(np.diff(tot[1:]) <= 1e-12) and tot[-1] < tot[0],
      f"{tot[0]:.2f} appm loaded -> {tot[-1]:.2f} appm after heating to 1873 K")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
