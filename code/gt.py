"""Shared helpers for the general tools simulate.py, fit.py and summarize.py (see GUIDE.md).

Physical parameters (the names used in setup and scenario files):
    ET         activation energy of inter-crystallite diffusion and trapping, eV/H
    dHS_H2     enthalpy of dissociative solution, eV/H2
    phi1_appm  density of Trap 1 sites, appm (H/C x 1e6)
    phi2_appm  density of Trap 2 sites, appm
    DH1, DH2   trapping enthalpies of Trap 1 and Trap 2 relative to H2 gas, eV/H2 (DH1 < DH2 by definition)
Material (fixed) inputs: R (grain radius, m), D0 (diffusion prefactor, m2/s), porosity (total, fraction), rho_bulk (kg/m3).
"""
import os, json, numpy as np, pandas as pd
import pm

PARAMS = ["ET", "dHS_H2", "phi1_appm", "phi2_appm", "DH1", "DH2"]
UNITS = {"ET": "eV/H", "dHS_H2": "eV/H2", "phi1_appm": "appm", "phi2_appm": "appm", "DH1": "eV/H2", "DH2": "eV/H2",
         "s_pct": "%", "a_appm": "appm", "phi_tot_appm": "appm", "ET_plus_dHS_half": "eV/H", "EDT1": "eV/H2", "EDT2": "eV/H2"}
MATERIAL = ["R", "D0", "porosity", "rho_bulk"]
KB = pm.KB; NC = 188160.0            # mol C per m3 of graphite (2260 kg/m3), used to express K_S in mol m-3 Pa-1/2
ROOT = pm.BASE


def path(p, sub=""):
    """resolve a file name: absolute, relative to the package root, or a bare name inside <root>/<sub> (with .csv/.json added)"""
    cands = [p, os.path.join(ROOT, p)]
    if sub:
        cands += [os.path.join(ROOT, sub, p), os.path.join(ROOT, sub, p + ".csv"), os.path.join(ROOT, sub, p + ".json")]
    for c in cands:
        if os.path.isfile(c):
            return os.path.abspath(c)
    raise FileNotFoundError(f"cannot find '{p}' (looked in {', '.join(cands)})")


def read_json(p):
    with open(path(p)) as f:
        return json.load(f)


def material(cfg, override=None):
    m = {k: cfg[k] for k in MATERIAL if k in cfg}
    m.update({k: v for k, v in (override or {}).items() if k in MATERIAL})
    miss = [k for k in MATERIAL if k not in m]
    if miss:
        raise KeyError(f"missing material inputs: {miss} (R in m, D0 in m2/s, porosity as fraction, rho_bulk in kg/m3)")
    return {k: float(v) for k, v in m.items()}


def read_steps(src):
    """schedule or data table: a CSV path or a list of dicts; needs columns P (Pa), T (K), t (s); optional HC (appm), dt (s)"""
    df = pd.DataFrame(src) if isinstance(src, list) else pd.read_csv(path(src, "data"))
    miss = [k for k in ("P", "T", "t") if k not in df]
    if miss:
        raise KeyError(f"step table needs columns P (Pa), T (K), t (s); missing {miss}")
    if (df.P < 0).any() or (df["T"] <= 0).any() or (df.t <= 0).any():
        raise ValueError("P must be >= 0, T > 0 and t > 0 in every step")
    return df.reset_index(drop=True)


def predict(par, steps, mat, mode="sequential", dt=1.0, Ng=64, prof=False):
    """model prediction for physical parameters `par` (dict, names in PARAMS) over a step table.
    Returns a DataFrame with mobile, trap1, trap2, pore and total H/C (appm) at the end of each step."""
    dts = steps["dt"].values if "dt" in steps else dt
    r = pm.sim_steps(par["ET"], par["dHS_H2"] / 2, par["phi1_appm"] * 1e-6, par["phi2_appm"] * 1e-6, par["DH1"], par["DH2"],
                     steps.P.values, steps["T"].values, steps.t.values, mat["R"], mode=mode, dt=dts, Ng=Ng, D0v=mat["D0"], prof=prof)
    out, profs = r if prof else (r, None)
    df = pd.DataFrame(out, columns=["mobile", "trap1", "trap2"])
    df["pore"] = pm.pore_HC(steps.P.values, steps["T"].values, mat["porosity"], mat["rho_bulk"])
    df["total"] = df[["mobile", "trap1", "trap2", "pore"]].sum(axis=1)
    return (df, profs) if prof else df


# ------------------------------------------------------------------------------------------------- fitting: settings and posterior
def fit_settings(cfg):
    """mode, noise model and sampling time step of a fit; defaults reproduce the PB-03 setups"""
    mixed = "a_appm" in cfg["ranges"]
    mode = cfg.get("mode", "independent" if mixed else "sequential")
    noise = cfg.get("noise", "mixed" if mixed else "relative")
    dt = float(cfg.get("dt", 10.0 if mode == "independent" else 4.0))
    if mode not in ("sequential", "independent") or noise not in ("relative", "mixed"):
        raise ValueError("mode must be 'sequential' or 'independent'; noise must be 'relative' or 'mixed'")
    if noise == "mixed" and "a_appm" not in cfg["ranges"]:
        raise KeyError("noise 'mixed' needs a range for a_appm (absolute noise floor, appm)")
    return mode, noise, dt


def bounds(cfg, noise):
    """prior bounds in the internal coordinates th = (ET, dHS per H, log10 phi1, log10 phi2, DH1, DH2, log10 s[, log10 a])"""
    r = cfg["ranges"]
    lo = [r["ET"][0], r["dHS_H2"][0] / 2, np.log10(r["phi1_appm"][0] * 1e-6), np.log10(r["phi2_appm"][0] * 1e-6), r["DH1"][0], r["DH2"][0], np.log10(r["s_pct"][0] / 100)]
    hi = [r["ET"][1], r["dHS_H2"][1] / 2, np.log10(r["phi1_appm"][1] * 1e-6), np.log10(r["phi2_appm"][1] * 1e-6), r["DH1"][1], r["DH2"][1], np.log10(r["s_pct"][1] / 100)]
    if noise == "mixed":
        lo.append(np.log10(r["a_appm"][0])); hi.append(np.log10(r["a_appm"][1]))
    return np.array(lo, float), np.array(hi, float)


def conv(x):
    """sampled coordinates x = (ET + dHS, dHS [eV/H], log10(phi1+phi2), log10(phi1/phi2), DH1, DH2, noise...) -> th (unit Jacobian)"""
    sg = 1.0 / (1.0 + 10.0 ** (-x[..., 3]))
    core = np.stack([x[..., 0] - x[..., 1], x[..., 1], x[..., 2] + np.log10(sg), x[..., 2] + np.log10(1 - sg), x[..., 4], x[..., 5]], -1)
    return np.concatenate([core, x[..., 6:]], -1)


def inv(th):
    th = np.asarray(th, float)
    return np.concatenate([[th[0] + th[1], th[1], np.log10(10 ** th[2] + 10 ** th[3]), th[2] - th[3], th[4], th[5]], th[6:]])


def th_to_par(th):
    return {"ET": th[0], "dHS_H2": 2 * th[1], "phi1_appm": 1e6 * 10 ** th[2], "phi2_appm": 1e6 * 10 ** th[3], "DH1": th[4], "DH2": th[5]}


class LogPost:
    """log-posterior of a fit (uniform priors on the ranges of the setup; log-uniform for site densities and noise).
    Picklable, so it can be evaluated in parallel processes."""

    def __init__(self, cfg):
        self.cfg = cfg; self.mode, self.noise, self.dt = fit_settings(cfg)
        self.data = read_steps(cfg["data"])
        if "HC" not in self.data:
            raise KeyError("the data file needs a column HC (measured H/C, appm)")
        self.y = self.data.HC.values.astype(float); self.N = len(self.y)
        self.mat = material(cfg); self.lo, self.hi = bounds(cfg, self.noise); self.ndim = len(self.lo)
        self.Ng = int(cfg.get("Ng", 64))

    def model(self, th, dt=None):
        return predict(th_to_par(th), self.data, self.mat, self.mode, self.dt if dt is None else dt, self.Ng)

    def __call__(self, x):
        with np.errstate(all="ignore"):
            th = conv(np.asarray(x, float))
        if not np.all(np.isfinite(th)) or np.any(th < self.lo) or np.any(th > self.hi) or th[4] >= th[5]:
            return -np.inf
        m = self.model(th).total.values
        if not np.all(np.isfinite(m)):
            return -np.inf
        s = 10 ** th[6]
        if self.noise == "relative":
            return float(-self.N * np.log(s) - 0.5 * np.sum(((m - self.y) / self.y) ** 2) / s ** 2)
        sig2 = (10 ** th[7]) ** 2 + (s * self.y) ** 2
        return float(-0.5 * np.sum(np.log(sig2)) - 0.5 * np.sum((m - self.y) ** 2 / sig2))


def chain_files(tag):
    return os.path.join(ROOT, "chains", f"chain_{tag}.npy"), os.path.join(ROOT, "chains", f"lnp_{tag}.npy"), os.path.join(ROOT, "chains", f"meta_{tag}.json")


def load_posterior(cfg, burn=None):
    """posterior samples after burn-in (default: first third of the chain), as physical parameters.
    Works for chains written by fit.py and for the stored PB-03 chains. Returns (samples DataFrame, lnp of the samples, chain, lnp, burn)."""
    ck, cl, cm = chain_files(cfg["tag"])
    ch, lp = np.load(ck), np.load(cl)
    if os.path.exists(cm):
        coords = json.load(open(cm))["coords"]
    else:                                               # PB-03 chains: isotherms in sampled coordinates, POCO in physical ones
        coords = "sampled" if ch.shape[2] == 7 else "physical"
    burn = ch.shape[0] // 3 if burn is None else int(burn)
    x = ch[burn:].reshape(-1, ch.shape[2]); l = lp[burn:].reshape(-1)
    th = conv(x) if coords == "sampled" else x
    df = pd.DataFrame({"ET": th[:, 0], "dHS_H2": 2 * th[:, 1], "phi1_appm": 1e6 * 10 ** th[:, 2], "phi2_appm": 1e6 * 10 ** th[:, 3],
                       "DH1": th[:, 4], "DH2": th[:, 5], "s_pct": 100 * 10 ** th[:, 6]})
    if th.shape[1] > 7:
        df["a_appm"] = 10 ** th[:, 7]
    return df, l, ch, lp, burn


def derived(df):
    """quantities derived from the samples: total site density, the energy combination constrained by isotherms,
    and the detrapping energies"""
    out = pd.DataFrame({"phi_tot_appm": df.phi1_appm + df.phi2_appm, "ET_plus_dHS_half": df.ET + df.dHS_H2 / 2,
                        "EDT1": 2 * df.ET + df.dHS_H2 - df.DH1, "EDT2": 2 * df.ET + df.dHS_H2 - df.DH2})
    return out


def D_KS(df, Tref, D0):
    """diffusion coefficient (m2/s) and Sieverts constant (mol m-3 Pa-1/2) at temperature Tref (K)"""
    kT = KB * Tref
    D = D0 * np.exp(-df.ET / kT)
    Ks = np.exp((-df.dHS_H2 / 2 + Tref * pm.DSS) / kT) * NC
    return D, Ks
