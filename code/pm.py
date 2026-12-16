"""Model: diffusion with two trapping sites in a spherical graphite grain (paper model of PB-03;
coupled solver: backward-Euler finite volumes, trapping eliminated analytically, Newton + Thomas). Also sets the package root as
working directory, so that all scripts use paths relative to the package. See README.md."""
import os, json, numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # package root
os.chdir(BASE)
from numba import njit

KB = 8.617e-5; LAM2 = (2.464e-10) ** 2; D0 = 4e-6; DSS = -1.25e-3


@njit(cache=True)
def march(c, Tr, lo, di, up, phi, kdt, Kt, dt, Cs, nsteps, ignore):
    Ng = c.shape[0]; nT = Tr.shape[0]
    cold = np.empty(Ng); cn = np.empty(Ng); F = np.empty(Ng); Jd = np.empty(Ng)
    cp = np.empty(Ng); dp = np.empty(Ng); dlt = np.empty(Ng); Told = np.empty((nT, Ng))
    for step in range(nsteps):
        if ignore:
            for j in range(Ng):
                c[j] = Cs
            for i in range(nT):
                a = Kt * Cs + kdt[i]; Sp = Kt * Cs * phi[i] / a; ex = np.exp(-a * dt)
                for j in range(Ng):
                    Tr[i, j] = (Tr[i, j] - Sp) * ex + Sp
            continue
        c[Ng - 1] = Cs
        for j in range(Ng):
            cold[j] = c[j]; cn[j] = c[j]
            for i in range(nT):
                Told[i, j] = Tr[i, j]
        scale = Cs
        for j in range(Ng):
            if cold[j] > scale:
                scale = cold[j]
        if scale <= 0.0:
            scale = 1e-30
        for it in range(50):
            F[0] = cn[0] - cn[1]; Jd[0] = di[0]
            F[Ng - 1] = cn[Ng - 1] - Cs; Jd[Ng - 1] = di[Ng - 1]
            for j in range(1, Ng - 1):
                f = lo[j] * cn[j - 1] + di[j] * cn[j] + up[j] * cn[j + 1] - cold[j]
                jd = di[j]
                for i in range(nT):
                    a = dt * Kt * phi[i]; b = dt * Kt; e = dt * kdt[i]
                    den = 1.0 + b * cn[j] + e
                    Tn = (Told[i, j] + a * cn[j]) / den
                    f += Tn - Told[i, j]
                    jd += (a * (1.0 + e) - b * Told[i, j]) / (den * den)
                F[j] = f; Jd[j] = jd
            cp[0] = up[0] / Jd[0]; dp[0] = -F[0] / Jd[0]
            for j in range(1, Ng):
                m = Jd[j] - lo[j] * cp[j - 1]
                cp[j] = up[j] / m if j < Ng - 1 else 0.0
                dp[j] = (-F[j] - lo[j] * dp[j - 1]) / m
            dlt[Ng - 1] = dp[Ng - 1]
            for j in range(Ng - 2, -1, -1):
                dlt[j] = dp[j] - cp[j] * dlt[j + 1]
            mx = 0.0
            for j in range(Ng):
                cn[j] += dlt[j]
                if cn[j] < 0.0:
                    cn[j] = 0.0
                if abs(dlt[j]) > mx:
                    mx = abs(dlt[j])
            if mx <= 1e-12 * scale:
                break
        for j in range(Ng):
            c[j] = cn[j]
            for i in range(nT):
                den = 1.0 + dt * (Kt * cn[j] + kdt[i])
                Tr[i, j] = (Told[i, j] + dt * Kt * phi[i] * cn[j]) / den


def hc(mesh, v):
    r1, r0 = mesh[1:], mesh[:-1]
    dV = r1 ** 3 - r0 ** 3
    avg = (v[1:] * r1 ** 2 + v[:-1] * r0 ** 2) / (r1 ** 2 + r0 ** 2)
    return float(np.sum(avg * dV) / mesh[-1] ** 3)


def sim(ET, dHS, p1, p2, h1, h2, P, R, T=973.0, dwell=300.0, dt=1.0, Ng=64, prof=False):
    """ET eV/H, dHS eV/H, p1/p2 H/C, h1/h2 eV/H2, P array (Pa). Returns appm arrays (mobile, trap1, trap2)
    at the end of each dwell (and final radial profiles if prof)."""
    kT = KB * T
    Ks = np.exp((-dHS + T * DSS) / kT); D = D0 * np.exp(-ET / kT)
    phi = np.array([p1, p2]); E = ET + dHS - 0.5 * np.array([h1, h2])
    kdt = (D0 / LAM2) * np.exp(-E / kT); Kt = D / LAM2
    Cs0 = Ks * np.sqrt(P[0]); Deff = D * Cs0 / (Cs0 + phi.sum())
    dxmin = 0.25 * np.sqrt(Deff * 0.5 * dwell)
    k = np.log(dxmin / R) / np.log(1.0 / (Ng - 1)); ignore = False
    if k < 1:
        if k <= 0:
            ignore = True; n = 3
        else:
            n = max(int(np.ceil(R / dxmin)), Ng)
        mesh = np.linspace(0, R, n)
    else:
        mesh = R * (1 - (1 - np.linspace(0, 1, Ng)) ** k)
    n = len(mesh); lo = np.zeros(n); di = np.ones(n); up = np.zeros(n)
    for j in range(1, n - 1):
        dr, dl = mesh[j + 1] - mesh[j], mesh[j] - mesh[j - 1]; dc = 0.5 * (dr + dl); r = mesh[j]
        rl, rr = 0.5 * (mesh[j] + mesh[j - 1]), 0.5 * (mesh[j] + mesh[j + 1])
        lo[j] = -(dt / r ** 2) * rl ** 2 / (dc * dl) * D
        di[j] = 1.0 + (dt / r ** 2) * ((rl ** 2 / dl + rr ** 2 / dr) / dc) * D
        up[j] = -(dt / r ** 2) * rr ** 2 / (dc * dr) * D
    up[0] = -1.0
    c = np.zeros(n); Tr = np.zeros((2, n)); out = np.zeros((len(P), 3))
    for i, p in enumerate(P):
        Cs = Ks * np.sqrt(p); c[n - 1] = Cs
        if ignore:
            c[:] = Cs
        c[0] = c[1]; Tr[:, 0] = Tr[:, 1]
        march(c, Tr, lo, di, up, phi, kdt, Kt, dt, Cs, int(dwell // dt), ignore)
        out[i] = hc(mesh, c), hc(mesh, Tr[0]), hc(mesh, Tr[1])
    out *= 1e6
    return (out, mesh, c.copy(), Tr.copy()) if prof else out


def setup(tag):
    """settings of one case (setups/setup_<tag>.json)"""
    return json.load(open(f"setups/setup_{tag}.json"))


def pore_HC(P, T, porosity, rho_bulk):
    """H/C (appm) of H2 gas in the pores: ideal gas in the total porosity, per carbon atom of the sample (bulk density in kg/m3)"""
    return 1e6 * 2 * porosity * np.asarray(P) / (8.314 * np.asarray(T)) / (rho_bulk / 0.012)


def load(cfg):
    """isotherm data of a case: pressure (Pa), measured H/C (appm), pore-gas H/C (appm), experimental error (appm)"""
    df = pd.read_csv(f"data/{cfg['data']}.csv")
    pore = pore_HC(df.P.values, df["T"].values, cfg["porosity"], cfg["rho_bulk"])
    return df.P.values, df.HC.values, pore, df.err.values


# ---------------------------------------------------------------------------------------------------------------------------
# General schedules (used by simulate.py, fit.py and summarize.py; see GUIDE.md). sim() above is left unchanged: it is the
# function behind the PB-03 results. sim_steps() gives bit-identical results for the PB-03 cases (tested in test_tools.py).

def _mesh(R, dxmin, Ng):
    """radial mesh (same rule as sim): graded towards the surface so that the first cell resolves dxmin"""
    k = np.log(dxmin / R) / np.log(1.0 / (Ng - 1)); ignore = False
    if k < 1:
        if k <= 0:
            ignore = True; n = 3
        else:
            n = max(int(np.ceil(R / dxmin)), Ng)
        return np.linspace(0, R, n), ignore
    return R * (1 - (1 - np.linspace(0, 1, Ng)) ** k), ignore


def _coef(mesh, D, dt):
    n = len(mesh); lo = np.zeros(n); di = np.ones(n); up = np.zeros(n)
    for j in range(1, n - 1):
        dr, dl = mesh[j + 1] - mesh[j], mesh[j] - mesh[j - 1]; dc = 0.5 * (dr + dl); r = mesh[j]
        rl, rr = 0.5 * (mesh[j] + mesh[j - 1]), 0.5 * (mesh[j] + mesh[j + 1])
        lo[j] = -(dt / r ** 2) * rl ** 2 / (dc * dl) * D
        di[j] = 1.0 + (dt / r ** 2) * ((rl ** 2 / dl + rr ** 2 / dr) / dc) * D
        up[j] = -(dt / r ** 2) * rr ** 2 / (dc * dr) * D
    up[0] = -1.0
    return lo, di, up


def sim_steps(ET, dHS, p1, p2, h1, h2, P, T, t, R, mode="sequential", dt=1.0, Ng=64, D0v=None, prof=False):
    """Same physics as sim() for a general schedule of steps.
    ET eV/H, dHS eV/H (= dH_S per H2 / 2), p1/p2 site densities (H/C, not appm), h1/h2 eV/H2.
    P (Pa), T (K), t (s): arrays, one value per step (P = 0 gives desorption into vacuum).
    mode 'sequential': each step starts from the end state of the previous one (isotherms, desorption, any history);
         'independent': each step starts from an empty grain (a fresh sample per point, e.g. Causey et al. 1986).
    dt: time step (s), scalar or one value per step; a step whose duration is not a multiple of dt ends with a shorter step.
    D0v: diffusion prefactor (m2/s); default: the module value pm.D0.
    Returns an array (nsteps, 3) in appm: mobile, trap 1, trap 2 at the end of each step; with prof=True also a list of
    (mesh, mobile profile, trapped profiles) per step (H/C, not appm)."""
    D0v = D0 if D0v is None else D0v
    P = np.atleast_1d(np.asarray(P, float)); n_st = len(P)
    T = np.broadcast_to(np.asarray(T, float), (n_st,)); t = np.broadcast_to(np.asarray(t, float), (n_st,))
    dts = np.broadcast_to(np.asarray(dt, float), (n_st,))
    phi = np.array([p1, p2])
    def rates(Ti):
        kT = KB * Ti
        Ks = np.exp((-dHS + Ti * DSS) / kT); D = D0v * np.exp(-ET / kT)
        E = ET + dHS - 0.5 * np.array([h1, h2])
        return Ks, D, (D0v / LAM2) * np.exp(-E / kT), D / LAM2
    def dxmin_of(i):
        Ks, D, _, _ = rates(T[i])
        Cs0 = Ks * np.sqrt(P[i]); Deff = D * Cs0 / (Cs0 + phi.sum())
        return 0.25 * np.sqrt(Deff * 0.5 * t[i])
    if mode == "sequential":
        live = [i for i in range(n_st) if P[i] > 0]
        if live:
            dxmin = min(dxmin_of(i) for i in live)
        else:
            D = rates(T.min())[1]; dxmin = 0.25 * np.sqrt(D * 0.5 * t.min())
        mesh, ignore = _mesh(R, dxmin, Ng)
    elif mode != "independent":
        raise ValueError("mode must be 'sequential' or 'independent'")
    out = np.zeros((n_st, 3)); profiles = []; cache = {}
    c = Tr = None
    for i in range(n_st):
        if mode == "independent":
            mesh, ignore = _mesh(R, dxmin_of(i), Ng); cache = {}; c = None
        if c is None:
            c = np.zeros(len(mesh)); Tr = np.zeros((2, len(mesh)))
        Ks, D, kdt, Kt = rates(T[i])
        Cs = Ks * np.sqrt(P[i]); c[-1] = Cs
        if ignore:
            c[:] = Cs
        c[0] = c[1]; Tr[:, 0] = Tr[:, 1]
        nfull = int(t[i] // dts[i]); rem = t[i] - nfull * dts[i]
        for h, ns in ((dts[i], nfull), (rem, 1)):
            if ns < 1 or h <= 1e-9 * max(dts[i], 1.0):
                continue
            key = (T[i], h)
            if key not in cache:
                cache[key] = _coef(mesh, D, h)
            lo, di, up = cache[key]
            march(c, Tr, lo, di, up, phi, kdt, Kt, h, Cs, ns, ignore)
        out[i] = hc(mesh, c), hc(mesh, Tr[0]), hc(mesh, Tr[1])
        if prof:
            profiles.append((mesh.copy(), c.copy(), Tr.copy()))
    out *= 1e6
    return (out, profiles) if prof else out
