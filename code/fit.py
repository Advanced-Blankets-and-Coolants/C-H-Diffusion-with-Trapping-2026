"""Bayesian fit of the model to any uptake data set (isotherm, isobar, time series...). See GUIDE.md, Section 5.

Usage (paths relative to the current folder or to the package root):
    python code/fit.py setups/<my_fit>.json <nsteps> [--cores N]

Walkers start at random inside the parameter ranges of the setup file (no pre-optimised start); the ranges are also the
uniform prior bounds (log-uniform for site densities and noise). The chain is written to chains/chain_<tag>.npy every 250
steps, with chains/lnp_<tag>.npy and chains/meta_<tag>.json; running the command again with a larger <nsteps> resumes it.
"""
import sys, os, json, time, argparse, hashlib, datetime
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("setup"); ap.add_argument("nsteps", type=int)
ap.add_argument("--cores", type=int, default=1, help="parallel processes for the walkers (default 1)")
args = ap.parse_args() if __name__ == "__main__" else None
SETUP = os.path.abspath(args.setup) if args and os.path.isfile(args.setup) else (args.setup if args else None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, emcee
import gt


def main():
    cfg = gt.read_json(SETUP); tag = cfg["tag"]
    lp = gt.LogPost(cfg); nd = lp.ndim; nw = int(cfg.get("walkers", 4 * nd))
    ck, cl, cm = gt.chain_files(tag)
    key = hashlib.sha1(json.dumps({k: cfg[k] for k in sorted(cfg) if k not in ("walkers_note", "comment")}, sort_keys=True).encode()
                       + open(gt.path(cfg["data"], "data"), "rb").read()).hexdigest()[:12]
    if os.path.exists(ck):
        if not os.path.exists(cm):
            sys.exit(f"chains/chain_{tag}.npy belongs to the PB-03 results (no meta file). Give the fit a new 'tag'.")
        meta = json.load(open(cm))
        if meta.get("setup_hash") != key:
            sys.exit(f"chain '{tag}' was produced with a different setup or data file. Use a new 'tag', or move "
                     f"chains/*_{tag}.* away to start over.")
        old, oldl = np.load(ck), np.load(cl); p0 = old[-1]; done = old.shape[0]
        print(f"resuming '{tag}' at step {done}", flush=True)
    else:
        rng = np.random.default_rng(int(cfg.get("seed", 29))); p0 = []; tries = 0
        while len(p0) < nw:                                # random draws inside the user-provided ranges
            x = gt.inv(rng.uniform(lp.lo, lp.hi)); tries += 1
            if np.isfinite(lp(x)):
                p0.append(x)
            if tries > 200 * nw:
                sys.exit("could not find valid starting points: check the ranges (DH1 must be below DH2)")
        p0 = np.array(p0); old = None; done = 0
        json.dump({"tag": tag, "coords": "sampled", "mode": lp.mode, "noise": lp.noise, "dt": lp.dt, "walkers": nw,
                   "setup": os.path.relpath(SETUP, gt.ROOT) if SETUP.startswith(gt.ROOT) else SETUP, "setup_hash": key,
                   "started": datetime.datetime.now().isoformat(timespec="seconds")}, open(cm, "w"), indent=1)
    if args.nsteps <= done:
        print(f"chain '{tag}' already has {done} steps", flush=True); return
    pool = None
    if args.cores > 1:
        import multiprocessing as mp
        pool = mp.Pool(args.cores)
    sampler = emcee.EnsembleSampler(nw, nd, lp, pool=pool, moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)])
    t0 = time.time()
    def save():
        c, l = sampler.get_chain(), sampler.get_log_prob()
        if old is not None:
            c, l = np.concatenate([old, c]), np.concatenate([oldl, l])
        np.save(ck, c); np.save(cl, l); return l
    print(f"fitting '{tag}': {lp.N} points, mode {lp.mode}, noise {lp.noise}, dt {lp.dt:g} s, {nw} walkers, "
          f"steps {done} -> {args.nsteps}", flush=True)
    for i, _ in enumerate(sampler.sample(p0, iterations=args.nsteps - done)):
        if (i + 1) % 250 == 0 or i == 0:
            l = save()[-1]
            print(f"{tag} step {done + i + 1}/{args.nsteps} acceptance {np.mean(sampler.acceptance_fraction):.2f} "
                  f"lnp min/median/max {l.min():.1f}/{np.median(l):.1f}/{l.max():.1f} ({time.time() - t0:.0f} s)", flush=True)
    save()
    if pool:
        pool.close()
    print(f"DONE {tag}: next, python code/summarize.py {os.path.relpath(SETUP)}", flush=True)


if __name__ == "__main__":
    main()
