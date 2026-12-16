"""Driver for the PB-03 package. Run from anywhere:

    python run_all.py                 # rebuild results/ and figures/ from the stored chains (~3-5 min)
    python run_all.py --test          # quick installation test: 30 sampling steps on a temporary copy of the A3 case (~1 min)
    python run_all.py --resample      # re-run all posterior sampling from the setup ranges, then rebuild (~2 h on one core)
    python run_all.py --resample --steps 4500   # shorter re-sampling (check convergence before using the results)

See README.md for details.
"""
import os, sys, json, glob, shutil, subprocess, time, argparse

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, "code")
ISOTHERMS = ["IG110_R10", "A3_R5", "A3_R50"]          # IG-110 d = 20 um; A3 d = 10 um (main text) and 100 um (Supplementary)


def run(args, label):
    print(f"\n=== {label}: python {' '.join(args)}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable] + args, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"Step failed: {label}")
    print(f"=== {label} done in {time.time() - t0:.0f} s", flush=True)


def postprocess():
    run([os.path.join(CODE, "figures_isotherms.py")], "Figures 1-4, S1-S4 (isotherms)")
    run([os.path.join(CODE, "figures_causey.py"), "setups/setup_Causey_A.json", "0"], "Figure 5 (POCO AXF-5Q)")
    run([os.path.join(CODE, "check_timestep.py")], "Time-step check")
    run([os.path.join(CODE, "manuscript_values.py")], "Manuscript values")
    print("\nOutputs: figures/ (PNG 600 dpi and PDF), results/vals.json (all numbers in text and tables),"
          " results/causey_vals.json, results/dtcheck.json, results/D.npy")


def resample(steps):
    old = os.path.join(ROOT, "chains_previous", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(old, exist_ok=True)
    for f in glob.glob(os.path.join(ROOT, "chains", "*.npy")):
        shutil.move(f, old)
    print(f"Previous chains moved to {os.path.relpath(old, ROOT)}")
    for tag in ISOTHERMS:
        run([os.path.join(CODE, "sample_isotherm.py"), f"setups/setup_{tag}.json", str(steps)], f"Sampling {tag}")
    run([os.path.join(CODE, "sample_causey.py"), "setups/setup_Causey_A.json", str(steps)], "Sampling Causey_A")


def test():
    cfg = json.load(open(os.path.join(ROOT, "setups", "setup_A3_R5.json")))
    cfg["tag"] = "TEST_A3_R5"
    tmp = os.path.join(ROOT, "setups", "setup_TEST_A3_R5.json")
    json.dump(cfg, open(tmp, "w"), indent=1)
    try:
        run([os.path.join(CODE, "sample_isotherm.py"), "setups/setup_TEST_A3_R5.json", "30"], "Quick test (30 steps, A3 d = 10 um)")
        import numpy as np
        lp = np.load(os.path.join(ROOT, "chains", "lnp_TEST_A3_R5.npy"))
        print(f"Test chain: {lp.shape[0]} steps x {lp.shape[1]} walkers; log-posterior of the walkers rose from median "
              f"{np.median(lp[0]):.0f} to {np.median(lp[-1]):.0f} (a full run reaches ~79-80)")
        print("Installation OK.")
    finally:
        for f in [tmp] + glob.glob(os.path.join(ROOT, "chains", "*TEST_A3_R5.npy")):
            if os.path.exists(f):
                os.remove(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--resample", action="store_true", help="re-run all posterior sampling before post-processing")
    p.add_argument("--steps", type=int, default=13500, help="MCMC steps per case when re-sampling (default 13500)")
    p.add_argument("--test", action="store_true", help="quick installation test only")
    a = p.parse_args()
    if a.test:
        test()
    else:
        if a.resample:
            resample(a.steps)
        postprocess()
