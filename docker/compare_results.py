"""Compute position/heading RMSE and aNEES for MAP (Cauchy), MAP (GMM) and ESGVI from result
pickles, for the bundled data/results/multi and (optionally) freshly re-run results.
Usage: python docker/compare_results.py [--bundled-only] [--new DIR] [--trials 1 5]"""
import argparse, os, pickle, numpy as np

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--bundled-only", action="store_true")
ap.add_argument("--new", default="/tmp/gvi_out")
ap.add_argument("--trials", nargs="*", type=int, default=None)
a = ap.parse_args()

KEYS = [("map", "results_map", "MAP-Cauchy"), ("gmm", "results_gmm", "MAP-GMM"), ("gvi", "results_gvi", "ESGVI")]

def metrics(r):
    e = r.error
    # pos RMSE as printed by examples/multi_localization.py (mean over x,y components) and
    # paper Eq. 27 style (Euclidean norm of the translation error) = sqrt(2) * per-axis value
    return (np.sqrt(np.mean(e[:, 1:] ** 2)), np.sqrt(np.mean(np.sum(e[:, 1:] ** 2, axis=1))),
            np.sqrt(np.mean(e[:, 0] ** 2)), float(np.mean(r.nees / r.dof)), len(r.stamp))

def load(d, trial):
    res = {}
    for pre, key, name in KEYS:
        p = os.path.join(d, f"{pre}_results_{trial}.pkl")
        if os.path.exists(p):
            with open(p, "rb") as f:
                res[name] = metrics(pickle.load(f)[key])
    return res

bdir = os.path.join(repo, "data", "results", "multi")
trials = a.trials if a.trials is not None else list(range(10))
print("trial | source  | method     | pos RMSE/axis (m) | pos RMSE eucl (m) | head RMSE (rad) | aNEES  | poses")
agg = {}
for t in trials:
    srcs = [("bundled", bdir)] + ([] if a.bundled_only else [("rerun", os.path.join(a.new, f"run_{t}", "data", "results", "multi"))])
    for src, d in srcs:
        for name, (pr, pe, hr, an, n) in load(d, t).items():
            print(f"{t:5d} | {src:7s} | {name:10s} | {pr:17.4f} | {pe:17.4f} | {hr:15.4f} | {an:6.2f} | {n}")
            agg.setdefault((src, name), []).append((pr, pe, hr, an))
print("--- mean over listed trials ---")
for (src, name), v in sorted(agg.items()):
    v = np.array(v)
    print(f"{src:7s} | {name:10s} | pos RMSE/axis {v[:,0].mean():.4f} m | eucl {v[:,1].mean():.4f} m | head RMSE {v[:,2].mean():.4f} rad | aNEES {v[:,3].mean():.2f} (median {np.median(v[:,3]):.2f}) | n={len(v)}")
