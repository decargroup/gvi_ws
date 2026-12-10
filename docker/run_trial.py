"""Run examples/multi_localization.py (MAP-Cauchy, MAP-GMM, ESGVI) headless on one bundled
real 'multi' trial, in a scratch working dir, so upstream files are never modified.
Usage: python docker/run_trial.py TRIAL [OUTDIR]   (env MAX_TIME overrides the config horizon)"""
import os, sys, runpy, yaml, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
trial = int(sys.argv[1])
max_time = float(os.environ["MAX_TIME"]) if os.environ.get("MAX_TIME") else None
out = sys.argv[2] if len(sys.argv) > 2 else f"/tmp/gvi_run_{trial}"

os.makedirs(os.path.join(out, "config"), exist_ok=True)
os.makedirs(os.path.join(out, "data"), exist_ok=True)
link = os.path.join(out, "data", "real")
if not os.path.exists(link):
    os.symlink(os.path.join(repo, "data", "real"), link)
with open(os.path.join(repo, "config", "multi_localization.yaml")) as f:
    cfg = yaml.safe_load(f)
cfg["TRIAL_NUM"] = trial
cfg["EXPORT_DATA"] = True  # write results under OUTDIR/data/results/multi
cfg["verbose"] = False
if max_time is not None:
    cfg["MAX_TIME"] = max_time
with open(os.path.join(out, "config", "multi_localization.yaml"), "w") as f:
    yaml.safe_dump(cfg, f)

plt.show = lambda *a, **k: plt.close("all")

# navlie main renamed plot_poses(line_color=...) -> kwargs_line={"color": ...}; the example uses the
# old keyword (crashes after ESGVI finished, before export). Translate it here (plotting only).
import navlie as nav
_plot_poses = nav.plot_poses
def _plot_poses_compat(*a, line_color=None, **k):
    if line_color is not None:
        k.setdefault("kwargs_line", {})["color"] = line_color
    return _plot_poses(*a, **k)
nav.plot_poses = _plot_poses_compat
os.chdir(out)
print(f"[demo] trial {trial}: MAX_TIME={cfg['MAX_TIME']} -> {out}", flush=True)
runpy.run_path(os.path.join(repo, "examples", "multi_localization.py"), run_name="__main__")
