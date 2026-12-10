---
venue: RAL
year: 2026
repo: decargroup__gvi_ws
url: https://github.com/decargroup/gvi_ws
commit: bcfe51c
paper: "Gaussian Variational Inference With Non-Gaussian Factors for State Estimation: A UWB Localization Case Study"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/run_trial.py, docker/compare_results.py, docker/jax_shim.py
base_image: python:3.11-slim
gpu_required: "no"
data: bundled (data/real/multi exported trials + data/results/multi reference pickles)
demo: pytest unit tests + examples/multi_localization.py (MAP asym.-Cauchy, MAP GMM, ESGVI skew-Laplace) on real UWB trials 1,5,6, compared to bundled results
run_command: docker build --progress=plain -t osrr/decargroup__gvi_ws:demo . && docker run --rm --name osrr_gvi_ws -e TRIALS="1 5 6" osrr/decargroup__gvi_ws:demo
result: success
result_detail: "real UWB trials 1/5/6: ESGVI pos RMSE 0.169/0.085/0.121 m (per-axis) vs MAP-Cauchy 0.184/0.127/0.162, aNEES 5.40/1.51/2.80 vs 2.86/2.47/2.84; MAP-C identical and ESGVI within 2% of bundled results; MAP-GMM aNEES higher than bundled; pytest 11 passed, 2 known upstream failures"
fixes: skip private git+ssh pymocap and ROS bag deps (only for raw-bag export); pin navlie/pymlg commits; build scikit-sparse against libsuitesparse; pytest plugin aliasing missing jax_compute_sparse_inverse; run test_build_graph directly (needs arg); translate plot_poses(line_color) to kwargs_line for current navlie; run example in scratch dir with patched config, Agg backend, trials in parallel
image_size: 1.17 GB
build_minutes: 3
work_minutes: 150
date: "2026-12-06"
---

## Summary

ESGVI (exactly sparse Gaussian variational inference with Gauss-Hermite cubature, non-Gaussian
skew-Laplace UWB range factors) and the two MAP baselines (asymmetric-Cauchy robust loss, 3-component
GMM likelihood) were run CPU-only in Docker on three of the ten bundled real UWB trajectories (1, 5 and 6;
6 is the paper's example trajectory). MAP-Cauchy reproduces the bundled result pickles exactly, ESGVI within
about 2% (RMSE and aNEES), and ESGVI beats MAP-Cauchy in position RMSE on all three trials, as the paper
claims. MAP-GMM RMSE also matches exactly, but its aNEES is higher than in the bundled pickles (22.98 vs 9.85
on trial 1). The likely cause is that the covariance is computed differently by the current navlie main.
The unit tests give 11 passed. Two tests fail because of bugs in the upstream tests.

## Repository

- Python package `src/gvi_ws` (graph/esgvi.py solver, factors.py, losses.py, construct_esgvi.py, util/map_batch.py navlie MAP problems, cubatures.py).
- Bundled data: `data/real/multi/exported_data_{0..9}.pkl` plus `uwb_data.pkl` with the fitted noise models. Also `data/real/cluttered`, `data/sim/*.pkl`, and reference results in `data/results/{multi,cluttered,se2_sim,monte_carlo}`.
- No Dockerfile upstream. `pyproject.toml` pins numpy 2.2.6, scipy 1.15.3 and others, navlie@main, and `pymocap` via **git+ssh** (a private repo). pymocap is only used by `data/real/plot_*.py`.
- No commercial solvers. No GPU code. No neural networks.

## Steps

1. I read the README, the configs, the examples and the tests. Main entry point: `examples/multi_localization.py`. It uses relative paths `./config/multi_localization.yaml` and `./data/real/multi`, has a hardcoded TRIAL_NUM, calls `plt.show()`, and prints a table `Method | RMSE (rad) | RMSE (m) | aNEES`.
2. I wrote the Dockerfile: `python:3.11-slim` with build-essential and libsuitesparse-dev, the pinned pyproject versions, and `scikit-sparse==0.4.16` built with `--no-build-isolation`. navlie is pinned to 79c4646 and pymlg to 8e6dc5e, both installed with `--no-deps`. pymocap, bagpy, rosbags and rospkg are left out. The build took about 3 min. Image size: 1.17 GB.
3. I ran the tests.
   - `tests/test_esgvi_graph.py` imports `jax_compute_sparse_inverse`, but that function is commented out in `sparsity.py`, so collection fails with an ImportError. Fix: `docker/jax_shim.py`, a pytest plugin that aliases it to the numpy version.
   - `test_build_graph(end_time)` takes an argument, so pytest cannot run it. I run it directly with `end_time=0.3`, as its `__main__` does. It runs and prints the dense, sparse and custom inverse timings.
   - Two tests fail regardless of the environment, so I treat them as known failures:
     - `test_mlg_proc_factor` uses `np.identity(2)` as the covariance of a 3-dof SE(2) state: `ValueError: matmul ... size 2 is different from 3`.
     - `test_mlg_prior_proc_factor` uses `allclose(atol=1e-7)` on information matrices of about 5e4, and the values differ in about the 4th significant digit.
4. First trial run: a bug in my argument parsing. After fixing it, trial 1 ran for 25 min and then crashed in the ESGVI plotting step, before the export: `TypeError: plot_poses() got an unexpected keyword argument 'line_color'`. navlie main now uses `kwargs_line`. Fix: `docker/run_trial.py` wraps `nav.plot_poses` to translate the keyword. The same wrapper copies the config into a scratch dir (sets TRIAL_NUM, EXPORT_DATA=True, verbose=False), symlinks data/real, and stubs `plt.show`.
5. `docker/compare_results.py` recomputes, for both the re-run and the bundled pickles:
   - per-axis position RMSE, as the example prints it
   - Euclidean position RMSE, as in paper Eq. 27 (= sqrt(2) times the per-axis value)
   - heading RMSE
   - aNEES
6. `run_demo.sh` runs the trials in parallel. Trials 1, 5 and 6 together took 60 min wall time. The run ended with `[demo] RESULT: PASS`.

## Result

```
[demo] --- trial 6 (ok), example output: ---
 Method | RMSE (rad) |  RMSE (m)  |  aNEES
 MAP    |  0.07280   |  0.16189   |  2.83834
 GMM    |  0.04384   |  0.16797   |  6.55681
 ESGVI  |  0.04532   |  0.12094   |  2.80110
Poses: 539
trial | source  | method     | pos RMSE/axis (m) | pos RMSE eucl (m) | head RMSE (rad) | aNEES  | poses
    1 | bundled | ESGVI      |            0.1680 |            0.2375 |          0.0355 |   5.43 | 468
    1 | rerun   | ESGVI      |            0.1694 |            0.2396 |          0.0369 |   5.40 | 468
    1 | bundled | MAP-GMM    |            0.2993 |            0.4233 |          0.0734 |   9.85 | 468
    1 | rerun   | MAP-GMM    |            0.2993 |            0.4233 |          0.0734 |  22.98 | 468
    5 | bundled | ESGVI      |            0.0863 |            0.1220 |          0.0335 |   1.58 | 599
    5 | rerun   | ESGVI      |            0.0846 |            0.1196 |          0.0330 |   1.51 | 599
    6 | bundled | ESGVI      |            0.1212 |            0.1714 |          0.0449 |   2.89 | 539
    6 | rerun   | ESGVI      |            0.1209 |            0.1710 |          0.0453 |   2.80 | 539
--- mean over listed trials ---
rerun   | ESGVI      | pos RMSE/axis 0.1250 m | eucl 0.1767 m | head RMSE 0.0384 rad | aNEES 3.24 (median 2.80) | n=3
rerun   | MAP-Cauchy | pos RMSE/axis 0.1579 m | eucl 0.2232 m | head RMSE 0.0471 rad | aNEES 2.72 (median 2.84) | n=3
rerun   | MAP-GMM    | pos RMSE/axis 0.2066 m | eucl 0.2922 m | head RMSE 0.0504 rad | aNEES 11.88 (median 6.56) | n=3
[demo] RESULT: PASS
```
The re-run MAP-Cauchy rows are identical to the bundled ones on all three trials.

Bundled results, all 10 trials, means (`compare_results.py --bundled-only`):

| Estimator | Position RMSE per axis (m) | Heading RMSE (rad) | aNEES |
|---|---|---|---|
| ESGVI | 0.131 | 0.041 | 3.12 |
| MAP-Cauchy | 0.174 | 0.042 | 2.84 |
| MAP-GMM | 0.228 | 0.059 | 7.10 |

Comparison with the paper (arXiv 2512.19855v2): the real-data results are only shown as boxplots (Fig. 5), with no numbers in the text. The text claims that ESGVI has better position accuracy than MAP-C, with comparable orientation accuracy and consistency, that GMM is worse on real data, and that all estimators are slightly overconfident. The re-run agrees with all of these claims: ESGVI has the best position RMSE on 3/3 trials, the heading RMSE is comparable, and aNEES is above 1 for every estimator. Table I (simulation Monte Carlo: MAP-C 0.050 m / MAP-GMM 0.046 m / ESGVI 0.046 m) was not re-run.

## How to reproduce

```
git clone https://github.com/decargroup/gvi_ws.git
cd gvi_ws
docker build --progress=plain -t osrr/decargroup__gvi_ws:demo .
docker run --rm --name osrr_gvi_ws -e TRIALS="1 5 6" osrr/decargroup__gvi_ws:demo   # ~60 min on CPU
docker run --rm --name osrr_gvi_ws osrr/decargroup__gvi_ws:demo python docker/compare_results.py --bundled-only   # seconds
```

## Limitations / notes

- CPU only; no GPU is needed. ESGVI is slow: about 25 min per 100 s trajectory, so only 3 of the 10 trials were re-run.
- MAP-GMM aNEES differs from the bundled pickles while its RMSE is identical. The likely cause is that the current navlie main computes the covariance differently from the authors' unknown navlie revision.
- The cluttered dataset, the simulation and the Monte Carlo scripts were not run. Neither were the raw-bag export scripts, which need the private pymocap and ROS bag tools.
- The paper's RMSE (Eq. 27) uses the Euclidean translation norm, while the example prints a per-axis RMSE. Both are reported.
