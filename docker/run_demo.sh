#!/usr/bin/env bash
# Headless demo: unit tests + MAP/GMM/ESGVI on bundled real UWB 'multi' trials + comparison
# against the bundled data/results/multi pickles. Env: TRIALS (default "1 5"), MAX_TIME (default config: 100 s).
set -u
cd /work
export PYTHONPATH=/work/src:/work/docker MPLBACKEND=Agg
TRIALS=${TRIALS:-"1 5"}
OUT=${OUT:-/tmp/gvi_out}
fail=0

echo "[demo] === unit tests (pytest) ==="
# Two upstream tests fail independently of the environment (known, see docker/REPLICATION_LOG.md):
#  test_mlg_proc_factor: uses np.identity(2) as covariance of a 3-dof SE(2) state (matmul shape error)
#  test_mlg_prior_proc_factor: allclose(atol=1e-7) on ~5e4-valued information matrices vs cubature result
KNOWN="test_mlg_proc_factor test_mlg_prior_proc_factor"
python -m pytest -q -rf -p jax_shim tests --deselect tests/test_esgvi_graph.py::test_build_graph > /tmp/pytest.log 2>&1
grep -E "^(FAILED|ERROR)|passed|failed" /tmp/pytest.log
for f in $(grep -E "^(FAILED|ERROR)" /tmp/pytest.log | sed -E 's/.*::([A-Za-z0-9_]+).*/\1/'); do
  case " $KNOWN " in *" $f "*) echo "[demo] known upstream test failure: $f";; *) echo "[demo] UNEXPECTED test failure: $f"; fail=1;; esac
done
echo "[demo] === tests/test_esgvi_graph.py::test_build_graph(end_time=0.3) (needs an argument, run directly) ==="
python -c "import jax_shim, sys; sys.path.insert(0,'tests'); import test_esgvi_graph as t; t.test_build_graph(end_time=0.3)" 2>&1 | tail -n 8
[ "${PIPESTATUS[0]}" -eq 0 ] || fail=1

# Trials run in parallel (each ESGVI solve is ~25 min single-trial on CPU for the 100 s horizon).
start=$(date +%s)
pids=()
for t in $TRIALS; do
  echo "[demo] === multi trial $t: MAP (asym. Cauchy) / MAP (GMM) / ESGVI (skew-Laplace) -> $OUT/trial_$t.log ==="
  mkdir -p "$OUT"
  python docker/run_trial.py "$t" "$OUT/run_$t" > "$OUT/trial_$t.log" 2>&1 &
  pids+=($!)
done
i=0
for t in $TRIALS; do
  if wait "${pids[$i]}"; then st=ok; else st=FAILED; fail=1; fi
  echo "[demo] --- trial $t ($st), example output: ---"
  grep -v -i "warn" "$OUT/trial_$t.log" | tail -n 9
  i=$((i+1))
done
echo "[demo] trials took $(( $(date +%s) - start )) s"

echo "[demo] === comparison with bundled data/results/multi ==="
python docker/compare_results.py --new "$OUT" --trials $TRIALS || fail=1

if [ $fail -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; exit 1; fi
