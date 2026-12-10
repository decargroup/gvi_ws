"""pytest plugin: tests/test_esgvi_graph.py imports `jax_compute_sparse_inverse`, which is
commented out upstream (src/gvi_ws/util/sparsity.py). Alias it to the pure-numpy version so the
module can be collected. Loaded with `pytest -p jax_shim` (docker/ on PYTHONPATH)."""
import gvi_ws.util.sparsity as _sp

if not hasattr(_sp, "jax_compute_sparse_inverse"):
    _sp.jax_compute_sparse_inverse = _sp.compute_sparse_inverse
