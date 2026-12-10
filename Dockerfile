# Replication Dockerfile for decargroup/gvi_ws (RAL 2026, ESGVI with non-Gaussian factors, UWB localization)
#
# Build:
#   docker build --progress=plain -t osrr/decargroup__gvi_ws:demo .
# Run the default demo (unit tests + MAP/GMM/ESGVI on bundled real "multi" trials, CPU only):
#   docker run --rm --name osrr_gvi_ws osrr/decargroup__gvi_ws:demo
# Choose trials / time horizon:
#   docker run --rm --name osrr_gvi_ws -e TRIALS="1 5" -e MAX_TIME=100 osrr/decargroup__gvi_ws:demo
# Only summarize the bundled (pre-computed) results:
#   docker run --rm --name osrr_gvi_ws osrr/decargroup__gvi_ws:demo python docker/compare_results.py --bundled-only
#
# Notes: pymocap (private git+ssh dep), bagpy/rosbags/rospkg are only needed for the raw-bag
# export scripts (data/real/plot_*.py) and are not installed. navlie/pymlg pinned to commits.
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential libsuitesparse-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 scikit-learn==1.7.0 \
        matplotlib==3.10.3 seaborn==0.13.2 evo==1.31.1 csaps==1.3.2 \
        ruamel.yaml==0.18.10 PyYAML==6.0.2 tqdm==4.67.1 joblib pytest cython \
    && pip install --no-build-isolation scikit-sparse==0.4.16 \
    && pip install --no-deps "pymlg @ git+https://github.com/decargroup/pymlg@8e6dc5ea61327ddfc2c8c1d16f276ae829f22db8" \
    && pip install --no-deps "navlie @ git+https://github.com/decargroup/navlie@79c46466d09a69adfb4f879eb8f6ac531a059ec9"

WORKDIR /work
COPY . /work
ENV PYTHONPATH=/work/src
RUN chmod +x docker/run_demo.sh && python -c "import navlie, pymlg, sksparse, gvi_ws.graph.esgvi; print('imports ok')"

CMD ["bash", "docker/run_demo.sh"]
