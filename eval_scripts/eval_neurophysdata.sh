#!/usr/bin/env bash
# Evaluate neurophysiological data runs with the metric settings used in the paper
# (paper_configs/neurophysdata.yaml).
#
# Usage:
#   eval_scripts/eval_neurophysdata.sh --results-dir DIR [DIR ...] [extra evaluate.py flags]
#
# e.g. --results-dir results/grid_search/neurophysdata
#
# Eval data is each run's data.path (no --eval-data). Runs use 200 forecast
# windows (neurophysdata.yaml trains with 50). Extra flags (e.g. --device 0,
# --checkpoint best, --num-workers 2) are passed through and override the
# settings below.
set -euo pipefail
cd "$(dirname "$0")/.."

M=state_space_divergence_gmm_with_delays
uv run python eval_scripts/evaluate.py \
  --metric-names "$M" \
  --metric-kwarg "$M.method=monte-carlo" \
  --metric-kwarg "$M.mc_num_samples=1000000" \
  --metric-kwarg "$M.batch_size=1024" \
  --metric-kwarg "$M.m=5" \
  --metric-kwarg "$M.tau=1634" \
  --generation-multiplier 3 \
  --warmup-steps 10000 \
  --forecast-horizon 128 \
  --n-windows 200 \
  --checkpoint latest \
  "$@"
