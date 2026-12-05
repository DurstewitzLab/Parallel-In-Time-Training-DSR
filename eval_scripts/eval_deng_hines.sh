#!/usr/bin/env bash
# Evaluate Deng-Hines runs with the metric settings used in the paper
# (paper_configs/deng_hines.yaml, deng_hines_lssm.yaml).
#
# Usage:
#   eval_scripts/eval_deng_hines.sh --results-dir DIR [DIR ...] [extra evaluate.py flags]
#
# e.g. --results-dir results/grid_search/Deng_Hines \
#                    results/grid_search/Deng_Hines_LSSM
#
# Eval data is the held-out clean test split; each run's data.observed_dims
# still selects dimension 0. All runs use 200 forecast windows (deng_hines.yaml
# trains with 100). Extra flags (e.g. --device 0, --checkpoint best,
# --num-workers 2) are passed through and override the settings below.
set -euo pipefail
cd "$(dirname "$0")/.."

M=state_space_divergence_gmm_with_delays
uv run python eval_scripts/evaluate.py \
  --metric-names "$M" \
  --metric-kwarg "$M.method=monte-carlo" \
  --metric-kwarg "$M.mc_num_samples=1000000" \
  --metric-kwarg "$M.batch_size=2048" \
  --metric-kwarg "$M.m=5" \
  --metric-kwarg "$M.tau=350" \
  --generation-multiplier 3 \
  --warmup-steps 16384 \
  --forecast-horizon 128 \
  --n-windows 200 \
  --eval-data data/deng-hines-dataset-test.npy \
  --checkpoint latest \
  "$@"
