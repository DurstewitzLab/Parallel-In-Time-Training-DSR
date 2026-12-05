#!/usr/bin/env bash
# Evaluate bursting-neuron runs with the metric settings used in the paper (paper_configs/Fig3A_bn.yaml).
#
# Usage:
#   eval_scripts/eval_bursting_neuron.sh --results-dir DIR [DIR ...] [extra evaluate.py flags]
#
# Eval data is the held-out trajectory data/bursting-neuron-dataset-test.npy.
# Warmup settings are read from each run's config. Extra flags
# (e.g. --device 0, --checkpoint best, --num-workers 2) are passed through and
# override the settings below.
set -euo pipefail
cd "$(dirname "$0")/.."

M=state_space_divergence_gmm_with_delays
uv run python eval_scripts/evaluate.py \
  --metric-names "$M" \
  --metric-kwarg "$M.method=monte-carlo" \
  --metric-kwarg "$M.mc_num_samples=1000000" \
  --metric-kwarg "$M.batch_size=2048" \
  --metric-kwarg "$M.m=7" \
  --metric-kwarg "$M.tau=2048" \
  --generation-multiplier 3 \
  --forecast-horizon 128 \
  --n-windows 200 \
  --eval-data data/bursting-neuron-dataset-test.npy \
  "$@"
