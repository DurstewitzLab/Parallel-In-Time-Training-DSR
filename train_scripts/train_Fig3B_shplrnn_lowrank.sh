#!/usr/bin/env bash
# Train the Lorenz-96 low-rank shPLRNNs of Fig. 3B with GTF-DEER (paper_configs/Fig3B_shplrnn_lowrank.yaml).
#
# Usage:
#   train_scripts/train_Fig3B_shplrnn_lowrank.sh [Hydra overrides]
#
# Runs on GPU 0 by default. Overrides are passed through and take precedence
# over the settings below, e.g. 'grid_search.device_assignments=[0,1]'.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python grid_search.py \
  --config-path paper_configs \
  --config-name Fig3B_shplrnn_lowrank \
  'grid_search.device_assignments=[0]' \
  "$@"
