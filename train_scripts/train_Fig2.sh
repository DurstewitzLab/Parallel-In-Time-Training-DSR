#!/usr/bin/env bash
# Train the Lorenz-63 shPLRNNs of Fig. 2 with full and quasi-Newton GTF-DEER (paper_configs/Fig2.yaml).
#
# Usage:
#   train_scripts/train_Fig2.sh [Hydra overrides]
#
# Runs on GPU 0 by default. Overrides are passed through and take precedence
# over the settings below, e.g. 'grid_search.device_assignments=[0,1]'.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python grid_search.py \
  --config-path paper_configs \
  --config-name Fig2 \
  'grid_search.device_assignments=[0]' \
  "$@"
