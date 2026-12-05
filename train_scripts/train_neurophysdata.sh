#!/usr/bin/env bash
# Train shPLRNNs with GTF-DEER on neurophysiological data (paper_configs/neurophysdata.yaml).
#
# Usage:
#   train_scripts/train_neurophysdata.sh [Hydra overrides]
#
# Runs on GPU 0 by default. Overrides are passed through and take precedence
# over the settings below, e.g. 'grid_search.device_assignments=[0,1]'.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python grid_search.py \
  --config-path paper_configs \
  --config-name neurophysdata \
  'grid_search.device_assignments=[0]' \
  "$@"
