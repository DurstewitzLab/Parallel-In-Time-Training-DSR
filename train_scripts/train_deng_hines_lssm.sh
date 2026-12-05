#!/usr/bin/env bash
# Train the Deng-Hines SSMs with diagonal linear recurrence (paper_configs/deng_hines_lssm.yaml).
#
# Usage:
#   train_scripts/train_deng_hines_lssm.sh [Hydra overrides]
#
# Runs on GPU 0 by default. Overrides are passed through and take precedence
# over the settings below, e.g. 'grid_search.device_assignments=[0,1]'.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python grid_search.py \
  --config-path paper_configs \
  --config-name deng_hines_lssm \
  'grid_search.device_assignments=[0]' \
  "$@"
