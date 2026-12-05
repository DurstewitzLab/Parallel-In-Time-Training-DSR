#!/usr/bin/env bash
# Train a Lorenz-96 shPLRNN with aGTF(-DEER) (paper_configs/lor96_agtf.yaml).
#
# Usage:
#   train_scripts/train_lor96_agtf.sh [Hydra overrides]
#
# Runs on GPU 0 by default. Overrides are passed through and take precedence
# over the settings below, e.g. device=1.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python train.py \
  --config-path paper_configs \
  --config-name lor96_agtf \
  'device=0' \
  "$@"
