#!/usr/bin/env bash
# Build brl_code.zip for Colab: code + scenarios + calibration only (no results, no datasets).
set -e
cd "$(dirname "$0")/.."
rm -f colab/brl_code.zip
zip -q -r colab/brl_code.zip sim metrics controllers experiments scenarios docs requirements.txt \
    results/calibration.json -x '*/__pycache__/*'
ls -la colab/brl_code.zip
