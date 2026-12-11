#!/usr/bin/env sh
set -e
sh scripts/run-benchmarks.sh
sh scripts/run-ablations.sh
sh scripts/run-tuning.sh
sh scripts/run-disagg.sh
sh scripts/run-hybrid.sh
sh scripts/run-robustness.sh
sh scripts/run-structural.sh
sh scripts/run-sensitivity.sh
sh scripts/run-scaling.sh
sh scripts/run-microbench.sh
sh scripts/run-calibration.sh
python scripts/size-separation.py --out results/separation.json > /dev/null
python scripts/plot.py
