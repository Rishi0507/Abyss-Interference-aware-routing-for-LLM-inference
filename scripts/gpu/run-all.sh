#!/usr/bin/env sh
set -e
. scripts/gpu/env.sh
mkdir -p "$OUT"
if [ ! -s "$OUT/gateway.json" ]; then
  sh scripts/gpu/stop-vllm.sh
  sh scripts/gpu/start-vllm.sh
  sh scripts/gpu/calibrate.sh
  python scripts/gpu/make-config.py
fi
sh scripts/gpu/predict.sh
sh scripts/gpu/run-policies.sh
python scripts/gpu/compare.py
