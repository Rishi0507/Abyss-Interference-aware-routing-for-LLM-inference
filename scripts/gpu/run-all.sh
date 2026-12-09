#!/usr/bin/env sh
set -e
. scripts/gpu/env.sh
mkdir -p "$OUT"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -n 1 || true)
printf '{"gpu": "%s", "gpus": %s, "model": "%s", "preset": "%s", "duration_s": %s}\n' \
  "${GPU_NAME:-emulated}" "$GPUS" "$MODEL" "$PRESET" "$DURATION" > "$OUT/meta.json"
if [ ! -s "$OUT/gateway.json" ]; then
  sh scripts/gpu/stop-vllm.sh
  sh scripts/gpu/start-vllm.sh
  sh scripts/gpu/calibrate.sh
  python scripts/gpu/make-config.py
fi
sh scripts/gpu/predict.sh
sh scripts/gpu/run-policies.sh
python scripts/gpu/compare.py
