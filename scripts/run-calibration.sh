#!/usr/bin/env sh
set -e
mkdir -p results/calibration
./abyss emulate --listen :9101 --model llama-3.1-8b --hardware h100 --bias 1.3 > /dev/null 2>&1 &
emu=$!
trap 'kill "$emu" 2> /dev/null || true' EXIT
until curl -sf http://localhost:9101/health > /dev/null; do sleep 1; done
./abyss calibrate --target http://localhost:9101 --model llama-3.1-8b --hardware h100 \
  --out results/calibration/emulator-h100-bias-1.3.json
