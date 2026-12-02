#!/usr/bin/env sh
set -e
. scripts/gpu/env.sh
mkdir -p "$OUT"
prefill=256,1024,2048,4096,8192,16384,32768
if [ "$MAX_LEN" -ge 70000 ]; then
  prefill=$prefill,65536
fi
i=0
while [ "$i" -lt "$SERVERS" ]; do
  port=$((8001 + i))
  kv=$(grep -o "GPU KV cache size: [0-9,]* tokens" "$OUT/logs/server-$port.log" 2> /dev/null | tail -n 1 | tr -cd '0-9')
  ./abyss calibrate --target "http://localhost:$port" --model "$MODEL_KEY" --hardware "$HARDWARE" --tp "$TP" \
    --model-name "$MODEL" --max-batched-tokens "$CHUNK" --prefill "$prefill" --decode-context 512,8192 \
    --kv-tokens "${kv:-0}" --out "$OUT/calibration-$port.json"
  i=$((i + 1))
done
