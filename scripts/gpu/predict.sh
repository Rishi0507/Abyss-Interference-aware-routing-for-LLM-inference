#!/usr/bin/env sh
set -e
. scripts/gpu/env.sh
cal=$(ls "$OUT"/calibration-*.json | head -n 1)
kv=$(python -c "import json; print(json.load(open('$OUT/gateway.json'))['engine'].get('kv_tokens', 0))")
./abyss bench $WORKLOAD_FLAGS --model "$MODEL_KEY" --hardware "$HARDWARE" --tp "$TP" --replicas "$SERVERS" \
  --host-gb 0 --precise-cache=false --max-num-seqs "$MAX_SEQS" --max-model-len "$MAX_LEN" --max-batched-tokens "$CHUNK" --kv-tokens "$kv" \
  --calibration "$cal" --bias-spread 0 --seeds 1 --timeline=false \
  --scales "$(echo $SCALES | tr ' ' ',')" --policies "$(echo $POLICIES | tr ' ' ',')" --out "$OUT/sim.json"
