#!/usr/bin/env sh
set -e
. scripts/gpu/env.sh
mkdir -p results/gpu-heldout
./abyss bench $WORKLOAD_FLAGS --model "$MODEL_KEY" --hardware "$HARDWARE" --tp "$TP" --replicas "$SERVERS" \
  --host-gb 0 --precise-cache=false --max-num-seqs "$MAX_SEQS" --max-model-len "$MAX_LEN" --max-batched-tokens "$CHUNK" \
  --seed-list 0,2 --timeline=false --scales "$(echo $SCALES | tr ' ' ',')" --policies "$(echo $POLICIES | tr ' ' ',')" \
  --out results/gpu-heldout/sim.json
