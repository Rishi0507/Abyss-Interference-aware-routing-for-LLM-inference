#!/usr/bin/env sh
set -e
. scripts/gpu/env.sh
mkdir -p "$OUT/logs"

launch() {
  if command -v setsid > /dev/null 2>&1; then
    setsid "$@" &
  else
    "$@" &
  fi
}

i=0
while [ "$i" -lt "$SERVERS" ]; do
  port=$((8001 + i))
  log="$OUT/logs/server-$port.log"
  if [ "$DRY_RUN" = 1 ]; then
    launch ./abyss emulate --listen ":$port" --model "$MODEL_KEY" --hardware "$HARDWARE" --tp "$TP" \
      --max-batched-tokens "$CHUNK" > "$log" 2>&1
  else
    CUDA_VISIBLE_DEVICES=$(seq -s, $((i * TP)) $((i * TP + TP - 1)))
    export CUDA_VISIBLE_DEVICES
    launch vllm serve "$MODEL" \
      --port "$port" \
      --tensor-parallel-size "$TP" \
      --gpu-memory-utilization 0.9 \
      --max-num-batched-tokens "$CHUNK" \
      --max-num-seqs "$MAX_SEQS" \
      --max-model-len "$MAX_LEN" \
      --enable-prefix-caching > "$log" 2>&1
  fi
  echo $! > "$OUT/logs/server-$port.pid"
  i=$((i + 1))
done

i=0
while [ "$i" -lt "$SERVERS" ]; do
  port=$((8001 + i))
  pid=$(cat "$OUT/logs/server-$port.pid")
  waited=0
  until curl -sf "http://localhost:$port/health" > /dev/null; do
    if ! kill -0 "$pid" 2> /dev/null; then
      echo "server on port $port exited during startup; last lines of $OUT/logs/server-$port.log:"
      tail -n 40 "$OUT/logs/server-$port.log"
      exit 1
    fi
    if [ "$waited" -ge 1800 ]; then
      echo "server on port $port did not become healthy within 30 minutes"
      exit 1
    fi
    sleep 5
    waited=$((waited + 5))
  done
  if ! curl -sf "http://localhost:$port/v1/chat/completions" -H "Content-Type: application/json" \
    -d "{\"model\": \"$MODEL\", \"messages\": [{\"role\": \"user\", \"content\": \"warm up\"}], \"max_tokens\": 8}" > /dev/null; then
    echo "warm-up request to port $port failed; check that MODEL matches the served model name"
    exit 1
  fi
  echo "server on port $port is ready"
  i=$((i + 1))
done
