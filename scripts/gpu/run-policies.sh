#!/usr/bin/env sh
set -e
. scripts/gpu/env.sh
CPT=$(python -c "import json; print(json.load(open('$OUT/gateway.json'))['chars_per_token'])")
mkdir -p "$OUT/runs" "$OUT/logs"
gw=""

cleanup() {
  if [ -n "$gw" ]; then
    kill "$gw" 2> /dev/null || true
  fi
  sh scripts/gpu/stop-vllm.sh || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

for scale in $SCALES; do
  for policy in $POLICIES; do
    name="$(echo "$policy" | tr ':,' '__')_x$scale"
    if [ "$RESUME" = 1 ] && [ -s "$OUT/runs/$name.json" ]; then
      echo "skipping $name, already measured"
      continue
    fi
    echo "=== $policy at ${scale}x"
    sh scripts/gpu/stop-vllm.sh
    sh scripts/gpu/start-vllm.sh
    ./abyss gateway --config "$OUT/gateway.json" --policy "$policy" --request-log "$OUT/runs/$name.requests.jsonl" \
      > "$OUT/logs/gateway-$name.log" 2>&1 &
    gw=$!
    waited=0
    until curl -sf http://localhost:8080/healthz > /dev/null; do
      if ! kill -0 "$gw" 2> /dev/null || [ "$waited" -ge 60 ]; then
        echo "gateway did not start; last lines of $OUT/logs/gateway-$name.log:"
        tail -n 20 "$OUT/logs/gateway-$name.log"
        exit 1
      fi
      sleep 1
      waited=$((waited + 1))
    done
    ./abyss loadgen $WORKLOAD_FLAGS --scale "$scale" --chars-per-token "$CPT" --model-name "$MODEL" \
      --target http://localhost:8080 --out "$OUT/runs/$name.json.part"
    mv "$OUT/runs/$name.json.part" "$OUT/runs/$name.json"
    kill "$gw"
    wait "$gw" 2> /dev/null || true
    gw=""
  done
done
