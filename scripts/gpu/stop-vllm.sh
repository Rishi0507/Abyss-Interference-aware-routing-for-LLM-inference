#!/usr/bin/env sh
. scripts/gpu/env.sh

signal_group() {
  kill -s "$1" -- "-$2" 2> /dev/null || kill -s "$1" "$2" 2> /dev/null
}

for f in "$OUT"/logs/server-*.pid; do
  [ -f "$f" ] || continue
  pid=$(cat "$f")
  signal_group TERM "$pid"
  waited=0
  while kill -0 "$pid" 2> /dev/null && [ "$waited" -lt 60 ]; do
    sleep 1
    waited=$((waited + 1))
  done
  if kill -0 "$pid" 2> /dev/null; then
    signal_group KILL "$pid"
  fi
  rm -f "$f"
done

[ "$DRY_RUN" = 1 ] && exit 0
command -v nvidia-smi > /dev/null 2>&1 || exit 0

gpus_free() {
  waited=0
  while [ "$waited" -lt "$1" ]; do
    busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)
    [ "$busy" -eq 0 ] && return 0
    sleep 2
    waited=$((waited + 2))
  done
  return 1
}

gpus_free 60 && exit 0
echo "GPU memory still in use; killing leftover vLLM processes"
pkill -KILL -f "vllm serve" 2> /dev/null
pkill -KILL -f "VLLM::" 2> /dev/null
gpus_free 60 && exit 0
echo "warning: GPU memory is still in use after stopping the servers:"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
exit 1
