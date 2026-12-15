#!/usr/bin/env sh
set -e
BIN=${BIN:-./abyss}
PAR=${PAR:-3}
SEEDS=${SEEDS:-3}
EVAL=$(seq -s, 1 $((SEEDS - 1)))
mkdir -p results/shift
python scripts/shift-trace.py

pick() { python scripts/tuned-choice.py "$@"; }
for preset in conversation-70b toolagent-70b; do
  for family in sita abyss-pool; do
    if [ "$(pick "$preset" "$family")" = "$family" ]; then
      echo "no tuned $family for $preset: run scripts/run-tuning.sh first" >&2
      exit 1
    fi
  done
done
list() { echo "$@" | tr ' ' '\n' | awk '!seen[$0]++' | paste -sd, -; }

# Tuned on one preset, run unchanged on the other, next to the defaults and the other preset's own tuned values.
for pair in "conversation-70b toolagent-70b" "toolagent-70b conversation-70b"; do
  set -- $pair
  $BIN bench --preset "$2" --seed-list "$EVAL" --scales 0.75,1 --timeline=false --parallel "$PAR" \
    --policies "$(list abyss sita abyss-pool "$(pick "$1" sita)" "$(pick "$1" abyss-pool)" "$(pick "$2" sita)" "$(pick "$2" abyss-pool)")" \
    --out "results/shift/$1-to-$2.json"
done

# Conversation traffic for the first half of each window, toolagent traffic for the second.
SHIFT="--preset conversation-70b --trace traces/shift_trace.jsonl"
$BIN tune $SHIFT --parallel "$PAR" --eval-seeds "$EVAL" --out results/shift/tuned-shift.json
$BIN bench $SHIFT --seed-list "$EVAL" --scales 0.75,1 --timeline=false --parallel "$PAR" \
  --policies "$(list abyss sita abyss-pool "$(pick conversation-70b sita)" "$(pick conversation-70b abyss-pool)" \
    "$(pick conversation-70b sita results/shift/tuned-shift.json)" "$(pick conversation-70b abyss-pool results/shift/tuned-shift.json)")" \
  --out results/shift/shift.json
