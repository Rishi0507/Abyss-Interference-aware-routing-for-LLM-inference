#!/usr/bin/env sh
set -e
BIN=${BIN:-./abyss}
PAR=${PAR:-3}
SEEDS=${SEEDS:-3}
EVAL=$(seq -s, 1 $((SEEDS - 1)))
mkdir -p results/hybrid
for preset in ${PRESETS:-conversation-70b toolagent-70b agent-8b mixed-hetero}; do
  tuned=$(python scripts/tuned-choice.py "$preset" sita)
  pooled=$(echo "$tuned" | sed 's/^sita/abyss-pool/')
  own=$(python scripts/tuned-choice.py "$preset" abyss-pool)
  policies=$(echo "abyss abyss-pool $pooled $own sita $tuned" | tr ' ' '\n' | awk '!seen[$0]++' | paste -sd, -)
  $BIN bench --preset "$preset" --seed-list "$EVAL" --scales 0.75,1 --timeline=false --parallel "$PAR" \
    --policies "$policies" --out "results/hybrid/$preset.json"
done
