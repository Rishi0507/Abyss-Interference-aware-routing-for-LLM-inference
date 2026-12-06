#!/usr/bin/env sh
set -e
BIN=${BIN:-./abyss}
PAR=${PAR:-3}
mkdir -p results/hybrid
for preset in ${PRESETS:-conversation-70b toolagent-70b agent-8b mixed-hetero}; do
  tuned=$(python scripts/tuned-choice.py "$preset" sita)
  pooled=$(echo "$tuned" | sed 's/^sita/abyss-pool/')
  $BIN bench --preset "$preset" --seed-list 1,2 --scales 0.75,1 --timeline=false --parallel "$PAR" \
    --policies "abyss,abyss-pool,$pooled,sita,$tuned" --out "results/hybrid/$preset.json"
done
