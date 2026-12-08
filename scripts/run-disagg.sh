#!/usr/bin/env sh
set -e
BIN=${BIN:-./abyss}
PAR=${PAR:-3}
mkdir -p results/disagg
for preset in ${PRESETS:-conversation-70b toolagent-70b agent-8b mixed-hetero}; do
  sita=$(python scripts/tuned-choice.py "$preset" sita)
  pooled=$(echo "$sita" | sed 's/^sita/abyss-pool/')
  disagg=$(python scripts/tuned-choice.py "$preset" disagg)
  disaggkv=$(python scripts/tuned-choice.py "$preset" disagg-kv)
  $BIN bench --preset "$preset" --seed-list 1,2 --scales 0.75,1 --timeline=false --parallel "$PAR" \
    --policies "abyss,$pooled,$sita,disagg,$disagg,$disaggkv" --out "results/disagg/$preset.json"
done
disagg=$(python scripts/tuned-choice.py conversation-70b disagg)
for gbps in 12.5 50 450; do
  $BIN bench --preset conversation-70b --seed-list 1,2 --scales 1 --timeline=false --parallel "$PAR" \
    --policies "$disagg" --kv-transfer-gbps "$gbps" --out "results/disagg/transfer-$gbps.json"
done
