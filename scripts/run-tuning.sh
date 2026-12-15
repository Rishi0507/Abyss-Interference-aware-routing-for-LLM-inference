#!/usr/bin/env sh
set -e
BIN=${BIN:-./abyss}
PAR=${PAR:-3}
SEEDS=${SEEDS:-3}
EVAL=$(seq -s, 1 $((SEEDS - 1)))
for preset in ${PRESETS:-conversation-70b toolagent-70b mixed-hetero agent-8b}; do
  $BIN tune --preset "$preset" --parallel "$PAR" --eval-seeds "$EVAL"
done
