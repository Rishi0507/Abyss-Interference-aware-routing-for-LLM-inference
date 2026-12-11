#!/usr/bin/env sh
set -e
BIN=${BIN:-./abyss}
PAR=${PAR:-3}
SITA=$(python scripts/tuned-choice.py conversation-70b sita)
POLICIES="abyss,abyss-selfish,llm-d-predicted,llm-d,llm-d-sticky,dynamo,preble,least-work,sita,$SITA"
mkdir -p results/structural
run() {
  name=$1
  shift
  $BIN bench --preset conversation-70b --seeds 3 --scales 0.75,1 --timeline=false --parallel "$PAR" \
    --policies "$POLICIES" --out "results/structural/$name.json" "$@"
}
run config-mismatch --truth-max-batched-tokens 2048 --truth-max-num-seqs 128
run no-mix --truth-sched no-mix
run additive-kernels --truth-kernel additive
run graph-pad --truth-kernel graph-pad
run no-mix-additive --truth-sched no-mix --truth-kernel additive
