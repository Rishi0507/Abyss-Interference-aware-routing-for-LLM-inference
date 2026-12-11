export GPUS=${GPUS:-4}
export TP=${TP:-1}
export MODEL=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
export MODEL_KEY=${MODEL_KEY:-llama-3.1-8b}
if [ -z "$HARDWARE" ] && command -v nvidia-smi > /dev/null 2>&1; then
  case "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)" in
    *H200*) HARDWARE=h200 ;;
    *A100*) HARDWARE=a100 ;;
  esac
fi
export HARDWARE=${HARDWARE:-h100}
export MAX_LEN=${MAX_LEN:-131072}
export MAX_SEQS=${MAX_SEQS:-256}
export CHUNK=${CHUNK:-8192}
export PRESET=${PRESET:-conversation-70b}
export DURATION=${DURATION:-600}
export SCALES=${SCALES:-"1 2"}
export TOKEN_SCALE=${TOKEN_SCALE:-1}
export OUTPUT_SCALE=${OUTPUT_SCALE:-1}
export MAX_OUTPUT=${MAX_OUTPUT:-2048}
export SLO_TTFT=${SLO_TTFT:-0.4}
export SLO_TTFT_PER_K=${SLO_TTFT_PER_K:-0.06}
export SLO_TPOT=${SLO_TPOT:-0.07}
export POLICIES=${POLICIES:-"round-robin llm-d llm-d-sticky dynamo preble llm-d-predicted least-work sita sita:24576,1 abyss-selfish abyss abyss-pool:24576,1"}
export DRY_RUN=${DRY_RUN:-0}
export RESUME=${RESUME:-1}
export OUT=${OUT:-results/gpu}
export SERVERS=$((GPUS / TP))
export WORKLOAD_FLAGS="--preset $PRESET --duration $DURATION --token-scale $TOKEN_SCALE --output-scale $OUTPUT_SCALE --max-output $MAX_OUTPUT --slo-ttft $SLO_TTFT --slo-ttft-per-k $SLO_TTFT_PER_K --slo-tpot $SLO_TPOT"

if [ "$DRY_RUN" = 1 ] && [ "$OUT" = results/gpu ]; then
  export OUT=results/gpu-dry-run
fi
