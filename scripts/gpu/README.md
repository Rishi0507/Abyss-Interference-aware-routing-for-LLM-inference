# Running the comparison on real GPUs

The results in this repository come from the simulator. These scripts replay a production trace through the gateway against real vLLM servers, once per routing policy, and answer three questions:

1. Do the policies rank on real servers as they do in the simulator, and does Abyss lead the strongest baselines?
2. How close is the simulator's prediction of each policy's attainment to the measured value, for the same requests, servers and objectives?
3. How accurate are Abyss's per-request TTFT and TPOT predictions against real servers?

The procedure has been run end to end against emulated servers (`DRY_RUN=1`) but not yet on GPUs.

## What you need

- One machine with 4 identical NVIDIA GPUs with at least 80 GB each (H100 or A100 80GB) and a recent vLLM (`pip install vllm`).
- Access to `meta-llama/Llama-3.1-8B-Instruct`, with a Hugging Face token in `HF_TOKEN`.
- Go 1.22 or newer, Python 3 and curl.
- The Mooncake traces: `sh scripts/fetch-traces.sh`.

## Running it

Rehearse on any machine first; this starts emulated servers instead of vLLM and takes about 15 minutes:

```sh
make build
DRY_RUN=1 DURATION=60 SCALES=1 POLICIES="round-robin sita abyss" sh scripts/gpu/run-all.sh
```

Then, on the GPU machine:

```sh
make build
sh scripts/fetch-traces.sh
sh scripts/gpu/run-all.sh
```

`run-all.sh` performs these steps. Each can also be run on its own.

| Step | Script | Effect |
|---|---|---|
| 1 | `start-vllm.sh` | Starts one vLLM server per `TP` GPUs on ports 8001 upward, waits until each is healthy and sends one warm-up request |
| 2 | `calibrate.sh` | Measures each server (prefill up to 64k tokens, decode at 512 and 8k context) and records its KV cache capacity, in `results/gpu/calibration-*.json` |
| 3 | `make-config.py` | Writes `results/gpu/gateway.json` with the fitted models, the servers' scheduler settings and the objectives |
| 4 | `predict.sh` | Runs the simulator on the same requests, servers and objectives, in `results/gpu/sim.json` |
| 5 | `run-policies.sh` | For each load and policy: restarts the servers so every policy starts with an empty prefix cache, starts the gateway, replays the trace window and stores the client-side results |
| 6 | `compare.py` | Prints measured against simulated attainment and Abyss's prediction errors, and writes `results/gpu/summary.json` |

`run-policies.sh` skips runs whose results already exist, so it can be restarted after an interruption. Delete a file in `results/gpu/runs/` to repeat that run, or set `RESUME=0`. `stop-vllm.sh` stops the servers and waits until GPU memory is released. A run takes about 3.5 hours with the defaults: 10 policies, a 10-minute replay at 1× and a 5-minute replay at 2×, and a server restart before each.

## Settings

All scripts read `env.sh`; override any value in the environment.

| Variable | Default | Meaning |
|---|---|---|
| `GPUS`, `TP` | 4, 1 | GPUs used and GPUs per server |
| `MODEL`, `MODEL_KEY`, `HARDWARE` | `meta-llama/Llama-3.1-8B-Instruct`, `llama-3.1-8b`, `h100` | Served model and the starting point of Abyss's performance model |
| `MAX_LEN`, `MAX_SEQS`, `CHUNK` | 131072, 256, 8192 | vLLM `--max-model-len`, `--max-num-seqs` and `--max-num-batched-tokens`; the twins and the simulator use the same values |
| `PRESET`, `DURATION` | `conversation-70b`, 600 | Trace (the Mooncake conversation trace) and seconds of it replayed; the preset's own fleet is replaced by the servers above |
| `SCALES` | `1 2` | Arrival rate multipliers; 1 is the trace's own rate, 2.9 requests per second |
| `TOKEN_SCALE`, `OUTPUT_SCALE`, `MAX_OUTPUT` | 1, 1, 2048 | Prompt and output length multipliers and output cap |
| `SLO_TTFT`, `SLO_TTFT_PER_K`, `SLO_TPOT` | 0.4, 0.06, 0.07 | Objectives: TTFT within 0.4 s plus 0.06 s per 1k prompt tokens, mean TPOT within 70 ms |
| `POLICIES` | 10 policies | Space-separated; parameterized names such as `sita:32768,1` are allowed |
| `DRY_RUN` | 0 | 1 starts emulated servers and writes to `results/gpu-dry-run` |

The defaults replay the trace at its real prompt lengths. Its longest prompt, 123,192 tokens, plus the output cap fits within `MAX_LEN`, so no request is cut. The objectives keep the ratios of the simulated 70B experiments: there, the TTFT allowance per 1k tokens is twice the modeled prefill time per 1k tokens and the TPOT objective is 3.25 times a decode step at batch 32 and 8k context; for Llama 3.1 8B on one H100 these ratios give 0.06 s and 70 ms, and the base scales with prefill speed to 0.4 s. In the simulator, this configuration separates the policies at both loads, so the comparison is neither saturated nor idle.

The policy list includes the size-interval heuristic both with its default parameters and as `sita:24576,1` (prompts above 24k tokens go to one dedicated server), the best setting found by `abyss tune` for this configuration on the trace window that follows the replayed one. On two held-out windows the simulator predicts:

| Load | Abyss | Size-interval, tuned | Size-interval, default | Selfish twin | Least work | llm-d predicted latency |
|---|---|---|---|---|---|---|
| 1× | 77.7% | 76.2% | 72.2% | 74.6% | 72.7% | 68.8% |
| 2× | 71.4% | 75.4% | 72.5% | 44.0% | 2.7% | 23.9% |

The run therefore tests whether the simulator's ordering holds on real servers, including that the tuned heuristic matches or beats Abyss at the higher load.

## Reading the output

`compare.py` prints, for each load, every policy's measured attainment, the simulator's prediction for the same run and their difference, TTFT and TPOT percentiles, abandoned and failed requests, and the median relative error of the TTFT and TPOT predictions logged by the gateway (Abyss variants and llm-d predicted latency). It also reports the rank correlation between measured and simulated attainment.

Failed requests above 1% of a run indicate a setup problem rather than a routing result; the gateway logs are in `results/gpu/logs/`. The servers' logs are kept in the same directory and are not part of the results.
