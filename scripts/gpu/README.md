# Running the comparison on real GPUs

The results in this repository come from the simulator. These scripts replay a production trace through the gateway against real vLLM servers, once per routing policy, and answer three questions:

1. Do the policies rank on real servers as they do in the simulator, and does Abyss lead the strongest baselines?
2. How close is the simulator's prediction of each policy's attainment to the measured value, for the same requests, servers and objectives?
3. How accurate are Abyss's per-request TTFT and TPOT predictions against real servers?

The procedure has run end to end against emulated servers (`DRY_RUN=1`) and on four H200 GPUs on Modal. That run's measurements are in `results/gpu/`, and the Real GPUs section of [docs/evaluation.md](../../docs/evaluation.md) summarizes them.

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

`run-policies.sh` skips runs whose results already exist, so it can be restarted after an interruption. Delete a file in `results/gpu/runs/` to repeat that run, or set `RESUME=0`. `stop-vllm.sh` stops the servers and waits until GPU memory is released. A run takes about 4 hours with the defaults: 11 policies, a 10-minute replay at 1× and a 5-minute replay at 2×, and a server restart before each.

## Settings

All scripts read `env.sh`; override any value in the environment.

| Variable | Default | Meaning |
|---|---|---|
| `GPUS`, `TP` | 4, 1 | GPUs used and GPUs per server |
| `MODEL`, `MODEL_KEY`, `HARDWARE` | `meta-llama/Llama-3.1-8B-Instruct`, `llama-3.1-8b`, detected | Served model and the starting point of Abyss's performance model. `HARDWARE` comes from `nvidia-smi` (`h200`, `a100`, otherwise `h100`) unless set |
| `MAX_LEN`, `MAX_SEQS`, `CHUNK` | 131072, 256, 8192 | vLLM `--max-model-len`, `--max-num-seqs` and `--max-num-batched-tokens`; the twins and the simulator use the same values |
| `PRESET`, `DURATION` | `conversation-70b`, 600 | Trace (the Mooncake conversation trace) and seconds of it replayed; the preset's own fleet is replaced by the servers above |
| `SCALES` | `1 2` | Arrival rate multipliers; 1 is the trace's own rate, 2.9 requests per second |
| `TOKEN_SCALE`, `OUTPUT_SCALE`, `MAX_OUTPUT` | 1, 1, 2048 | Prompt and output length multipliers and output cap |
| `SLO_TTFT`, `SLO_TTFT_PER_K`, `SLO_TPOT` | 0.4, 0.06, 0.07 | Objectives: TTFT within 0.4 s plus 0.06 s per 1k prompt tokens, mean TPOT within 70 ms |
| `POLICIES` | 11 policies | Space-separated; parameterized names such as `sita:32768,1` are allowed |
| `DRY_RUN` | 0 | 1 starts emulated servers and writes to `results/gpu-dry-run` |

The defaults replay the trace at its real prompt lengths. Its longest prompt, 123,192 tokens, plus the output cap fits within `MAX_LEN`, so no request is cut. The objectives keep the ratios of the simulated 70B experiments: there, the TTFT allowance per 1k tokens is twice the modeled prefill time per 1k tokens and the TPOT objective is 3.25 times a decode step at batch 32 and 8k context; for Llama 3.1 8B on one H100 these ratios give 0.06 s and 70 ms, and the base scales with prefill speed to 0.4 s. In the simulator, this configuration separates the policies at both loads, so the comparison is neither saturated nor idle.

The policy list includes the size-interval heuristic both with its default parameters and as `sita:24576,1` (prompts above 24k tokens go to one dedicated server), the best setting found by `abyss tune` for this configuration on the trace window that follows the replayed one, and `abyss-pool:24576,1`, Abyss's pricing inside the same pools. `sh scripts/gpu/predict-heldout.sh` runs the simulator on the two other windows and writes `results/gpu-heldout/sim.json`:

| Load | Abyss in pools | Abyss | Size-interval, tuned | Size-interval, default | Selfish twin | Least work | llm-d predicted latency |
|---|---|---|---|---|---|---|---|
| 1× | 79.3% | 79.4% | 76.6% | 72.5% | 76.8% | 75.0% | 69.0% |
| 2× | 78.8% | 73.3% | 75.8% | 72.3% | 46.4% | 2.9% | 36.2% |

The run therefore tests whether the simulator's ordering holds on real servers, including that the tuned heuristic beats plain Abyss at the higher load and that pricing inside its pools recovers the difference.

## Running on Modal

`modal_run.py` runs `run-all.sh` in a Modal container with four GPUs and stores `results/gpu` in a Modal volume, so an interrupted run resumes where it stopped. `run-all.sh` writes the GPU name, model, trace and window length to `meta.json` in the output folder.

```sh
pip install modal
modal setup
modal secret create huggingface HF_TOKEN=<token with access to Llama 3.1>
modal run --detach scripts/gpu/modal_run.py
modal volume get abyss-results / results/gpu
```

Run `modal run scripts/gpu/modal_run.py --smoke` first: one GPU, one policy, a 60-second replay, stopped after 45 minutes at most, about $1. It exercises the image, the model download, vLLM, calibration, the gateway and the load generator, and writes to `results/gpu/smoke` so the full run starts clean.

Every launch stops after `--hours` (default 2) and is never retried. Pass `--policies`, `--scales` or `--duration` to shorten the run, for example `--policies "llm-d-predicted sita:24576,1 abyss abyss-pool:24576,1"`, and `--hours 4.5` for the full run. `--gpu A100-80GB` selects another GPU type. `--out results/gpu/<name>` writes to a subfolder of the volume, so the launch neither resumes from nor overwrites an earlier run; download it with `modal volume get abyss-results /<name> <dir>`. Billing covers the GPUs for the whole run, including model download, server restarts and calibration. To cap charges, set the workspace spend limit to $0 under Usage & billing; Modal then stops workloads that would cost more than the remaining credits.

| Run | Policy and load runs | Estimated time | H100 GPU-hours |
|---|---|---|---|
| Defaults | 22 | about 4 hours | about 16 |
| Four policies, both loads | 8 | about 1.7 hours | about 7 |

The estimates assume about 10 minutes per policy and load and 20 minutes of startup and calibration. The first GPU run, two policies at both loads, took about one hour.

Notes from the first run:

- Modal may run a request for `H100` on H200 GPUs. Include `abyss` in every launch so each comparison stays on one GPU type, and check `meta.json`.
- On Windows, install the Modal client in a virtual environment and set `MODAL_CONFIG_PATH` to keep its token where you want it. In Git Bash, set `MSYS_NO_PATHCONV=1` before `modal volume get abyss-results / <dir>`, or `/` becomes a Windows path.
- The image pins its Python packages to the vLLM 0.10.1.1 release date. Without the pin, pip installs a `transformers` release that vLLM 0.10.1.1 cannot load.
- A launch of four GPUs cost about $13 per hour of run time.

## Reading the output

`compare.py` prints, for each load, every policy's measured attainment, the simulator's prediction for the same run and their difference, TTFT and TPOT percentiles, abandoned and failed requests, and the median relative error of the TTFT and TPOT predictions logged by the gateway (Abyss variants and llm-d predicted latency). It also reports the rank correlation between measured and simulated attainment.

Failed requests above 1% of a run indicate a setup problem rather than a routing result; the gateway logs are in `results/gpu/logs/`. The servers' logs are kept in the same directory and are not part of the results.
