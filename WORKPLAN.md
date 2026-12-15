# Abyss Work Plan, Phase 3: Rishi and Vidhi

This plan covers the work left before the POMACS submission: two fixes, a full rerun, three GPU runs, and the paper update. Phase 1 and Phase 2 (disaggregation baseline, structural model error, write-ups) are merged; the earlier plan is in the history at `7412a9c^`.

## Contents

1. [Session rules](#1-session-rules)
2. [Current state](#2-current-state)
3. [GPU results so far](#3-gpu-results-so-far)
4. [Goals and non-goals](#4-goals-and-non-goals)
5. [Ownership](#5-ownership)
6. [Work flow](#6-work-flow)
7. [Status](#7-status)
8. [Rules for every step](#8-rules-for-every-step)
9. [Phase 3: Fixes](#9-phase-3-fixes)
10. [Phase 4: Rerun and GPU runs](#10-phase-4-rerun-and-gpu-runs)
11. [Phase 4b: Size-interval gap](#11-phase-4b-size-interval-gap)
12. [Phase 5: Paper and submission](#12-phase-5-paper-and-submission)
13. [GPU budget](#13-gpu-budget)
14. [Decision log](#14-decision-log)

## 1. Session rules

Each person works in their own clone. These rules apply to every working session that touches this repository, including any coding assistant used in it.

### 1.1 At session start

1. Read the [Status](#7-status) table.
2. If you don't know whether the user is Rishi or Vidhi, ask once.
3. Tell the user which steps they own that are ready (all dependencies `Merged` or `Done`), and which of their steps wait on the other person.
4. Don't start a step owned by the other person. If the user asks for one, say who owns it and ask them to confirm a change of owner first.

### 1.2 Handoff events

| Event | Next owner |
|---|---|
| Author opens the PR for a step | The reviewer named in the Status table |
| Reviewer requests changes | The author |
| Reviewer approves and merges | The owner of each step this merge unblocks |
| A step without a PR finishes (GPU run, rerun, submission) | The owner of the next step in the flow |

### 1.3 Handoff message format

At each event, update the step's row in the Status table and the matching row in [PROGRESS.md](PROGRESS.md), including its result rating (in the same PR when one exists), then print this block as the last thing in the reply:

```text
==================== HANDOFF ====================
Done:        <step id> <step name> (<PR #n opened | PR #n merged | finished>)
Next owner:  <Rishi | Vidhi>
Next step:   <step id> <step name>
Action:      <one line, e.g. "Review PR #42" or "Pull main, branch abyss-objective, start C1">
Unblocked:   <step ids now ready, or "none">
Still open:  <your own ready steps you can continue with, or "none">
=================================================
```

### 1.4 Commit and PR rules

- Never add an assistant or AI credit, co-author trailer or "generated with" line to commits, PR titles, PR bodies, comments or docs, and never name the assistant there.
- Never include assistant session links anywhere.
- No em dashes or en dashes in code, comments, commit messages, PR text or docs.
- Go and TypeScript code carries no comments, or very short ones where a reader would otherwise misread the code.
- Commit and push only when the user asks.

## 2. Current state

Checked on 2026-12-11.

| Item | State |
|---|---|
| `main` | PR #50 merged. CI green |
| Merged since Phase 2 | #39 objective sensitivity, #40 `disagg-kv`, #41 GPU run 1 (G0), #42 `llm-d-sticky` (C2), #43 objective fix (C1), #44 `--out` and GPU type detection, #45 Phase 4b plan, #46 gateway cache view for `dynamo` and `sita` (D16), #48 GPU run G1 |
| Results in `results/` | From R1 (#47, 2026-12-11): C1, `llm-d-sticky`, the `ttft-scale` files and tuned `disagg-kv`. They do not yet include the `abyss-pool` tuning family (#50); R2 adds it |
| GPU | GPU run 1 (`results/gpu/`), G1 (`results/gpu-g1/`) and G2 (`results/gpu-g2/`) done (section 3) |
| Known weakness | Tuned size-interval beats plain Abyss on toolagent-70b and mixed-hetero (Phase 4b). Tuned on its own, `abyss-pool` beats tuned size-interval in 7 of 8 held-out cases, all but mixed-hetero at 1x (#50) |
| Modal credit | Rishi about $2 until 2027-01-01. Vidhi $30 |
| Deadline | POMACS winter round: abstract 2027-01-04, paper 2027-01-11 |

## 3. GPU results so far

Setup for both runs: Llama 3.1 8B Instruct, vLLM 0.10.1.1, 4 servers with one GPU each, Mooncake conversation trace, one 10-minute window at 1× and 5 minutes at 2×, objectives TTFT 0.4 s + 0.06 s per 1k prompt tokens and TPOT 70 ms. For GPU run 1, Modal assigned H200 GPUs for a request of `H100` (vLLM reported 109.5 GiB of KV memory and 897,152 KV tokens per server). G1 ran on 4 × H100 80GB HBM3.

### 3.1 Checks

| Check | Result |
|---|---|
| Dry run against emulated servers (laptop) | 8 policy runs, 0 failed requests |
| Smoke test, 1 GPU | Pipeline ran end to end after pinning the image's packages (G0) |
| Calibration, 4 servers | Fitted model median error 1.0%, 2.0%, 4.0%, 2.0% (default model 24% to 28%) |

### 3.2 GPU run 1 attainment (share of requests meeting both objectives)

| Load | Policy | Real | Simulator | Difference | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Abandoned | Failed |
|---|---|---|---|---|---|---|---|---|---|---|
| 1× | Abyss | 87.4% | 87.0% | +0.4 | 362 ms | 8.5 s | 13.6 ms | 266 ms | 0 | 0 |
| 1× | llm-d predicted latency | 69.6% | 74.6% | -5.0 | 632 ms | 7.2 s | 35.1 ms | 267 ms | 0 | 0 |
| 2× | Abyss | 78.6% | 75.3% | +3.3 | 456 ms | 28.8 s | 30.9 ms | 288 ms | 83 | 0 |
| 2× | llm-d predicted latency | 9.7% | 18.9% | -9.2 | 1370 ms | 29.4 s | 109.7 ms | 343 ms | 41 | 1 |

- Abyss leads by 17.8 points at 1× and 68.9 points at 2×.
- The simulator's mean absolute difference is 2.7 points at 1× and 6.3 at 2×. It underestimated Abyss and overestimated llm-d in every case.
- Abyss's median TTFT prediction error is 14.8% at 1× (13% in the simulator) and 24.5% at 2×.
- The simulator predicted run 1 with exact engine cache contents while the gateway had none (fixed in #46, D16). That may explain part of the overestimate for llm-d.

### 3.2a G1 attainment (2026-12-11, 4 × H100)

| Load | Policy | Real | Simulator | Difference | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Abandoned | Failed |
|---|---|---|---|---|---|---|---|---|---|---|
| 1× | Abyss | 85.0% | 81.5% | +3.4 | 469 ms | 9.5 s | 20.8 ms | 294 ms | 0 | 0 |
| 1× | Dynamo | 71.4% | 60.5% | +10.9 | 573 ms | 8.5 s | 23.1 ms | 281 ms | 0 | 0 |
| 2× | Abyss | 79.4% | 75.3% | +4.1 | 449 ms | 29.4 s | 32.2 ms | 184 ms | 128 | 0 |
| 2× | Dynamo | 3.4% | 4.9% | -1.5 | 24.0 s | 29.4 s | 78.1 ms | 268 ms | 84 | 0 |

- Abyss leads by 13.6 points at 1× and 76.0 points at 2×. 0 failed requests of 7,000.
- The simulator underestimated Abyss in all four real Abyss runs so far (run 1 and G1).
- Abyss's median TTFT prediction error is 16.2% at 1× and 21.9% at 2×.
- At 2× Abyss sent long prompts to one server without any cutoff: server 8003 took 232 requests with a median prompt of 38k tokens (56% above 32k), the other three about 500 each with a median of 6k to 8k (2% to 3% above 32k). Evidence for S2.

### 3.2b G2 attainment (2026-12-12, 4 × H200)

| Load | Policy | Real | Simulator | Difference | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Abandoned | Failed |
|---|---|---|---|---|---|---|---|---|---|---|
| 1× | Abyss | 90.4% | 86.9% | +3.5 | 349 ms | 7.7 s | 13.0 ms | 250 ms | 0 | 0 |
| 1× | llm-d-sticky | 88.2% | 82.8% | +5.4 | 354 ms | 7.5 s | 12.9 ms | 283 ms | 0 | 0 |
| 1× | Size-interval `sita:24576,1` | 82.1% | 78.3% | +3.8 | 282 ms | 28.7 s | 8.9 ms | 266 ms | 58 | 0 |
| 2× | Abyss | 80.2% | 76.3% | +3.9 | 462 ms | 28.6 s | 27.3 ms | 301 ms | 64 | 0 |
| 2× | llm-d-sticky | 4.8% | 41.3% | -36.5 | 6.6 s | 24.7 s | 124.8 ms | 324 ms | 1 | 0 |
| 2× | Size-interval `sita:24576,1` | 81.5% | 78.5% | +3.0 | 265 ms | 29.5 s | 14.0 ms | 276 ms | 155 | 0 |

- Abyss leads `llm-d-sticky` by 2.2 points at 1× and 75.4 at 2×, and size-interval by 8.3 points at 1×. Size-interval leads Abyss by 1.3 points at 2×, as the simulator predicted (2.2). 0 failed requests of 10,500.
- The simulator ranks the policies correctly at both loads (rank correlation 1.00). It underestimated Abyss again, in all six real Abyss runs so far. Its mean absolute difference is 4.2 points at 1× and 14.5 at 2×, almost all from `llm-d-sticky` at 2×, which it overestimated by 36.5 points.
- Abyss's median TTFT prediction error is 14.1% at 1× and 21.5% at 2×.
- Modal assigned H200 for a request of `H100`, as in GPU run 1 (109.5 GiB of KV memory per server). The first launch was cancelled after calibration when the laptop running the client went to sleep, despite `--detach`; the relaunch wrote to `/g2b` on the volume and recalibrated.

### 3.3 Caveats to state in the paper

| Caveat | Severity |
|---|---|
| llm-d predicted latency is our reimplementation; its predictor is our replica model, not llm-d's XGBoost sidecar | Medium |
| One run per router, one trace window, no error bars | Medium |
| One configuration: 8B model, 4 GPUs (H200 for run 1 and G2, H100 for G1), one trace | Medium |
| Dynamo is our reimplementation with its own prefix tree in the gateway (D16); the simulator underestimated it by 10.9 points at 1× | Medium |
| The simulator is less accurate for llm-d (5 and 9 points) than for Abyss, always in llm-d's favor | Low |
| The simulator overestimated `llm-d-sticky` at 2× by 36.5 points (G2); the ranking still matched | Medium |
| 1 failed request of 1,750 at 2× | Very low |

## 4. Goals and non-goals

### 4.1 Goals

| ID | Goal | Measured by |
|---|---|---|
| G1 | Abyss does not fall below the best size-interval setting when the TTFT objective loosens | Sensitivity table on all four workloads after C1 |
| G2 | The llm-d comparison uses llm-d's current default router | `llm-d-sticky` in the main tables |
| G3 | The GPU section covers two deployed routers and the strongest heuristic | GPU table with Abyss, llm-d predicted latency, Dynamo and tuned size-interval |
| G4 | Every number in README, `docs/evaluation.md` and the paper comes from committed results | `report.py` and `build_paper.py` run clean on `main` |
| G5 | POMACS submission by 2027-01-11 | Submission receipt |
| G6 | Abyss matches tuned size-interval without per-workload tuning, or the paper states exactly where it does not | S1 to S4 and R2 |

### 4.2 Non-goals

- 70B models, more than 4 GPUs, or other workloads on GPUs.
- llm-d's XGBoost predictor (only if a reviewer asks; see D4).
- Running llm-d's or Dynamo's own software.
- Changing `llm-d-predicted`. The GPU results above depend on it (D3).

## 5. Ownership

| Person | Owns | Reviews |
|---|---|---|
| Rishi | G0, R1, G1, S2, S4, R2, W1, W4, all Modal runs on Rishi's account | C1, C2, S1, S3, W2 |
| Vidhi | C1, C2, G2, S1, S3, G4, W2, W3 | G0, S2, S4, R2, W1 |

Owners for C1 and C2 are proposed by Rishi and need Vidhi's confirmation (D6). The same holds for S1, S3 and G4 (D14).

## 6. Work flow

### 6.1 Order

**Phase 3: Fixes, in parallel**

1. Rishi: G0, commit the first GPU results and this plan. Vidhi reviews and merges.
2. Vidhi: C1, Abyss objective fix. Rishi reviews and merges.
3. Vidhi: C2, llm-d current default router. Rishi reviews and merges. C2 may run alongside C1.

**Phase 4: Rerun and GPU runs, starting after C1 and C2 are merged**

1. Rishi: R1, full results rerun.
2. Rishi: G1, GPU run on Rishi's account (Abyss, Dynamo).
3. Vidhi: G2, GPU run on Vidhi's account (Abyss, tuned size-interval, `llm-d-sticky`). G1 and G2 may run on the same day.

**Phase 4b: Size-interval gap, alongside Phase 4**

1. Vidhi: S1, diagnose why tuned size-interval beats Abyss on toolagent-70b and mixed-hetero.
2. Rishi: S2, the pricing argument for when Abyss separates long prompts, after S1.
3. Vidhi: S3, traffic-shift experiment. Rishi: S4, `abyss-pool` that picks its own cutoff. S3 and S4 may run alongside S1.
4. Rishi: R2, 10-seed rerun of the headline tables and the S3 and S4 experiments.
5. Optional, Vidhi: G4, GPU run on a workload where size-interval leads in the simulator, with January credit.

**Phase 5: Paper and submission**

1. Rishi: W1, GPU section in the report scripts and paper.
2. Vidhi: W2, baseline and limitation text.
3. Vidhi: W3, final check.
4. Rishi: W4, arXiv and POMACS submission.
5. Optional, either: G3, GPU repeat on a second trace window with Rishi's January credit.

### 6.2 Step lifecycle

1. Owner pulls `main` and creates the step's branch.
2. Owner implements, runs the step's verification and the golden check (section 8.4).
3. Owner opens a PR titled `[<step id>] <step name>` and sets the Status row to `In review`. Handoff to the reviewer.
4. Reviewer runs the verification and either requests changes or merges with a merge commit.
5. After a merge, the Status row reads `Merged` with the PR number.

### 6.3 Target dates

| Date | Milestone |
|---|---|
| 2026-12-14 | C1 and C2 merged |
| 2026-12-15 | R1 merged |
| 2026-12-15 | S1 merged |
| 2026-12-18 | G1 and G2 done |
| 2026-12-21 | S3 and S4 merged |
| 2026-12-23 | S2 merged |
| 2026-12-26 | R2 merged |
| 2026-12-27 | W1 and W2 merged |
| 2026-12-28 | Checkpoint (D15): submit to POMACS on 2027-01-11 or move to a later deadline |
| 2026-12-30 | W3 done, arXiv |
| 2027-01-04 | POMACS abstract |
| 2027-01-11 | POMACS paper |

If C1 has no fix that passes its checks by 2026-12-14, C1 switches to its fallback (section 9.2) so the dates hold.

## 7. Status

Update this table at every handoff. Status values: `Blocked`, `Ready`, `In progress`, `In review`, `Merged`, `Done`.

| Step | Name | Owner | Reviewer | Depends on | Branch | Status | PR |
|---|---|---|---|---|---|---|---|
| G0 | First GPU results and this plan | Rishi | Vidhi | none | `gpu-run-1` | Merged | #41 |
| C1 | Abyss objective fix | Vidhi | Rishi | none | `abyss-objective` | Merged | #43 |
| C2 | llm-d current default router | Vidhi | Rishi | none | `llm-d-sticky` | Merged | #42 |
| R1 | Full results rerun | Rishi | Vidhi | C1, C2 | `rerun-3` | Merged | #47 |
| G1 | GPU run: Abyss and Dynamo | Rishi | none | C1 | none | Done | #48 |
| G2 | GPU run: Abyss, tuned size-interval, `llm-d-sticky` | Vidhi | Rishi | C1, C2 | `gpu-run-g2` | Done | #53 |
| W1 | GPU section in report and paper | Rishi | Vidhi | R1, G1, G2 | `writeup-gpu` | Merged | #55 |
| S1 | Size-interval diagnosis | Vidhi | Rishi | none | `sita-diagnosis` | Merged | #49 |
| S2 | Pricing argument for size separation | Rishi | Vidhi | S1 | `sita-theory` | Merged | #51 |
| S3 | Traffic-shift experiment | Vidhi | Rishi | none | `traffic-shift` | Merged | #54 |
| S4 | Self-tuning `abyss-pool` | Rishi | Vidhi | none | `abyss-pool-auto` | Merged | #50 |
| S5 | Comparison with PARK | Rishi | Vidhi | none | `park-comparison` | Merged | #52 |
| S6 | Formal statements for S2 | Rishi | Vidhi | S2 | `sita-theory` | Merged | #51 |
| R2 | 10-seed rerun | Rishi | Vidhi | R1, S3, S4 | `rerun-4` | Merged | #56 |
| G4 | GPU run on a size-interval workload (optional) | Vidhi | none | R1, G2 | none | Blocked | |
| W2 | Baseline and limitation text | Vidhi | Rishi | W1, S1 | `writeup-baselines` | Merged | #57 |
| P1 | Figure fix and paper rebuild | Rishi | Vidhi | W2 | `plot-sticky` | In review | #59 |
| W3 | Final check | Vidhi | none | W2, S2, R2, P1 | none | Blocked | |
| W4 | arXiv and POMACS submission | Rishi | none | W3 | none | Blocked | |
| G3 | GPU repeat on a second window (optional) | Rishi | none | G1, G2 | none | Blocked | |

## 8. Rules for every step

### 8.1 Code

- Run `gofmt -l .` (must print nothing), `go vet ./...` and `go test ./...` before opening a PR.
- New behavior is opt-in unless the step says otherwise. C1 is the one step allowed to change Abyss's default behavior.
- Add unit tests next to the code they test.
- Touch only what the step needs. Mention unrelated problems in the PR body.

### 8.2 Results files

- Feature PRs never commit changes under `results/`, `docs/figures/` or `paper/`. Put local numbers in the PR body.
- Only R1 commits regenerated simulator results. G0, G1, G2 and G3 commit only under `results/gpu*/`.
- Final simulator numbers come from Rishi's machine (Windows 11, AMD Ryzen 3 3250U, Go 1.27.0 windows/amd64). arm64 Macs differ by up to about 1 point, so margins near 1 point are ties.

### 8.3 Writing

- No em dashes or en dashes anywhere. Neutral engineering tone.
- Numbers in README, `docs/evaluation.md` and the paper come from `scripts/report.py` and `scripts/build_paper.py`. Never type a result by hand.

### 8.4 Golden check

Same command as Phase 1: build `main` and the branch, run

```sh
$bin bench --preset agent-8b --seed-list 1 --scales 1 --timeline=false \
  --policies abyss,sita,llm-d,least-work,llm-d-predicted --out golden-<name>.json
```

on both, and compare `(policy, scale, attainment, ttft_p99, tpot_p99)`. Always pass `--out`; the default overwrites `results/agent-8b.json`.

- C2 must print `PASS`.
- C1 changes `abyss` by design. Every other row, including `llm-d-predicted`, must match.
- Every step after C1 must match every row, including `abyss` (D13).

### 8.5 Branches and commits

- One branch per step, named as in the Status table, created from the latest `main`.
- Small commits with imperative subjects. No AI credit, no co-author trailers, no session links.

### 8.6 Modal runs

- Run the Modal client from a virtual environment on D: with `MODAL_CONFIG_PATH` pointing to D:. In Git Bash also set `MSYS_NO_PATHCONV=1`, or volume paths such as `/` turn into Windows paths.
- Before the first launch on an account: usage limit $30, spend limit $0, Hugging Face access to `meta-llama/Llama-3.1-8B-Instruct`, and `modal secret create huggingface HF_TOKEN=...` typed in your own terminal.
- Every launch includes `abyss`, so each comparison stays within one launch and one GPU type.
- Record the GPU type from `Available KV cache memory` in `logs/server-8001.log` (about 109.5 GiB on H200; less on H100).
- Pass `--out results/gpu/<step>` (for example `g1`). The volume still holds GPU run 1 at its root, and without `--out` a launch would skip every policy run 1 measured and reuse its calibration.
- Download with `modal volume get abyss-results /<step> <dir> --force` and copy into a new `results/gpu-<step>/` folder.

### 8.7 GPU pre-launch checklist

Every GPU run (G2, G3, G4) goes through these checks before launch, as G1 did. Each launch has budget for one attempt.

**Code**

1. Launch from a clean checkout of current `main` (for example a new worktree), never from a feature branch. Modal uploads the folder it is launched from.
2. `git log` shows the fixes the run needs: C1 (#43), C2 (#42), `--out` and GPU type detection (#44), gateway cache view (#46).
3. Every policy in the launch has a cache view without engine contents (D16): `llm-d`, `llm-d-sticky`, `llm-d-predicted`, `dynamo`, `sita` and `abyss` do. A new policy must fall back to its own prefix tree when `Backend.Match` is nil, with a unit test.
4. If any routing code changed since the last GPU run, the golden check (section 8.4) prints `PASS` with every policy in the launch added to `--policies`.

**Dry run**

5. Against emulated servers on the laptop, with the launch's policies and both loads:
   `DRY_RUN=1 OUT=results/gpu/<step>-dry POLICIES="..." SCALES="1 2" DURATION=120 sh scripts/gpu/run-all.sh`
   Needs `./abyss` built and `traces/` fetched. Pass: every run finishes, 0 failed requests, `meta.json` written.

**Account and storage**

6. New account only: usage limit $30, spend limit $0, Hugging Face access to Llama 3.1 approved, `huggingface` secret created in your own terminal, then the smoke test (`--smoke`, about $1) finishes without errors.
7. `modal secret list` shows `huggingface`.
8. `modal volume ls abyss-results /<step>` returns "No such file or directory". Pass `--out results/gpu/<step>`; without it the launch resumes GPU run 1's files at the volume root.
9. Remaining credit covers the run: 4 × H100 cost about $16 per hour in G1 (45 minutes for 4 policy runs), so estimate about 11 minutes per policy run at 1× and 2× plus 15 minutes of startup. The spend limit stops the run when credit runs out; finished policy runs stay in the volume and resume on relaunch with the same `--out`.
10. Every launch includes `abyss` (D2).

**Windows client**

11. Set `MODAL_CONFIG_PATH` to the token file on D:, `MSYS_NO_PATHCONV=1` in Git Bash, and `PYTHONIOENCODING=utf-8` (the client prints characters the Windows console encoding rejects).

**During and after the run**

12. Do not relaunch while the app is running (`modal app list`). Check `meta.json` in the volume for the GPU type once calibration finishes.
13. Download with `modal volume get abyss-results /<step> <dir> --force`, keep a copy outside the repo, and copy into `results/gpu-<step>/`; logs stay out (ignored).
14. Check before committing: failed requests under 1%, `summary.json` has every policy at every load, and compare real with simulated attainment per policy.

## 9. Phase 3: Fixes

### G0 First GPU results and this plan (Rishi)

Branch `gpu-run-1`:

1. `scripts/gpu/modal_run.py`: installs vLLM with `uv pip install --exclude-newer 2025-09-01T00:00:00Z`. Without the pin, pip pulled `transformers` 5.27, which removed an attribute vLLM 0.10.1.1 calls, and vLLM crashed at startup.
2. `results/gpu/`: calibration, gateway config, simulator predictions, per-run summaries and per-request logs for the run in section 3. Server and gateway logs stay out (ignored).
3. `WORKPLAN.md`: this plan.

**Done when:** merged. Handoff: C1 and C2 to Vidhi.

### C1 Abyss objective fix (Vidhi)

#### 9.1 Problem

On agent-8b at 0.75× load, Abyss's attainment falls as the TTFT objective loosens: 82.7%, 77.4%, 57.9% and 51.5% at 1×, 2×, 4× and 8× the objective, below tuned size-interval (66.8%) from 4× on. With the client timeout held fixed it still falls (57.5% and 54.7%), so the objective causes it. The hit rate falls from 0.886 to 0.66 and preemptions rise from 32 to 879.

Cause, in `internal/policy/abyss.go`:

- Line 351: `cost.Cache = Eta * val / refSLO`, where `refSLO` is a running mean of TTFT objectives. A looser objective makes evicting cached prefixes cheaper.
- Line 346: `delay = ttft/sT + 0.25*tpot/sP`. The TTFT term shrinks with the objective; the TPOT term does not, so the tie-break shifts toward spreading load.
- With a loose objective every replica's TTFT miss probability is near 0, so cache hits stop mattering in `Own`, and the TPOT terms decide.

#### 9.2 Task

1. Try a change that keeps cache affinity when the objective is loose. Candidates, smallest first:
   - Normalize the cache cost and the TTFT tie-break by a fixed time scale (for example the preset's reference TTFT objective) instead of the running objective.
   - Price evicted blocks by the recompute work they cause (capacity), not only by TTFT relative to the objective.
2. Keep a change only if it passes all of these:
   - Agent-8b sweep (`PRESETS= SCALE_PRESETS=agent-8b sh scripts/run-sensitivity.sh`; an unset `PRESETS` also runs the 70b presets in the first loop): Abyss at or above tuned size-interval at every scale.
   - All four presets at the default objective, 3 seeds, scales 0.75 and 1: Abyss within 0.5 points of `main` or better.
   - Golden check: every row except `abyss` matches, including `llm-d-predicted`.
3. **Fallback** if no change passes by 2026-12-14: no code change. W2 states the limitation using the `ttft-scale` table from #39.

PR body: the before and after sweep on agent-8b, the four-preset table, and the golden output.

**Done when:** merged. Unblocks R1 (with C2) and G1.

### C2 llm-d current default router (Vidhi)

#### 9.3 Background

llm-d's default moved from the weighted blend (prefix 3, queue 2, KV utilization 2, no-hit LRU 2, max-score picker) to "sticky until saturated": `prefix-cache-affinity-filter` (keep endpoints with prefix match at least 0.8), then `token-load-scorer` (score `current_uncached_in_flight + prompt_tokens × (1 - hit_rate)`, lower is better), then `max-score-picker`. Affinity breaks when the sticky endpoint's load exceeds τ = `peakPrefillThroughput × maxTTFTPenaltyMs`. Source: llm-d blog "Sticky until saturated: token-aware routing" (2026-08-17). Read the blog's appendix configmaps for the shipped values of `peakPrefillThroughput` and `maxTTFTPenaltyMs` before coding; the post's experiments use τ = 286,720 tokens.

#### 9.4 Task

1. New policy `llm-d-sticky` in `internal/policy/`, with optional parameters `llm-d-sticky:threshold,tau`. Defaults from the configmaps.
2. Unit tests: sticks to the cached replica below τ, leaves it above τ, picks the lowest token load without a match.
3. Add `llm-d-sticky` to the policy lists in `scripts/run-*.sh` that include `llm-d`, to `scripts/gpu/env.sh` `POLICIES`, and to the tuning families if it has parameters.
4. `docs/design.md` section 6: add the column. Rename the existing `llm-d` label to "llm-d weighted blend (pre-August 2026 default)" in `report.py` and `build_paper.py`.
5. Do not change `llm-d` or `llm-d-predicted`.

PR body: `llm-d-sticky` attainment on all four presets (3 seeds, 0.75× and 1×) next to `llm-d` and Abyss, and the golden `PASS`.

**Done when:** merged. Unblocks R1 (with C1) and G2.

## 10. Phase 4: Rerun and GPU runs

### R1 Full results rerun (Rishi)

1. `sh scripts/reproduce.sh` on Rishi's machine. This also produces the `ttft-scale` sensitivity files (#39) and tuned `disagg-kv` (#40), which `results/` lacks today.
2. `python scripts/report.py` and `python scripts/build_paper.py`.
3. Compare with `main` using the Phase 2 compare script: only Abyss rows, new policies and timing fields may change.
4. PR body: headline table before and after, the agent-8b sweep after C1.

**Done when:** merged. Unblocks W1 (with G1 and G2).

### G1 GPU run: Abyss and Dynamo (Rishi, Rishi's Modal account)

```sh
modal run --detach scripts/gpu/modal_run.py --policies "abyss dynamo" --scales "1 2" --hours 1.5 --out results/gpu/g1
```

- Estimated cost about $13 of the remaining $17 on Rishi's account.
- Commit to `results/gpu-g1/` on branch `gpu-run-g1`; Vidhi reviews.

**Done when:** the run finishes with fewer than 1% failed requests and the results are merged.

### G2 GPU run: Abyss, tuned size-interval, llm-d-sticky (Vidhi, Vidhi's Modal account)

Go through the pre-launch checklist in section 8.7 first. On a new account it includes the smoke test, `modal run scripts/gpu/modal_run.py --smoke` (1 GPU, about $1, writes to `results/gpu/smoke`). It checks the Hugging Face token and Llama 3.1 access, the Modal secret, the image build and the model download before the 4-GPU launch. Launch G2 only if it finishes without errors.

```sh
modal run --detach scripts/gpu/modal_run.py --policies "abyss sita:24576,1 llm-d-sticky" --scales "1 2" --hours 2 --out results/gpu/g2
```

- `sita:24576,1` stays: R1 does not run `scripts/gpu/predict-heldout.sh`, and on current `main` that script gives the same size-interval attainment as the committed `results/gpu-heldout/sim.json` (checked 2026-12-11). G2 does not wait for R1.
- Estimated cost about $19 to $21 of $30.
- Commit to `results/gpu-g2/` on branch `gpu-run-g2`; Rishi reviews.

**Done when:** the run finishes with fewer than 1% failed requests and the results are merged.

### G3 GPU repeat on a second window (optional, Rishi, January credit)

- Needs a small change: a `SEED` variable in `scripts/gpu/env.sh` passed as `--seed` to the replay and the prediction, so another trace window can run.
- Policies: `abyss llm-d-predicted dynamo`, 1× and 2×, about $20 after the credit renews on 2027-01-01.
- Gives error bars for the GPU table. Skip if it would delay W4.

## 11. Phase 4b: Size-interval gap

Tuned size-interval beats Abyss on toolagent-70b and mixed-hetero. These steps find out why, test whether Abyss's advantage is that it needs no tuning, and give the paper an argument for when pricing separates long prompts on its own. Under D13 none of them change `abyss`; new behavior goes into new policy names.

### S1 Size-interval diagnosis (Vidhi)

1. On toolagent-70b and mixed-hetero at 0.75× and 1×, compare Abyss with tuned size-interval per request: replica chosen by prompt length, cache hit rate, TTFT and TPOT misses, preemptions, and load on the slowest replicas.
2. Say which effect explains the gap: a cost Abyss misprices, or an advantage that fixed pools have by construction.
3. A short report in `docs/` with the tables and the conclusion. No change to `abyss`.

**Done when:** merged. Unblocks S2 and feeds W2.

### S2 Pricing argument for size separation (Rishi)

1. From the cost model in `docs/theory.md` section 5, derive when the cheapest placement sends long prompts away from replicas serving short ones, as a condition on prefill size, chunk size and decode load.
2. Check the condition against the simulator: the share of long prompts Abyss separates should follow it.
3. Add the result to `docs/theory.md` and a paper subsection. If the condition does not hold up, record that in the decision log and drop the subsection.

**Done when:** merged. Feeds W3.

### S3 Traffic-shift experiment (Vidhi)

1. Tune size-interval and `abyss-pool` on one traffic mix and run them, unchanged, on another: a change of preset, and a trace whose mix of prompt lengths shifts halfway through.
2. Report Abyss, both tuned settings at their tuned values, and each re-tuned on the new mix.
3. A new script `scripts/run-shift.sh` writing to `results/shift/`. Feature PRs still commit no results (section 8.2); R2 does.

**Done when:** merged. Unblocks R2 (with S4).

### S4 Self-tuning abyss-pool (Rishi)

1. New policy `abyss-pool-auto`: `abyss-pool` that sets its cutoff online, for example from the prompt lengths whose placements Abyss's prices already separate.
2. Unit tests for the cutoff update. Tuning family only if it gains parameters.
3. PR body: `abyss-pool-auto` next to Abyss, tuned size-interval and tuned `abyss-pool` on all four presets, 3 seeds, 0.75× and 1×.

**Done when:** merged. Unblocks R2 (with S3).

### S5 Comparison with PARK (Rishi)

PARK (arXiv 2611.34584, November 2026) prices compute and memory with dual variables from a fluid model to route multi-turn sessions and retain KV cache, evaluated on up to 128 H200 GPUs. Reviewers will compare Abyss with it.

1. Read the paper and list where Abyss and PARK differ: what is priced (per-request externality on co-located requests against fleet-level dual prices), the objective, the time scale, and what each needs to know.
2. Add PARK to related work in `scripts/build_paper.py` and to the references, and one sentence in the introduction if the overlap needs it.
3. If PARK's design suggests a baseline that fits the simulator, note it as a candidate for G3 or a later round. Do not add it before R2.

**Done when:** merged.

### S6 Formal statements for S2 (Rishi)

1. Write section 7.1 of `docs/theory.md` as numbered statements with proofs: the delay bound under chunked prefill, the saturation bound `ext_r(q) <= M_r`, and the placement of a lost prompt. State each assumption.
2. Carry the statements into the paper with the proofs in the appendix.
3. Same branch and PR as S2 (#51).

**Done when:** merged with S2.

### R2 10-seed rerun (Rishi)

1. Add a `SEEDS` variable to `scripts/run-benchmarks.sh`, `run-tuning.sh` and `run-shift.sh` (default 3), and run them on Rishi's machine (D7) with `SEEDS=10` for agent-8b and mixed-hetero, which are generated, and all 3 windows for the trace presets and the shift trace (D20). Run `run-tuning.sh` before `run-shift.sh`. Other scripts keep R1's results. `run-tuning.sh` now includes the `abyss-pool` family (#50); update the report and paper text that says `abyss-pool` inherits the size-interval cutoff, and use its own tuned setting in the hybrid section.
2. Report 95% confidence intervals in the headline tables; differences inside them are ties.
3. `report.py` and `build_paper.py`; compare with R1: only seed counts, intervals, new policies and timing may change.

**Done when:** merged. Feeds W3.

### G4 GPU run on a size-interval workload (optional, Vidhi, January credit)

1. First run `scripts/gpu/predict.sh` with `PRESET=toolagent-70b` on the GPU configuration. Go ahead only if the simulator puts tuned size-interval ahead of Abyss there.
2. `modal run --detach scripts/gpu/modal_run.py --policies "abyss <tuned sita> <tuned abyss-pool>" --scales "1 2" --hours 1.5 --out results/gpu/g4`, with `PRESET=toolagent-70b` passed through `env.sh`.
3. Commit to `results/gpu-g4/`; Rishi reviews. Skip if it would delay W4.

## 12. Phase 5: Paper and submission

### W1 GPU section in report and paper (Rishi)

1. `scripts/report.py` and `scripts/build_paper.py` read every `results/gpu*/summary.json` and `sim.json`, and render one table: policy, load, real attainment, simulated attainment, difference, TTFT and TPOT percentiles, GPU type.
2. A paragraph with the setup, the simulator's accuracy, and the caveats in section 3.3.
3. Replace "not validated against GPUs" in the limitations, Section 8 and the conclusion with the measured accuracy.
4. `scripts/gpu/README.md`: remove "has not been run yet"; add the Modal notes from section 8.6.

**Done when:** merged. Handoff: W2 to Vidhi.

### W2 Baseline and limitation text (Vidhi)

1. Describe each reimplemented baseline's source and version, including that `llm-d-predicted` uses our replica model instead of llm-d's XGBoost predictor, and why the result holds (the selfish-twin ablation shows the gap comes from the decision rule).
2. The objective-sensitivity result after C1, or the limitation if C1 used its fallback.
3. Machine and Go version of the committed results; margins of about 1 point are ties.

**Done when:** merged. Handoff: W3 to Vidhi.

### W3 Final check (Vidhi)

Fresh clone of `main`: build, tests, `report.py` and `build_paper.py` produce no diff, every number in the paper traces to a file in `results/`, dash scan clean, CI green.

**Done when:** all pass. Handoff: W4 to Rishi.

### W4 arXiv and POMACS submission (Rishi)

1. arXiv preprint from `paper/abyss-paper.pdf`.
2. POMACS abstract by 2027-01-04 and paper by 2027-01-11, in the POMACS template. Check the call for papers for anonymity and arXiv rules first.
3. Delete `WORKPLAN.md` from `main` after submission.

## 13. GPU budget

| Run | Account | Policies | Estimated cost | Status |
|---|---|---|---|---|
| Smoke tests (2) | Rishi | `abyss`, 1 GPU | ~$0.35 | Done |
| GPU run 1 | Rishi | `abyss`, `llm-d-predicted` | ~$13 | Done |
| G1 | Rishi | `abyss`, `dynamo` | ~$15 (4 × H100, 45 min) | Done |
| G2 | Vidhi | `abyss`, `sita:24576,1`, `llm-d-sticky` | ~$20 to $22 (4 × H200, 62 min, plus a cancelled first launch) | Done |
| G3 | Rishi, January credit | `abyss`, `llm-d-predicted`, `dynamo` | ~$20 | Optional |
| G4 | Vidhi, January credit | `abyss`, tuned `sita`, tuned `abyss-pool` | ~$13 to $20 | Optional |

The Starter plan includes $30 of credit per month per account. Do not create extra accounts for credit.

## 14. Decision log

| ID | Date | Decision | Reason |
|---|---|---|---|
| D1 | 2026-12-09 | Pin the Modal image's Python packages to 2025-09-01 | vLLM 0.10.1.1 allows any `transformers` from 4.55, and 5.x breaks it |
| D2 | 2026-12-09 | Accept the H200 GPUs Modal assigned, and include `abyss` in every launch | Calibration measures whatever GPU runs; comparisons stay within one launch |
| D3 | 2026-12-09 | Keep `llm-d-predicted` unchanged | GPU run 1 measured it; changing it would invalidate that result |
| D4 | 2026-12-09 | No XGBoost predictor for now | The selfish-twin ablation shows the gap comes from the decision rule; revisit if a reviewer asks |
| D5 | 2026-12-08 | Objective issue: try a fix (option b), fall back to stating it (option a) | A reviewer would find it, and the GPU runs should test the final Abyss code |
| D6 | 2026-12-09 | C1 and C2 proposed for Vidhi | She diagnosed C1; C2 sits next to her baseline work. Needs her confirmation |
| D7 | 2026-12-08 | Final numbers from Rishi's machine | Cross-machine floating-point differences up to about 1 point |
| D8 | 2026-11-02 | Four commits with a co-author trailer stay as a known exception | No history rewrite |
| D9 | 2026-12-09 | Start W1 before R1, G1 and G2, on `writeup-gpu` | The report code reads every `results/gpu*/` folder, so later runs appear without code changes; only the regenerated docs wait for R1 |
| D10 | 2026-12-09 | `env.sh` sets `HARDWARE` from `nvidia-smi`, and `run-all.sh` writes `meta.json` | GPU run 1 started from the H100 model on H200s, and calibration hit its bandwidth bound; G1 and G2 start from the right model and record the GPU |
| D11 | 2026-12-09 | Commit the `ttft-scale` sensitivity files on `writeup-gpu` before R1 | The paper needs exact numbers for the TTFT objective weakness now; the files come from current `main` code, and R1 regenerates them after C1 |
| D12 | 2026-12-11 | Accept C1 on its 10-seed results; the cache cost cap of 1.75 s is a constant tuned on agent-8b, and W2 states it | With 3 seeds, mixed-hetero at 0.75× (-2.3) and agent-8b at 4× objective, 1× load (0.1 below size-interval) sit inside seed noise of 3 to 5 points; with 10 seeds both pass |
| D13 | 2026-12-11 | Freeze `abyss` after C1; improvements go into new policy names | G1 and G2 measure `abyss` on GPUs, and a later change would leave those runs measuring code the paper does not describe |
| D14 | 2026-12-11 | S1, S3 and G4 proposed for Vidhi; S2, S4 and R2 for Rishi | Vidhi diagnosed C1; R2 must run on Rishi's machine (D7). Needs Vidhi's confirmation |
| D15 | 2026-12-11 | On 2026-12-28, decide between POMACS on 2027-01-11 and a later deadline | If S1 to S4 are not solid by then, choose between the honest version now and a stronger version later, not in the last week |
| D16 | 2026-12-11 | Without engine cache contents, `dynamo` and `sita` use a prefix tree of their own decisions, and GPU predictions run with `--precise-cache=false` | The gateway has no engine cache view, so on GPUs `dynamo` saw no cache hits and `sita` treated every prompt as uncached; the simulator gave them exact contents. Simulator results are unchanged (golden check with 10 policies) |
| D17 | 2026-12-11 | Tune `abyss-pool` as its own family; keep `abyss-pool-auto` as a documented negative result | Held out, tuned `abyss-pool` beats tuned size-interval in 7 of 8 cases. The equal-load cutoff sits 1.3 to 1.9 times above the best cutoff on every workload, and no single correction factor is safe |
| D18 | 2026-12-12 | S2 states the separation condition through lost prompts, not the slack of present requests | A long prompt that will miss everywhere goes to the replica whose requests already miss (77% to 96% at 1x, chance 25%); the slack of present requests does not predict the load threshold on the two 70B traces |
| D19 | 2026-12-12 | Add S5 (PARK comparison) and S6 (formal statements for S2) | PARK is the closest published work and reviewers will compare with it; proofs raise the theory's weight at POMACS |
| D20 | 2026-12-12 | R2 runs 10 seeds on agent-8b and mixed-hetero and 3 windows on the trace presets; the paper states both counts | The traces hold 3 windows of 1200 s, and window 3 is empty |
| D21 | 2026-12-15 | P1 commits the redrawn figures and the rebuilt paper, an exception to section 8.2 | The fix exists to correct the figures, and W3 needs `build_paper.py` to produce no diff on `main` |
