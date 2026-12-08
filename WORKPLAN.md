# Abyss Work Plan: Rishi and Vidhi

This plan splits the remaining CPU-only work on Abyss between two people. None of it needs a GPU: every step runs on the simulator, unit tests and report scripts. The real-GPU run in `scripts/gpu/` stays out of scope.

## Contents

1. [Instructions for Claude](#1-instructions-for-claude)
2. [Current state](#2-current-state)
3. [Goals and non-goals](#3-goals-and-non-goals)
4. [Ownership](#4-ownership)
5. [Work flow](#5-work-flow)
6. [Status](#6-status)
7. [Rules for every step](#7-rules-for-every-step)
8. [Phase 0: Setup](#8-phase-0-setup)
9. [Track A: Disaggregated baseline (Vidhi)](#9-track-a-disaggregated-baseline-vidhi)
10. [Track B: Structural model-error test (Rishi)](#10-track-b-structural-model-error-test-rishi)
11. [Phase 2: Integration](#11-phase-2-integration)
12. [Decision log](#12-decision-log)
13. [Reference](#13-reference)

## 1. Instructions for Claude

Each person runs Claude Code in their own clone. Claude follows these rules in every session that touches this repository.

### 1.1 At session start

1. Read the [Status](#6-status) table.
2. If you don't know whether the user is Rishi or Vidhi, ask once.
3. Tell the user which steps they own that are ready (all dependencies `Merged`), and which of their steps wait on the other person.
4. Don't start a step owned by the other person. If the user asks for one, say who owns it and ask them to confirm a change of owner first.

### 1.2 Handoff events

A handoff message is required at each of these events:

| Event | Next owner |
|---|---|
| Author opens the PR for a step | The reviewer named in the Status table |
| Reviewer requests changes | The author |
| Reviewer approves and merges | The owner of each step this merge unblocks |
| A Phase 0 or Phase 2 step without a PR finishes | The owner of the next step in the flow |

### 1.3 Handoff message format

At each event, Claude does two things in order:

1. Updates the step's row in the Status table (in the same PR when one exists).
2. Prints this block as the last thing in its reply, filled in:

```text
==================== HANDOFF ====================
Done:        <step id> <step name> (<PR #n opened | PR #n merged | finished>)
Next owner:  <Rishi | Vidhi>
Next step:   <step id> <step name>
Action:      <one line, e.g. "Review PR #31" or "Pull main, branch disagg-sim, start A3">
Unblocked:   <step ids now ready, or "none">
Still open:  <your own ready steps you can continue with, or "none">
=================================================
```

When the next owner is the same person (for example Vidhi merges A1 and A2 becomes ready), the block still names that person, so both people see where the flow stands.

### 1.4 Commit and PR rules for Claude

- Never add `Co-Authored-By: Claude`, "Generated with Claude Code", or any Claude or AI credit to commits, PR titles, PR bodies, comments or docs.
- Never include Claude session links anywhere.
- No em dashes or en dashes in code, comments, commit messages, PR text or docs.
- Go and TypeScript code carries no comments, or very short ones where a reader would otherwise misread the code.
- Commit and push only when the user asks.

## 2. Current state

Checked on 2026-12-06.

| Item | State |
|---|---|
| `main` | PR #27 (`hybrid`) merged on 2026-12-06, CI green |
| `hybrid` contents | `abyss-pool[:cutoff,k]` policy, `bench --seed-list`, `scripts/run-hybrid.sh`, `scripts/gpu/predict-heldout.sh`, `scripts/gpu/modal_run.py`, paper section 6.7 and Table 5, full results rerun |
| Results | Simulator only. Abyss leads tuned size-interval on 2 of 4 workloads at 1x load; `abyss-pool` matches or beats `sita` in all 14 held-out comparisons |
| Open limitations this plan addresses | No disaggregated prefill and decode baseline. The twin and the simulated replicas share engine code, so structural differences between a twin and a real engine are untested |

## 3. Goals and non-goals

### 3.1 Goals

| ID | Goal | Measured by |
|---|---|---|
| G1 | Compare Abyss with a tuned disaggregated prefill and decode baseline on all four presets | New table in `docs/evaluation.md` and paper section 6.10 |
| G2 | Measure how much Abyss loses when the simulated replicas differ structurally from its twin | New rows in the robustness section and paper section 6.5 |
| G3 | Keep every existing result reproducible and unchanged by default | Golden check (section 7.4) passes on every PR |

### 3.2 Non-goals

- Running anything on GPUs, Modal or cloud machines.
- Disaggregation support in the live gateway (`abyss serve`), the emulator or the dashboard beyond a policy label.
- Making Abyss itself disaggregation-aware.
- Changing Abyss's twin to compensate for structural errors. Track B measures; it doesn't fix.

## 4. Ownership

| Person | Owns | Reviews |
|---|---|---|
| Rishi | Phase 0 repo steps, Track B, results rerun, structural write-up, wrap-up | All Track A PRs |
| Vidhi | Environment setup, Track A, disaggregation write-up, final check | All Track B PRs |

**Why this split:**

- Rishi owns the GitHub repository and the machine that holds the current results, so Rishi commits `hybrid` and regenerates `results/`.
- Track A mostly changes `internal/cluster` and `internal/policy`. Track B mostly changes `internal/engine` and `internal/perf`. The two tracks overlap in only two places: `cluster.Config` and the flags in `cmd/abyss/sim.go`.
- Cross review means each person reads the other's code, so either can explain the whole project.

## 5. Work flow

### 5.1 Order

**Phase 0: Setup, one step at a time**

1. Rishi: P0.1, merge the `hybrid` branch.
2. Rishi: P0.2, publish this plan and invite Vidhi.
3. Vidhi: P0.3, environment setup and golden baseline.

**Phase 1: Two tracks in parallel, starting after P0.3**

Track A (Vidhi builds, Rishi reviews):

1. Vidhi: A1, KV transfer model and flags. Opens a PR.
2. Rishi: reviews and merges A1.
3. Vidhi: A2, disaggregated policy and roles. Opens a PR.
4. Rishi: reviews and merges A2.
5. Vidhi: A3, two-stage requests in the simulator. Opens a PR.
6. Rishi: reviews and merges A3.
7. Vidhi: A4, tuning, run script and UI label. Opens a PR.
8. Rishi: reviews and merges A4.

Track B (Rishi builds, Vidhi reviews):

1. Rishi: B1, ground-truth engine overrides. Opens a PR.
2. Vidhi: reviews and merges B1.
3. Rishi: B2, non-mixing scheduler variant. Opens a PR.
4. Rishi: B3, kernel-shape variants. Opens a PR. B3 may start right after B1, alongside B2.
5. Vidhi: reviews and merges B2 and B3.
6. Rishi: B4, structural run script. Opens a PR.
7. Vidhi: reviews and merges B4.

Both tracks combined, in the suggested order:

| # | Rishi | Vidhi |
|---|---|---|
| 1 | B1 | A1 |
| 2 | Review A1 | Review B1 |
| 3 | B2, then B3 | A2 |
| 4 | Review A2 | Review B2 and B3 |
| 5 | B4 | A3 |
| 6 | Review A3 | Review B4 |
| 7 | Wait for A4 | A4 |
| 8 | Review A4 | |

**Phase 2: Integration, one step at a time, starting after A4 and B4 are merged**

1. Rishi: I1, full results rerun.
2. Vidhi: I2, disaggregation write-up.
3. Rishi: I3, structural write-up, limitations and README.
4. Vidhi: I4, final check.
5. Rishi: I5, wrap-up.

Within a track, a step starts once the steps it depends on are merged. A person may start the next step on a branch stacked on an open PR, but must rebase onto `main` after the earlier PR merges.

### 5.2 Step lifecycle

1. Owner pulls `main` and creates the step's branch.
2. Owner implements, runs the step's verification commands and the golden check.
3. Owner opens a PR titled `[<step id>] <step name>` and updates the Status row to `In review`. Handoff to the reviewer.
4. Reviewer reads the diff, runs the verification commands, and either requests changes (handoff to the owner) or approves and merges with a merge commit, matching the existing history (handoff to whoever the merge unblocks).
5. After a merge, the Status row reads `Merged` with the PR number.

## 6. Status

Claude updates this table at every handoff. Status values: `Blocked`, `Ready`, `In progress`, `In review`, `Merged`, `Done` (for steps without a PR).

| Step | Name | Owner | Reviewer | Depends on | Branch | Status | PR |
|---|---|---|---|---|---|---|---|
| P0.1 | Merge the `hybrid` branch | Rishi | none | none | `hybrid` | Merged | #27 |
| P0.2 | Publish this plan and invite Vidhi | Rishi | none | P0.1 | `main` | Done | |
| P0.3 | Environment setup and golden baseline | Vidhi | none | P0.2 | none | Done | |
| A1 | KV transfer model and flags | Vidhi | Rishi | P0.3 | `disagg-transfer` | Merged | #28 |
| A2 | Disaggregated policy and roles | Vidhi | Rishi | A1 | `disagg-policy` | Merged | #30 |
| A3 | Two-stage requests in the simulator | Vidhi | Rishi | A2 | `disagg-sim` | Merged | #33 |
| A4 | Tuning, run script and UI label | Vidhi | Rishi | A3 | `disagg-runs` | Merged | #34 |
| B1 | Ground-truth engine overrides | Rishi | Vidhi | P0.3 | `truth-config` | Merged | #29 |
| B2 | Non-mixing scheduler variant | Rishi | Vidhi | B1 | `truth-sched` | Merged | #31 |
| B3 | Kernel-shape variants | Rishi | Vidhi | B1 | `truth-kernels` | Merged | #32 |
| B4 | Structural run script | Rishi | Vidhi | B2, B3 | `truth-runs` | Merged | #35 |
| I1 | Full results rerun | Rishi | Vidhi | A4, B4 | `rerun` | Merged | #36 |
| I2 | Disaggregation write-up | Vidhi | Rishi | I1 | `writeup-disagg` | Merged | #37 |
| I3 | Structural write-up, limitations, README | Rishi | Vidhi | I2 | `writeup-structural` | Merged | #38 |
| I4 | Final check | Vidhi | none | I3 | none | Done | |
| I5 | Wrap-up | Rishi | none | I4 | `main` | Ready | |

## 7. Rules for every step

### 7.1 Code

- Run `gofmt -l .` (must print nothing), `go vet ./...` and `go test ./...` before opening a PR. CI runs the same three plus `go build ./cmd/abyss` and the web build.
- New behavior is opt-in. With no new flag or policy selected, every code path must behave exactly as on `main`.
- Add unit tests next to the code they test, in the package's existing `_test.go` file.
- Touch only what the step needs. Mention unrelated problems in the PR body instead of fixing them.
- No speculative options, abstractions or error handling beyond what the step describes.

### 7.2 Results files

- Feature PRs never commit changes under `results/`, `docs/figures/` or `paper/`. Those files regenerate in full, so every feature branch would conflict with every other.
- Put the numbers from your local runs in the PR body instead.
- Only I1 commits regenerated results.

### 7.3 Writing

- No em dashes or en dashes anywhere.
- Neutral engineering tone. State numbers; skip adjectives.
- Follow the existing structure of `docs/evaluation.md`, `README.md` and `scripts/build_paper.py`.
- Numbers in README, `docs/evaluation.md` and the paper come from `scripts/report.py` and `scripts/build_paper.py`. Never type a result by hand.

### 7.4 Golden check

The simulator is deterministic, so a change that is truly opt-in leaves attainment unchanged to the last digit. Run this check on every PR in Phase 1.

```sh
git worktree add ../abyss-main main
(cd ../abyss-main && go build -o abyss-main ./cmd/abyss)
go build -o abyss ./cmd/abyss
for bin in ../abyss-main/abyss-main ./abyss; do
  $bin bench --preset agent-8b --seed-list 1 --scales 1 --timeline=false \
    --policies abyss,sita,llm-d,least-work --out "golden-$(basename $bin).json"
done
python -c "import json,sys; p=lambda f:[(x['policy'],x['scale'],x['attainment'],x['ttft_p99'],x['tpot_p99']) for x in json.load(open(f))['points']]; a,b=p(sys.argv[1]),p(sys.argv[2]); print('golden check', 'PASS' if a==b else 'FAIL'); [print(x,y) for x,y in zip(a,b) if x!=y]" golden-abyss-main.json golden-abyss.json
```

Run it from Git Bash on Windows. Delete the `golden-*.json` files and remove the worktree (`git worktree remove ../abyss-main`) before committing. Paste the `PASS` line into the PR body.

### 7.5 Branches and commits

- One branch per step, named as in the Status table, created from the latest `main`.
- Small commits with imperative subjects, matching the existing history (for example `Start replica twins at the first decision time`).
- No AI or Claude credit, no co-author trailers, no session links.
- Rebase on `main` before opening the PR. If `cluster.Config` or `cmd/abyss/sim.go` conflict, the person merging second resolves the conflict.

## 8. Phase 0: Setup

### P0.1 Merge the `hybrid` branch (Rishi)

1. On Rishi's machine, in `D:\1_projects\Deep Infra\pigou`, commit the `hybrid` changes in four commits:
   1. Policy and CLI: `internal/policy/abyss.go`, `internal/policy/policy_test.go`, `cmd/abyss/sim.go`, `web/src/api.ts`, `internal/ui/dist/`.
   2. Scripts: `scripts/run-hybrid.sh`, `scripts/reproduce.sh`, `scripts/report.py`, `scripts/build_paper.py`, `scripts/gpu/`.
   3. Results: `results/`.
   4. Docs and paper: `README.md`, `docs/`, `paper/`.
2. Push `hybrid`, open a PR to `main`, wait for CI to pass, merge.

**Done when:** `hybrid` is merged and CI on `main` is green.

### P0.2 Publish this plan and invite Vidhi (Rishi)

1. Commit `WORKPLAN.md` to `main` with the P0.1 row set to `Done` and the PR number filled in.
2. Add Vidhi as a collaborator on the GitHub repository with write access.
3. Each person adds this line to a `CLAUDE.local.md` file at the repo root (not committed, ignored by Git):

   ```text
   Follow WORKPLAN.md: section 1 (Instructions for Claude) applies to every session.
   ```

   Add `CLAUDE.local.md` to `.gitignore` in the same commit as the plan if it isn't there.

**Done when:** Vidhi has accepted the invite. Handoff to Vidhi for P0.3.

### P0.3 Environment setup and golden baseline (Vidhi)

1. Clone the repository.
2. Install Go 1.22 or newer, Python 3 with `matplotlib`, Node 20 (only for the dashboard build in A4), and Chrome or Edge (used headless by `scripts/build_paper.py` for the PDF).
3. Run:

   ```sh
   make build
   go test ./...
   sh scripts/fetch-traces.sh
   ./abyss bench --preset agent-8b --seed-list 1 --scales 1 --timeline=false --policies abyss,sita --out ../smoke.json
   ```

4. Read, in this order: `README.md`, `docs/theory.md` sections 1 to 5, `internal/policy/policy.go`, `internal/engine/engine.go` (`startStep`, `completeStep`, `ForceDecoding`), `internal/cluster/sim.go` (`Run`, `dispatch`, `listener`), `internal/policy/sita.go`.
5. Run the golden check from section 7.4 once with both binaries built from `main`. It must print `PASS`.

**Done when:** tests pass, the smoke bench finishes, and the golden check passes. Handoff: A1 ready for Vidhi, B1 ready for Rishi.

## 9. Track A: Disaggregated baseline (Vidhi)

### 9.1 Background

In a disaggregated deployment (DistServe, Splitwise, llm-d and vLLM P/D), some replicas only run prefill and the rest only run decode. A request runs its prompt on a prefill replica, its KV cache moves over the network to a decode replica, and the decode replica generates the remaining tokens. Decodes never share a step with a long prefill, which removes the interference that Abyss prices. Reviewers will ask why Abyss beats colocated routers when disaggregation removes the problem by construction. Track A answers that with a tuned disaggregated baseline in the same simulator.

### 9.2 Architecture

```text
arrival ──> Route() picks a prefill replica (prefill pool only)
               │
               ▼
   prefill engine runs the prompt with OutputLen = 1
               │  OnFinish
               ▼
   sim schedules transfer done at  t + KVTransferTime(input tokens)
               │
               ▼
   RouteDecode() picks a decode replica that can accept the request
     │ none can accept                     │ found
     ▼                                     ▼
   sim-level decode queue (FIFO),       decode engine: ForceDecoding(r, 1)
   retried on every decode finish       client TTFT recorded here
                                           │
                                           ▼
                                        normal decoding, OnFinish = client finish
```

### 9.3 Architecture decisions

| ID | Decision | Reason | Rejected alternative |
|---|---|---|---|
| AD1 | Disaggregation is a policy (`disagg:P`) that declares replica roles through an optional interface. The simulator checks for the interface and runs the two-stage path only for that policy | No preset or fleet config changes; every other policy sees the colocated fleet as before; `abyss tune` can grid over `P` like any parameterized policy | A `cluster.Config.Disagg` field, which would need every preset and every policy to know about roles |
| AD2 | The prefill stage runs as an engine request with `OutputLen = 1` that finishes on its own | Mirrors the vLLM P/D proxy, which sends `max_tokens=1` to the prefill server; reuses the engine's normal finish path instead of removing a request mid-step | Calling `engine.Remove` from inside a listener callback, which mutates `running` while `completeStep` iterates it |
| AD3 | KV transfer starts after prefill completes, as a pure delay: `input_tokens * KVBytesPerTokenGPU(prefill replica) / bandwidth + latency` | vLLM V1 P/D pulls the KV after prefill finishes; each GPU sends its own shard in parallel, so per-GPU bytes over per-GPU bandwidth is the transfer time | Layer-wise overlap with prefill. The 450 GB/s point in the sweep (AD5) bounds that case |
| AD4 | Default transfer bandwidth 50 GB/s per GPU, latency 1 ms, set by `--kv-transfer-gbps` and `--kv-transfer-latency` | 400 Gb/s per GPU matches a DGX H100 node (one 400 Gb/s ConnectX-7 per GPU). The 1 ms latency is an assumption and the docs must call it one | A single hard-coded value with no sweep |
| AD5 | Sweep bandwidth at 12.5, 50 and 450 GB/s on `conversation-70b` | 12.5 GB/s covers a 100 Gb/s network; 450 GB/s covers NVLink inside one node, which is also an upper bound for overlapped transfer | Reporting one bandwidth only |
| AD6 | Client TTFT is the time the decode replica receives the KV, so it includes the transfer | In vLLM P/D and llm-d the client streams from the decode server, so the first token reaches the client after the transfer | Recording TTFT at prefill completion, which flatters the baseline |
| AD7 | The `P` replicas with the fastest prefill form the prefill pool, using `sita`'s per-token prefill time (`ppt`). `sita` puts its long pool on the slowest replicas, so the prefill pool is every replica outside the `n - P` slowest, with ties going to the lower index | Reuses `sita`'s measure and sort without changing `sita`, so the two pool baselines differ only in what the pools do | Random or index-based assignment |
| AD8 | Prefill routing: least outstanding prefill work with prefix-hit credit, the same estimator as `sita`. Decode routing: among decode replicas that can accept the request now, the one with the fewest KV tokens in use | Simple, strong and explainable. The prefix credit keeps cache reuse on prefill replicas | Adding a separate tuned cache-affinity weight, which adds parameters the tuning grid would have to cover |
| AD9 | "Can accept" means free KV pages for `input + 1` tokens and `running < MaxNumSeqs`. Requests that fit nowhere wait in a FIFO queue in the simulator and retry on every decode finish | `ForceDecoding` skips the waiting queue and silently skips page allocation when memory is full, so the simulator must check first | Calling `ForceDecoding` unconditionally, which would undercount memory |
| AD10 | The full prompt moves to the decode replica, with no prefix reuse on the decode side | Matches vLLM P/D today and keeps the model simple | Mooncake-style partial transfer |
| AD11 | `P` is tuned on the held-out window with the existing `abyss tune` machinery, grid `disagg:1` to `disagg:n-1` | Same tuning budget and protocol as the tuned `sita` baseline, so the comparison is fair | A fixed `P` per preset |

### A1 KV transfer model and flags

**Files:** `internal/cluster/sim.go`, `internal/cluster/sim_test.go`, `cmd/abyss/sim.go`.

1. Add to `cluster.Config`:

   ```go
   Transfer Transfer `json:"kv_transfer,omitempty"`
   ```

   with `Transfer{GBps float64; Latency float64}` and JSON tags `gbps` and `latency_s`, both `omitempty`, so existing result files serialize without the field.
2. Add `func (t Transfer) Time(rep *perf.Replica, tokens int) float64` implementing AD3 with the defaults from AD4 when a field is zero.
3. Add `--kv-transfer-gbps` and `--kv-transfer-latency` to `addFleetFlagsWith` and apply them in `resolve`.
4. Tests: `Time` for Llama 3.1 70B on H100 TP4 with 100,000 tokens at 50 GB/s equals `100000 * 81920 / 50e9 + 0.001` (81,920 bytes per token per GPU: 2 x 80 layers x 2 KV heads per GPU x 128 x 2 bytes); zero tokens gives the latency alone.

**Verify:** `go test ./internal/cluster/`, golden check `PASS`.

### A2 Disaggregated policy and roles

**Files:** new `internal/policy/disagg.go`, `internal/policy/sita.go`, `internal/policy/policy.go`, `internal/engine/engine.go`, tests in `internal/policy/policy_test.go` and `internal/engine/engine_test.go`.

1. In `policy.go`, add:

   ```go
   type Disaggregated interface {
       Prefill(f *Fleet, i int) bool
       RouteDecode(f *Fleet, r *Request) (int, bool)
   }
   ```

2. In `sita.go`, extract the per-token prefill time into `prefillTimes(f *Fleet) []float64` and the pool ordering in `ensure` into `slowestPrefill(ppt []float64, k int) []bool`, and call both from `sita`. `disagg` takes the complement of the `n - P` slowest. The golden check proves `sita` didn't change.
3. In `engine.go`, add `func (e *Engine) CanAccept(tokens int) bool` implementing the check from AD9.
4. In `disagg.go`, register `disagg` (default `P = max(1, round(n/2))`) and `disagg:P`. `Route` implements AD8 inside the prefill pool. `RouteDecode` implements AD8 inside the decode pool and returns `false` when no replica can accept. Reject `P < 1` and, at first use, `P >= n` with a clear error.
5. Add a label for `disagg` to the policy name map in `web/src/api.ts`.
6. Tests: role assignment on a heterogeneous fleet picks the fastest prefill replicas; `RouteDecode` skips full replicas; `CanAccept` respects pages and `MaxNumSeqs`.

**Verify:** `go test ./...`, golden check `PASS`.

### A3 Two-stage requests in the simulator

**Files:** `internal/cluster/sim.go`, `internal/cluster/sim_test.go`, `internal/metrics` only if a field is missing.

1. In `Run`, detect `policy.Disaggregated` once.
2. In `dispatch`, when the target is a prefill replica, create the engine request with `OutputLen = 1` (AD2) and mark it as a prefill stage.
3. In the replica listener, for a prefill stage:
   - `OnFirstToken`: don't record the client first token and don't call the policy's `FirstToken`.
   - `OnFinish`: remove the request from the prefill backend's `Inflight`, then add a transfer event at `t + cfg.Transfer.Time(...)` to the event loop.
4. When a transfer event fires, call `RouteDecode`. If it returns a replica, create a new engine request with the original output length, call `ForceDecoding(er, 1)`, add it to that backend's `Inflight`, record client `FirstAt` and call the policy's `FirstToken`. If it returns `false`, append to the decode queue (AD9).
5. On every decode-replica finish, retry the decode queue in FIFO order until the head doesn't fit.
6. Count transfer time and decode-queue wait per request so the write-up can split TTFT into prefill, transfer and queue.
7. Tests on a small synthetic workload:
   - Every request finishes exactly once and none is lost in transit.
   - With bandwidth set very high and latency 0, client TTFT equals prefill completion time.
   - Raising latency by 1 s raises every request's TTFT by at least 1 s.
   - Two runs with the same seed give identical records.

**Verify:** `go test ./...`, golden check `PASS`, and a manual run:

```sh
./abyss bench --preset agent-8b --seed-list 1 --scales 1 --timeline=false --policies disagg,sita,abyss --out ../a3.json
```

Paste the attainment of the three policies into the PR body.

### A4 Tuning, run script and UI label

**Files:** `internal/experiment/tune.go`, new `scripts/run-disagg.sh`, `internal/ui/dist/` (rebuilt).

1. In `Tune`, add a `disagg` family whose grid is `disagg:1` to `disagg:n-1`, with `n` the preset's replica count (AD11). Keep the other families unchanged.
2. Write `scripts/run-disagg.sh` following `scripts/run-hybrid.sh`:
   - For each preset: `--seed-list 1,2 --scales 0.75,1`, policies `abyss`, tuned `abyss-pool`, tuned `sita`, `disagg`, tuned `disagg` (read with `python scripts/tuned-choice.py "$preset" disagg`), output `results/disagg/<preset>.json`.
   - Bandwidth sweep on `conversation-70b` at scale 1 with the tuned `disagg`: `--kv-transfer-gbps 12.5`, `50`, `450`, output `results/disagg/transfer-<gbps>.json`.
3. Rebuild the dashboard (`make web`) so the new label ships in `internal/ui/dist/`.
4. Run tuning and the script locally. Don't commit the results (section 7.2). Paste a table of attainment per preset into the PR body.

**Verify:** `go test ./...`, golden check `PASS`, script finishes without errors.

## 10. Track B: Structural model-error test (Rishi)

### 10.1 Background

Abyss's twin and the simulated "real" replicas run the same engine code. The existing robustness runs change only speed (`--bias-mean`, `--hidden-gemm` and similar), which the twin's online scale correction partly absorbs. A real engine also differs in shape: how it schedules a step, its configuration, and kernels that don't follow the roofline model. Track B makes the simulated replicas differ in those ways while the router keeps the original model, and measures the loss.

### 10.2 Architecture

```text
cluster.Run
  ├─ Backend.Rep, Backend.EngineCfg      (what the router believes, unchanged)
  └─ ground-truth engine
        ├─ engine config = preset config + cfg.Truth overrides      (B1, B2)
        └─ perf.Replica  = modeled replica + cfg.Truth.Kernel shape (B3)
```

### 10.3 Architecture decisions

| ID | Decision | Reason | Rejected alternative |
|---|---|---|---|
| BD1 | All variants live in a new `cluster.Config.Truth` block applied only to the ground-truth engines in `cluster.Run`. `Backend.Rep` and `Backend.EngineCfg` stay as modeled | Same pattern as the existing hidden-speed flags (`rp.Scaled` on `truth` only), so the router never sees the change | Changing the preset's engine config, which the twin reads too and which would test nothing |
| BD2 | New fields on `engine.Config` and `perf.Replica` default to the current behavior and serialize with `omitempty` | Existing result files and the golden check stay identical | A new engine type, which duplicates 650 lines |
| BD3 | Configuration mismatch: the ground truth runs `MaxBatchedTokens` 2048 and `MaxNumSeqs` 128 while the router assumes 8192 and 256 | Operators change these flags often and a central router may not see it | None |
| BD4 | Scheduler variant `no-mix`: a step is prefill-only whenever a prompt is waiting or prefilling, and decode-only otherwise | This is how vLLM scheduled before chunked prefill and how SGLang runs separate prefill batches. It changes the interference pattern itself, which is the quantity Abyss prices | Swap-based preemption, which needs a host transfer model the engine lacks |
| BD5 | Kernel variant `additive`: step time is compute time plus memory time instead of their maximum | Models no overlap between compute and memory traffic, a structural departure from the roofline in `perf.StepTime` | Changing efficiency constants, which the speed-error rows already cover |
| BD6 | Kernel variant `graph-pad`: decode-only steps pad the token count up to the next captured batch size (1, 2, 4, then multiples of 8 up to 512) | vLLM runs decode-only batches through CUDA graphs captured at fixed sizes. The list simplifies vLLM's default capture sizes; the docs must say so | None |
| BD7 | No change to the twin or to Abyss | The goal is an honest measurement. A fix belongs in a later, separate change | Tuning the twin to the variants, which would overfit |
| BD8 | Use the robustness protocol: `conversation-70b`, `--seeds 3 --scales 0.75,1`, same policy list as `scripts/run-robustness.sh` | Numbers sit next to the existing speed-error rows and compare directly | A new protocol |

### B1 Ground-truth engine overrides

**Files:** `internal/cluster/sim.go`, `internal/cluster/sim_test.go`, `cmd/abyss/sim.go`.

1. Add `Truth TruthConfig \`json:"truth,omitempty"\`` to `cluster.Config` with `MaxBatchedTokens`, `MaxNumSeqs`, `Sched` and `Kernel` fields, all `omitempty`.
2. In `Run`, build a copy of `ecfgs[i]` with non-zero overrides applied and pass it to `engine.New` for the ground truth only. `Backend.EngineCfg` keeps `ecfgs[i]`.
3. Add flags `--truth-max-batched-tokens`, `--truth-max-num-seqs`, `--truth-sched` and `--truth-kernel`. `Sched` and `Kernel` flags exist from B1 but reject any value other than empty until B2 and B3 land.
4. Tests: with overrides set, the ground-truth engine has the new values and `Backend.EngineCfg` has the old ones.

**Verify:** `go test ./...`, golden check `PASS`.

### B2 Non-mixing scheduler variant

**Files:** `internal/engine/engine.go`, `internal/engine/engine_test.go`, `internal/cluster/sim.go`.

1. Add `Sched string \`json:"sched,omitempty"\`` to `engine.Config`. Empty means the current scheduler.
2. In `startStep`, when `Sched == "no-mix"`: if any running request is prefilling or any waiting request can be admitted, skip decode slots for this step; otherwise run decodes only. Budget, chunking, admission order and preemption stay as they are.
3. Wire `--truth-sched no-mix` through `TruthConfig`.
4. Tests: with `no-mix`, no step contains both a decode slot and a prefill slot; with the default, a step with a waiting prompt and running decodes still mixes them.

**Verify:** `go test ./...`, golden check `PASS`.

### B3 Kernel-shape variants

**Files:** `internal/perf/latency.go`, `internal/perf/latency_test.go`, `internal/cluster/sim.go`.

1. Add `Shape string` to `perf.Replica`. Empty means the current roofline.
2. In `StepTime`: `additive` returns `tc + tm` in place of `max(tc, tm)` (BD5); `graph-pad` rounds `b.Tokens` up as in BD6 when `b.Tokens == b.Seqs` (decode-only), before computing the time.
3. In `Run`, set `truth.Shape` from `cfg.Truth.Kernel` on a copy, the same way `rp.Scaled` returns a copy.
4. Tests: `additive` is never faster than the roofline; `graph-pad` gives the same time for 9 and 16 decode sequences at the same context; the empty shape gives exactly the old values.

B3 can start in parallel with B2 once B1 is merged.

**Verify:** `go test ./...`, golden check `PASS`.

### B4 Structural run script

**Files:** new `scripts/run-structural.sh`.

1. Follow `scripts/run-robustness.sh` (BD8) and write `results/structural/<name>.json` for:

   | Name | Flags |
   |---|---|
   | `config-mismatch` | `--truth-max-batched-tokens 2048 --truth-max-num-seqs 128` |
   | `no-mix` | `--truth-sched no-mix` |
   | `additive-kernels` | `--truth-kernel additive` |
   | `graph-pad` | `--truth-kernel graph-pad` |
   | `no-mix-additive` | `--truth-sched no-mix --truth-kernel additive` |

2. Run it locally. Don't commit results. In the PR body, list for each variant: attainment of Abyss and the best baseline at both scales, the change against the matched model (`results/robustness/` reference or the main results), and Abyss's median TTFT and TPOT prediction error (`pred_error_p50`, `tpot_pred_error_p50`).

**Verify:** script finishes; numbers in PR body.

## 11. Phase 2: Integration

Phase 2 starts when A4 and B4 are both merged. Steps run one at a time because they all edit `scripts/report.py` and `scripts/build_paper.py`.

### I1 Full results rerun (Rishi)

1. Pull `main`, branch `rerun`.
2. Add `sh scripts/run-disagg.sh` after `run-tuning.sh` and `sh scripts/run-structural.sh` after `run-robustness.sh` in `scripts/reproduce.sh`.
3. Run `sh scripts/reproduce.sh` in the background. On Rishi's machine, set `TMP` and `TEMP` to `D:\tmp` first so nothing lands on C:.
4. Compare the regenerated main results against `main`. Because Phase 1 kept defaults identical, existing files under `results/` should change only in `tuned/` (new `disagg` family) and in wall-clock or decision-time fields. Any other attainment change means a default changed: stop and find it before continuing.
5. Commit results and figures, open the PR.

**Done when:** PR merged. Handoff to Vidhi for I2.

### I2 Disaggregation write-up (Vidhi)

1. In `scripts/report.py`, add `md_disagg(D)` and a summary sentence, following `md_hybrid` and `hybrid_sentence`. Add a section `## Comparison with disaggregated serving` to the generated `docs/evaluation.md` after `## Pricing inside size pools`.
2. Content: the protocol (AD3, AD4, AD6, AD11 in plain words), the per-preset table, the bandwidth sweep table, and the TTFT split into prefill, transfer and decode queue.
3. In `scripts/build_paper.py`, add section `6.10 Comparison with disaggregated serving` with one table, after 6.9. Update the related-work sentence that says Abyss targets the colocated case so it points to 6.10.
4. Regenerate: `python scripts/report.py` and `python scripts/build_paper.py`. Check the PDF renders.
5. Report the result as it comes out. If disaggregation wins on some workloads, say so and say where.

**Done when:** PR merged. Handoff to Rishi for I3.

### I3 Structural write-up, limitations, README (Rishi)

1. In `scripts/report.py`, add the structural rows to `md_robust`, or a sub-table under `## Robustness` if the columns differ.
2. In `scripts/build_paper.py`, extend section 6.5 with a paragraph and table on structural error.
3. Rewrite the limitation "Abyss's twin and the simulated replicas share code, so structural differences ... are not represented" in `docs/evaluation.md`, `README.md` and paper section 8 to state the measured effect and the variants tested. Keep "All headline results come from simulation" as is.
4. Update `docs/theory.md` only if the estimator description changed (it shouldn't).
5. Regenerate README markers, evaluation and paper.

**Done when:** PR merged. Handoff to Vidhi for I4.

### I4 Final check (Vidhi)

1. Fresh clone, `make build`, `go test ./...`, `make web`.
2. Every number in README, `docs/evaluation.md` and the paper traces to a file in `results/`.
3. No em dashes or en dashes in the repo:

   ```sh
   git ls-files -- . ':!results' ':!internal/ui/dist' ':!web/package-lock.json' ':!*.png' ':!*.pdf' | python -c "import sys; [print(f, i, l.strip()) for f in sys.stdin.read().split() for i, l in enumerate(open(f, encoding='utf-8', errors='ignore'), 1) if '—' in l or '–' in l]"
   ```

4. No AI credit in history: `git log --format=%B main | grep -niE "co-authored|claude|generated with"` prints nothing.
5. CI green on `main`.

**Done when:** all checks pass. Handoff to Rishi for I5.

### I5 Wrap-up (Rishi)

1. Mark every row `Merged` or `Done`.
2. Delete `WORKPLAN.md` from `main` before the repository goes public.
3. Update the GPU README only if a new policy should join the GPU run; that run itself stays out of scope.

**Done when:** plan removed from `main`. Final handoff message names no next owner.

## 12. Decision log

Decisions taken before this plan, which both people should keep.

| Decision | Reason |
|---|---|
| Repository history keeps real dates; no backdated commits or invented PR timeline | The project supports an internship application and must be accurate |
| Economist references keep the name Pigou (`pigou1920`, "Pigouvian") | They cite A. C. Pigou, not the old project name |
| All results are simulator-only and say so | No GPU run has happened |
| Report and paper numbers come only from `results/` through `report.py` and `build_paper.py` | Hand-typed numbers drift from the data |
| `docs/theory.md` section 5 matches `internal/policy/abyss.go` and `twin.go` exactly | The theory doc is the reference for the estimator |
| Baselines are tuned on window 1 and evaluated on held-out windows 0 and 2 | A fair comparison needs the same tuning budget for every policy |
| Any change on the Abyss code path requires rerunning all `scripts/run-*.sh` | The simulator is deterministic, so stale results are detectable and must not ship |
| Capacity at 90 or 95% attainment is not reported; the paper states the ceiling | The best policy only reaches 84 to 98% even at 0.25x load |
| Four commits from 2026-11-02 (`4182246`, `ab92c07`, `59ea081`, `458c17c`) keep an accidental `Co-Authored-By` trailer and are a known exception to I4 check 4 (2026-12-08) | Removing it would rewrite every later commit on `main` and force both clones to re-clone; no other commit carries one |

## 13. Reference

### 13.1 Code map

| Path | Role |
|---|---|
| `internal/engine/engine.go` | Step-level vLLM V1 engine: `startStep` schedules a step, `completeStep` finishes it, `ForceDecoding` places a request straight into decode |
| `internal/engine/kv.go` | Paged KV memory and prefix cache; `release` keeps shared blocks in the LRU |
| `internal/perf/latency.go` | Roofline step-time model (`StepTime`), `Scaled` for hidden speed errors |
| `internal/perf/catalog.go` | Hardware and model specifications |
| `internal/cluster/sim.go` | Fleet simulator: builds ground-truth engines, routes, dispatches, records |
| `internal/policy/policy.go` | `Policy` interface, `Fleet`, `Backend`, registry, `name:args` parsing |
| `internal/policy/abyss.go`, `twin.go` | Abyss pricing and its per-replica twin |
| `internal/policy/sita.go` | Size-interval baseline and `least-work` |
| `internal/experiment/experiment.go`, `tune.go` | Presets, sweeps, aggregation, baseline tuning |
| `cmd/abyss/sim.go` | `sim`, `bench`, `trace` commands and fleet flags |
| `scripts/run-*.sh` | Result generators, called by `scripts/reproduce.sh` |
| `scripts/report.py`, `build_paper.py`, `plot.py` | Evaluation doc, README markers, paper, figures |

### 13.2 Commands

| Task | Command |
|---|---|
| Build | `make build` |
| Test | `go test ./...` |
| Format check | `gofmt -l .` |
| Dashboard | `make web` |
| One bench | `./abyss bench --preset <name> --seed-list 1 --scales 1 --timeline=false --policies <list> --out <file>` |
| Tune baselines | `./abyss tune --preset <name> --parallel 3` |
| Full reproduction | `sh scripts/reproduce.sh` |
| Docs and paper | `python scripts/report.py && python scripts/build_paper.py` |
