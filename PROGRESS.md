# Abyss Progress

Steps in the order they happen, from the Phase 3 plan in [WORKPLAN.md](WORKPLAN.md). Steps with the same order number can run at the same time. Update this file together with the Status table in `WORKPLAN.md` at every handoff.

Updated on 2026-12-15.

| Order | Step | Owner | Depends on | Status | Result |
|---|---|---|---|---|---|
| 1 | G0 GPU run 1 and plan (#41) | Rishi | none | Done | Very good: Abyss leads llm-d predicted latency by 17.8 points at 1× and 68.9 at 2× |
| 2 | C1 Abyss objective fix (#43) | Vidhi | none | Done | Good: the loose-objective drop on agent-8b is fixed |
| 2 | C2 `llm-d-sticky` (#42) | Vidhi | none | Done | Good: follows llm-d's post; scores low with default parameters |
| 3 | GPU prep: `--out` and GPU type detection (#44) | Rishi | none | Done | Good: GPU run 1 data stays untouched |
| 3 | Phase 4b plan (#45) | Rishi | none | Done | Good: size-interval gap planned, `abyss` frozen (D13) |
| 4 | Gateway cache view for `dynamo` and `sita` (#46) | Rishi | none | Done | Very good: Dynamo would have run cache-blind on GPUs (D16) |
| 5 | R1 full results rerun (#47) | Rishi | C1, C2 | Done | Good: Abyss up to 1.5 points higher, 0 unexpected changes |
| 5 | G1 GPU run: Abyss and Dynamo (#48) | Rishi | C1, #46 | Done | Very good: Abyss leads by 13.6 points at 1× and 76.0 at 2×, 0 failed of 7,000 |
| 6 | G2 GPU run: Abyss, tuned size-interval, `llm-d-sticky` (#53) | Vidhi | C1, C2, #46 | Done | Good: Abyss leads `llm-d-sticky` by 2.2 points at 1× and 75.4 at 2×, 0 failed of 10,500. Moderate: near-tie with size-interval at 2× (1.3 points behind; 4.8 behind in the 5-seed simulation) |
| 6 | S1 size-interval diagnosis (#49) | Vidhi | none | Done | Very good: size-interval meets 0.0% to 0.1% of prompts above its cutoff (10% to 15% of requests) to keep its short pool clean; Abyss underprices long prefills with spare capacity and gives the fastest GPUs to the longest prompts on mixed-hetero. Confirmed on Rishi's machine |
| 6 | S3 traffic-shift experiment (#54) | Vidhi | none | Done | Very good (prototype): default `abyss-pool` beats default size-interval in all 6 cases (+2.0 to +3.8) and Abyss in all 6. Bad: size-interval does not break under a shift; its default roughly ties with Abyss, and the conversation-tuned 32k cutoff is also weak on conversation traffic (54.4% at 1×) |
| 6 | S4 self-tuning `abyss-pool` (#50) | Rishi | none | Done | Very good: tuned on its own, `abyss-pool` beats tuned size-interval in 7 of 8 held-out cases (+2.1 to +10.3; -3.1 on mixed-hetero at 1×). Bad: the self-tuning equal-load cutoff falls 3 to 16 points short (D17) |
| 6 | W1 GPU section in report and paper (#55) | Rishi | R1, G1, G2 | Done | Good: all three GPU runs in the README, docs and paper; the simulator was within 4.1 points for Abyss and ranked the policies in the measured order at every load; the abstract names the one loss (tuned size-interval at 2×, 1.3 points) |
| 7 | S2 pricing argument for size separation (#51) | Rishi | S1 | Done | Good: lost long prompts go to the replica whose requests already miss (77% to 96% at 1×), so separation appears with load; objectives and chunk budget move it as derived. A slack-only condition failed (D18) |
| 7 | S5 comparison with PARK (arXiv 2611.34584) (#52) | Rishi | none | Done | Good: PARK prices compute and memory per replica for throughput and does not model interference or latency objectives, so Abyss's per-placement externality stays distinct |
| 7 | S6 formal statements for S2, with proofs (#51) | Rishi | S2 | Done | Good: delay bound under chunked prefill, saturation bound ext ≤ M, and the lost-prompt placement, with proofs; the step model's subadditivity is unit-tested. Reinforcement of the pool stays an informal remark |
| 8 | R2 rerun with more seeds (#56) | Rishi | R1, S3, S4 | Done | Good: paired 95% intervals show ties on conversation (+1.2) and toolagent (-0.8), Abyss ahead on agent-8b (+6.6) and behind on mixed-hetero (-9.3). Figures, README and the #55 wordings fixed after review. Follow-up: `scripts/plot.py` leaves `llm-d-sticky` out of the attainment and tuned figures; adds the `abyss-pool` tuning family; 10 seeds on generated workloads, 3 windows on traces (D20) |
| 9 | W2 baseline and limitation text (#57) | Vidhi | W1, S1 | Done | Good: each baseline has a source and version; the selfish twin, with the same predictor as Abyss, meets 12% to 23% against 71% to 76%. Moderate: the llm-d weighted blend leaves out its LRU scorer, now stated |
| 10 | Checkpoint: POMACS on 2027-01-11 or a later deadline (2026-12-28, D15) | Both | S1 to S4, R2 | Not started | Decision |
| 10 | P1 figure fix and paper rebuild (#59) | Rishi | W2 | In review | Good: the figures now count `llm-d-sticky`; the best production router at 0.75× on the conversation trace reads 64.9%, matching the table, not about 54% |
| 11 | W3 final check and arXiv (2026-12-30) | Vidhi | W2, S2, R2, P1 | Blocked | |
| 12 | G3 and G4 GPU runs with January credit | Rishi, Vidhi | G1, G2 | Optional | |
| 13 | POMACS abstract (2027-01-04) | Rishi | W3 | Not started | |
| 14 | W4 POMACS paper (2027-01-11) | Rishi | W3 | Not started | |

Results are rated very good, good, moderate, bad or very bad against the relevant baseline or expectation.
