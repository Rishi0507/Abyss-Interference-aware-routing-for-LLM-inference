# Size-interval diagnosis

Tuned size-interval beats Abyss on toolagent-70b and mixed-hetero (README, evaluation). This report compares the two per request to find out why (WORKPLAN step S1). It changes nothing in `abyss` (D13).

The tables below come from `scripts/size-interval-diagnosis.py`, which runs `abyss sim --records` for `abyss` and the tuned `sita` setting from `results/tuned/` at 0.75x and 1x, three trace windows each. Regenerate them with

```sh
go build -o abyss ./cmd/abyss && python scripts/size-interval-diagnosis.py
```

The runs use windows 0 to 2; `sita` was tuned on window 0, which favors it slightly. The numbers come from an arm64 Mac and differ from the committed results by up to about 1 point (WORKPLAN section 8.2). "TTFT miss" counts requests whose first token came too late or never came; "TPOT miss" counts the remaining misses, which met TTFT and then streamed too slowly.

## Conclusion

The gap is mostly an advantage that fixed pools have by construction, and partly two costs that Abyss prices too low.

**1. Size-interval gives up on every long prompt.** It meets 0.0% to 0.1% of the prompts at or above its cutoff, which are 10.3% of requests on toolagent-70b and 15.1% on mixed-hetero. In exchange its short pool never runs a long prefill. On toolagent-70b at 1x its short replicas have 65% cache hits against 37% to 57% under Abyss, no preemptions, and TPOT misses of 9% against 13% to 15%. The objective counts requests, so the trade pays off: at 1x Abyss misses 426 fewer long prompts per run but 575 more short ones, 149 more misses in all. Section 7 of `docs/theory.md` predicts this. Weighted by prompt tokens, Abyss stays ahead on toolagent-70b.

**2. On toolagent-70b at 0.75x, Abyss undercharges long prefills on replicas with room.** Abyss's attainment is not monotone in load (committed results: 80.8% at 0.5x, 74.0% at 0.75x, 76.6% at 1x). At 0.75x it spreads long prompts over all four replicas: the replica with the most long prompts takes 33% of them, against 45% at 1x, and long prompts are 18% of its requests, against 73% at 1x. Short requests pay in decode speed: 21.4% of 4k to 16k prompts miss TPOT, against 17.8% at 1x and 11.6% under size-interval. With spare capacity the externality term (theory section 5.3) prices a long prefill as cheap, but it still stalls the decodes running beside it.

**3. On mixed-hetero, Abyss gives the fastest replicas to the longest prompts.** At 1x it places 79% of prompts above 32k on the two H100 replicas (87% at 0.75x); size-interval puts them all on one A100 replica. The H100s are also the replicas that 16k to 32k prompts need to meet TTFT. Abyss meets 53.7% of those, size-interval 97.7%, mostly because of TTFT misses (34.4%). This bucket alone accounts for 340 misses per run, more than the whole 300-miss gap at 1x. The externality term charges a placement for the requests already on the replica, not for later arrivals that would need it.

**4. Pricing separates long prompts by itself, but only partly.** This supports S2. On toolagent-70b at 1x, 73% of the requests on the replica with the most long prompts are long, the same pattern as server 8003 in G1. On mixed-hetero the two H100 replicas take 79% to 87% of the long prompts. The separation is never complete, and on toolagent-70b it weakens with spare capacity, where finding 2 shows it matters.

Findings 2 and 3 are inputs for S2 (when pricing separates long prompts) and S4 (`abyss-pool-auto`). Under D13 they do not change `abyss`.

## Tables

### toolagent-70b, 0.75x, `abyss` and tuned `sita:16384,1`, 3 seeds

Attainment and misses by prompt length:

| Prompt tokens | Share | abyss met | abyss TTFT miss | abyss TPOT miss | abyss misses per run | sita:16384,1 met | sita:16384,1 TTFT miss | sita:16384,1 TPOT miss | sita:16384,1 misses per run |
|---|---|---|---|---|---|---|---|---|---|
| <4k | 29.5% | 79.4% | 10.4% | 10.2% | 478 | 89.4% | 7.8% | 2.8% | 246 |
| 4k-16k | 60.2% | 71.0% | 7.6% | 21.4% | 1375 | 86.6% | 1.8% | 11.6% | 633 |
| 16k-32k | 7.3% | 79.8% | 15.4% | 4.7% | 115 | 0.1% | 99.8% | 0.2% | 572 |
| 32k-64k | 2.2% | 65.2% | 29.1% | 5.6% | 60 | 0.0% | 99.2% | 0.8% | 172 |
| >64k | 0.9% | 48.3% | 46.0% | 5.7% | 36 | 0.0% | 98.6% | 1.4% | 70 |

Separation of long prompts (at or above the 16k cutoff), mean over seeds:

| Policy | Long prompts on the replica taking most of them | Short prompts on that replica | Long-prompt share of that replica's requests |
|---|---|---|---|
| abyss | 33% | 18% | 18% |
| sita:16384,1 | 100% | 0% | 100% |

Per replica, `abyss`:

| Replica | Requests | Long prompts (>= 16k) | Median prompt | Cache hit | Short met | Short TPOT miss | Long met | Busy | Preemptions per run |
|---|---|---|---|---|---|---|---|---|---|
| 0 H100 SXM x4 | 27.8% | 21.7% | 6206 | 52.2% | 75.2% | 16.4% | 80.2% | 101% | 7 |
| 1 H100 SXM x4 | 26.0% | 25.1% | 6337 | 48.0% | 73.3% | 18.2% | 77.3% | 101% | 13 |
| 2 H100 SXM x4 | 23.6% | 25.4% | 6380 | 43.5% | 74.2% | 17.7% | 71.2% | 101% | 14 |
| 3 H100 SXM x4 | 22.6% | 27.7% | 6514 | 40.6% | 71.9% | 18.8% | 68.8% | 101% | 23 |

Per replica, `sita:16384,1`:

| Replica | Requests | Long prompts (>= 16k) | Median prompt | Cache hit | Short met | Short TPOT miss | Long met | Busy | Preemptions per run |
|---|---|---|---|---|---|---|---|---|---|
| 0 H100 SXM x4 | 29.9% | 0.0% | 6182 | 65.6% | 87.0% | 8.7% | - | 99% | 0 |
| 1 H100 SXM x4 | 30.0% | 0.0% | 6175 | 65.9% | 88.4% | 8.3% | - | 99% | 0 |
| 2 H100 SXM x4 | 29.8% | 0.0% | 6177 | 65.1% | 87.2% | 9.1% | 100.0% | 99% | 0 |
| 3 H100 SXM x4 | 10.3% | 100.0% | 25528 | 6.6% | - | - | 0.0% | 103% | 203 |

### toolagent-70b, 1x, `abyss` and tuned `sita:16384,1`, 3 seeds

Attainment and misses by prompt length:

| Prompt tokens | Share | abyss met | abyss TTFT miss | abyss TPOT miss | abyss misses per run | sita:16384,1 met | sita:16384,1 TTFT miss | sita:16384,1 TPOT miss | sita:16384,1 misses per run |
|---|---|---|---|---|---|---|---|---|---|
| <4k | 29.5% | 85.2% | 7.9% | 6.9% | 342 | 88.9% | 8.4% | 2.7% | 257 |
| 4k-16k | 60.2% | 76.1% | 6.1% | 17.8% | 1133 | 86.4% | 1.8% | 11.7% | 643 |
| 16k-32k | 7.3% | 67.8% | 30.8% | 1.5% | 184 | 0.1% | 99.8% | 0.1% | 572 |
| 32k-64k | 2.2% | 21.6% | 77.9% | 0.6% | 135 | 0.0% | 99.4% | 0.6% | 172 |
| >64k | 0.9% | 1.4% | 96.7% | 1.9% | 69 | 0.0% | 100.0% | 0.0% | 70 |

Separation of long prompts (at or above the 16k cutoff), mean over seeds:

| Policy | Long prompts on the replica taking most of them | Short prompts on that replica | Long-prompt share of that replica's requests |
|---|---|---|---|
| abyss | 45% | 2% | 73% |
| sita:16384,1 | 100% | 0% | 100% |

Per replica, `abyss`:

| Replica | Requests | Long prompts (>= 16k) | Median prompt | Cache hit | Short met | Short TPOT miss | Long met | Busy | Preemptions per run |
|---|---|---|---|---|---|---|---|---|---|
| 0 H100 SXM x4 | 23.3% | 27.3% | 6374 | 42.8% | 78.8% | 13.8% | 40.9% | 102% | 42 |
| 1 H100 SXM x4 | 31.9% | 18.6% | 6195 | 56.7% | 79.2% | 14.8% | 93.6% | 102% | 1 |
| 2 H100 SXM x4 | 24.4% | 24.5% | 6294 | 45.0% | 80.6% | 13.4% | 40.3% | 102% | 35 |
| 3 H100 SXM x4 | 20.5% | 29.6% | 6647 | 37.4% | 77.2% | 14.9% | 46.8% | 101% | 45 |

Per replica, `sita:16384,1`:

| Replica | Requests | Long prompts (>= 16k) | Median prompt | Cache hit | Short met | Short TPOT miss | Long met | Busy | Preemptions per run |
|---|---|---|---|---|---|---|---|---|---|
| 0 H100 SXM x4 | 29.9% | 0.0% | 6178 | 64.9% | 86.3% | 9.0% | 100.0% | 101% | 0 |
| 1 H100 SXM x4 | 29.9% | 0.0% | 6177 | 65.9% | 88.0% | 8.7% | - | 100% | 0 |
| 2 H100 SXM x4 | 29.9% | 0.0% | 6179 | 65.6% | 87.4% | 8.5% | - | 101% | 0 |
| 3 H100 SXM x4 | 10.3% | 100.0% | 25528 | 5.5% | - | - | 0.0% | 104% | 122 |

### mixed-hetero, 0.75x, `abyss` and tuned `sita:32768,1`, 3 seeds

Attainment and misses by prompt length:

| Prompt tokens | Share | abyss met | abyss TTFT miss | abyss TPOT miss | abyss misses per run | sita:32768,1 met | sita:32768,1 TTFT miss | sita:32768,1 TPOT miss | sita:32768,1 misses per run |
|---|---|---|---|---|---|---|---|---|---|
| <4k | 51.6% | 97.9% | 0.4% | 1.7% | 69 | 99.9% | 0.0% | 0.1% | 3 |
| 4k-16k | 21.2% | 92.4% | 1.9% | 5.7% | 104 | 99.8% | 0.1% | 0.1% | 3 |
| 16k-32k | 12.0% | 58.4% | 31.9% | 9.7% | 321 | 99.6% | 0.1% | 0.3% | 3 |
| 32k-64k | 12.8% | 26.4% | 70.4% | 3.2% | 606 | 0.1% | 99.9% | 0.0% | 822 |
| >64k | 2.3% | 9.6% | 88.4% | 2.0% | 136 | 0.0% | 100.0% | 0.0% | 150 |

Separation of long prompts (at or above the 32k cutoff), mean over seeds:

| Policy | Long prompts on the replica taking most of them | Short prompts on that replica | Long-prompt share of that replica's requests |
|---|---|---|---|
| abyss | 49% | 9% | 48% |
| sita:32768,1 | 100% | 0% | 100% |

Per replica, `abyss`:

| Replica | Requests | Long prompts (>= 32k) | Median prompt | Cache hit | Short met | Short TPOT miss | Long met | Busy | Preemptions per run |
|---|---|---|---|---|---|---|---|---|---|
| 0 H100 SXM x2 | 13.5% | 42.5% | 31269 | 45.4% | 72.2% | 3.8% | 17.0% | 103% | 72 |
| 1 H100 SXM x2 | 15.1% | 44.2% | 29427 | 43.0% | 73.3% | 1.5% | 19.9% | 102% | 76 |
| 2 A100 SXM 80GB x2 | 21.9% | 2.7% | 2872 | 74.4% | 95.7% | 3.6% | 43.6% | 96% | 0 |
| 3 A100 SXM 80GB x2 | 19.1% | 4.2% | 2485 | 52.8% | 95.5% | 2.6% | 16.4% | 92% | 0 |
| 4 L40S x4 | 14.2% | 3.5% | 4258 | 77.6% | 92.9% | 6.6% | 92.2% | 95% | 0 |
| 5 L40S x4 | 16.2% | 2.9% | 3970 | 72.3% | 95.4% | 4.3% | 93.0% | 95% | 0 |

Per replica, `sita:32768,1`:

| Replica | Requests | Long prompts (>= 32k) | Median prompt | Cache hit | Short met | Short TPOT miss | Long met | Busy | Preemptions per run |
|---|---|---|---|---|---|---|---|---|---|
| 0 H100 SXM x2 | 30.0% | 0.0% | 4025 | 73.5% | 99.8% | 0.2% | - | 101% | 0 |
| 1 H100 SXM x2 | 30.8% | 0.0% | 4028 | 74.3% | 99.9% | 0.1% | - | 101% | 0 |
| 2 A100 SXM 80GB x2 | 5.0% | 0.0% | 1827 | 88.6% | 99.9% | 0.1% | - | 79% | 0 |
| 3 A100 SXM 80GB x2 | 15.1% | 100.0% | 46739 | 1.5% | - | - | 0.1% | 95% | 0 |
| 4 L40S x4 | 9.8% | 0.0% | 2335 | 79.5% | 99.7% | 0.0% | - | 98% | 0 |
| 5 L40S x4 | 9.3% | 0.0% | 2618 | 79.0% | 99.8% | 0.1% | - | 95% | 0 |

### mixed-hetero, 1x, `abyss` and tuned `sita:32768,1`, 3 seeds

Attainment and misses by prompt length:

| Prompt tokens | Share | abyss met | abyss TTFT miss | abyss TPOT miss | abyss misses per run | sita:32768,1 met | sita:32768,1 TTFT miss | sita:32768,1 TPOT miss | sita:32768,1 misses per run |
|---|---|---|---|---|---|---|---|---|---|
| <4k | 51.6% | 97.2% | 0.4% | 2.5% | 94 | 98.9% | 0.1% | 1.0% | 38 |
| 4k-16k | 21.2% | 89.3% | 3.4% | 7.3% | 145 | 98.2% | 0.3% | 1.4% | 24 |
| 16k-32k | 12.0% | 53.7% | 34.4% | 11.9% | 358 | 97.7% | 0.5% | 1.8% | 18 |
| 32k-64k | 12.8% | 25.3% | 68.6% | 6.2% | 615 | 0.0% | 99.9% | 0.0% | 823 |
| >64k | 2.3% | 6.2% | 90.2% | 3.6% | 141 | 0.0% | 100.0% | 0.0% | 150 |

Separation of long prompts (at or above the 32k cutoff), mean over seeds:

| Policy | Long prompts on the replica taking most of them | Short prompts on that replica | Long-prompt share of that replica's requests |
|---|---|---|---|
| abyss | 47% | 8% | 51% |
| sita:32768,1 | 100% | 0% | 100% |

Per replica, `abyss`:

| Replica | Requests | Long prompts (>= 32k) | Median prompt | Cache hit | Short met | Short TPOT miss | Long met | Busy | Preemptions per run |
|---|---|---|---|---|---|---|---|---|---|
| 0 H100 SXM x2 | 19.9% | 32.2% | 16704 | 56.7% | 85.3% | 4.9% | 43.7% | 104% | 25 |
| 1 H100 SXM x2 | 14.0% | 46.8% | 32960 | 28.3% | 64.1% | 2.2% | 10.5% | 104% | 50 |
| 2 A100 SXM 80GB x2 | 22.4% | 0.0% | 2414 | 66.3% | 98.6% | 1.1% | - | 98% | 0 |
| 3 A100 SXM 80GB x2 | 21.8% | 0.0% | 2473 | 67.0% | 98.1% | 1.5% | - | 95% | 0 |
| 4 L40S x4 | 13.1% | 2.7% | 4009 | 70.1% | 91.5% | 8.1% | 76.9% | 98% | 0 |
| 5 L40S x4 | 8.8% | 18.3% | 19515 | 41.3% | 54.1% | 29.0% | 6.9% | 96% | 4 |

Per replica, `sita:32768,1`:

| Replica | Requests | Long prompts (>= 32k) | Median prompt | Cache hit | Short met | Short TPOT miss | Long met | Busy | Preemptions per run |
|---|---|---|---|---|---|---|---|---|---|
| 0 H100 SXM x2 | 27.3% | 0.0% | 4049 | 73.5% | 98.4% | 1.5% | - | 101% | 0 |
| 1 H100 SXM x2 | 28.6% | 0.0% | 4032 | 72.5% | 98.5% | 1.5% | - | 102% | 0 |
| 2 A100 SXM 80GB x2 | 7.6% | 0.0% | 1962 | 83.7% | 99.1% | 0.1% | - | 91% | 0 |
| 3 A100 SXM 80GB x2 | 15.1% | 100.0% | 46739 | 0.8% | - | - | 0.0% | 97% | 0 |
| 4 L40S x4 | 11.1% | 0.0% | 2653 | 76.4% | 99.1% | 0.5% | - | 101% | 0 |
| 5 L40S x4 | 10.3% | 0.0% | 2824 | 80.5% | 98.0% | 1.3% | - | 99% | 0 |

