# Theory

This note defines the routing problem Abyss addresses, derives the marginal-cost rule it approximates, and states every estimator the implementation uses. The classical results quoted in sections 3 and 7 hold for idealized models that differ from LLM serving in the ways listed in section 4, so they motivate the design without guaranteeing its performance. Bracketed numbers refer to the references at the end; section 8 lists the source of every equation, including those that are modeling choices of this work.

## 1. Problem

A router assigns each arriving request to one of $R$ replicas. Request $j$ arrives at $a_j$ with $I_j$ prompt tokens, receives its first token at $f_j$, finishes at $d_j$ and produces $o_j$ output tokens. Its objectives are a time to first token (TTFT) and a time per output token (TPOT), as in DistServe [10]:

```math
T_j = \beta_0 + \beta_1 \frac{I_j}{1000}, \qquad P_j = P,
```

and it misses if either is violated:

```math
\mathrm{ttft}_j = f_j - a_j, \qquad \mathrm{tpot}_j = \frac{d_j - f_j}{o_j - 1}, \qquad M_j = 1 - \mathbf{1}[\mathrm{ttft}_j \le T_j]\;\mathbf{1}[\mathrm{tpot}_j \le P_j].
```

A request abandoned by its client, or rejected, has $M_j = 1$. With per-request weights $w_j$ (1 by default), the routing policy $\pi$ should solve

```math
\min_{\pi} \; \mathbb{E}\Big[\sum_{j} w_j M_j\Big].
```

Minimizing expected misses is equivalent to maximizing goodput, the rate of requests that meet both objectives [10]. The evaluation reports attainment $A = 1 - \frac{1}{n}\sum_j M_j$ and token-weighted attainment $A_I = \sum_j I_j (1 - M_j) / \sum_j I_j$.

The state $s_r(t)$ of replica $r$ is its running and waiting requests, the progress of each, its KV memory and its prefix cache [12]. Given its inputs, a replica evolves deterministically up to step-time noise.

## 2. Selfish and marginal-cost placement

Write $s_r \oplus q$ for the state of replica $r$ with request $q$ added. The own-cost rule places $q$ where $q$ alone is least likely to miss:

```math
r^{\mathrm{own}}(q) = \arg\min_{r} \; \mathbb{E}\big[M_q \mid s_r \oplus q\big].
```

Prefix-affinity, least-load and predicted-latency routers approximate this rule. The marginal-cost rule adds the change $q$ causes in the expected misses of the requests already on $r$, and the expected cost of the cache entries $q$ evicts. Charging an arrival for the delay it imposes on others is the externality toll of Pigou [1] and Beckmann, McGuire and Winsten [3], applied to queues by Naor [4]:

```math
r^{\mathrm{mc}}(q) = \arg\min_{r} \;
\underbrace{w_q\,\mathbb{E}\big[M_q \mid s_r \oplus q\big]}_{\text{own}}
+ \underbrace{\sum_{j \in s_r} w_j \Big(\mathbb{E}\big[M_j \mid s_r \oplus q\big] - \mathbb{E}\big[M_j \mid s_r\big]\Big)}_{\text{externality}}
+ \underbrace{K_r(q)}_{\text{cache}}.
```

**One-step optimality.** Let $J(s) = \sum_r \sum_{j \in s_r} w_j\,\mathbb{E}[M_j \mid s_r]$ be the expected weighted misses of the requests present. If replicas evolve independently given their inputs, placing $q$ on $r$ changes only the terms of replica $r$, so

```math
J(s \oplus_r q) - J(s) = w_q\,\mathbb{E}\big[M_q \mid s_r \oplus q\big] + \sum_{j \in s_r} w_j \Big(\mathbb{E}\big[M_j \mid s_r \oplus q\big] - \mathbb{E}\big[M_j \mid s_r\big]\Big).
```

Minimizing this increment over $r$ is the marginal-cost rule without $K_r$. It is the one-step lookahead policy for the objective of section 1, and estimating each expectation by simulating the system forward under each candidate action is the rollout approach of Bertsekas, Tsitsiklis and Wu [8] and Bertsekas and Castañon [9]. It is not optimal over a sequence of arrivals; $K_r$ is a first-order correction for the effect of the placement on future requests through the prefix cache.

## 3. Why selfish placement can be much worse

**Pigou's example.** One unit of nonatomic traffic chooses between two parallel links with latencies $\ell_1(x) = 1$ and $\ell_2(x) = x$ [1]. With a share $x$ on the second link, the total cost is

```math
C(x) = (1 - x)\cdot 1 + x \cdot x .
```

At a Wardrop equilibrium no unit of traffic can lower its own latency by switching links [2]. Since $\ell_2(x) \le \ell_1(x)$ for all $x \le 1$, the equilibrium is $x = 1$ with $C(1) = 1$. The optimum solves $C'(x) = 2x - 1 = 0$, giving $x^\star = \tfrac12$ and $C(x^\star) = \tfrac34$. The ratio of the two, the price of anarchy [5], is

```math
\mathrm{PoA} = \frac{C(1)}{C(x^\star)} = \frac{4}{3}.
```

For affine latencies $4/3$ is the worst case over all networks [6]. For polynomial latencies of degree $p$ the worst case is

```math
\mathrm{PoA}_p = \left(1 - \frac{p}{(p+1)^{(p+1)/p}}\right)^{-1} = \Theta\!\left(\frac{p}{\ln p}\right),
```

independent of the network topology [7], and it is unbounded over all continuous latency functions.

**Marginal-cost tolls.** Charging each unit of traffic on link $e$ the toll $\tau_e = x_e\,\ell_e'(x_e)$ makes its perceived cost

```math
\ell_e(x_e) + x_e\,\ell_e'(x_e) = \frac{d}{dx_e}\big(x_e\,\ell_e(x_e)\big),
```

the marginal social cost. The equilibrium conditions under tolls are then the first-order optimality conditions of $\min \sum_e x_e \ell_e(x_e)$, so for convex costs the tolled equilibrium is optimal [3]. In the example the toll on the second link is $x$, the perceived cost is $2x$, and the equilibrium moves to $x = \tfrac12$. The externality term of section 2 is the per-request analogue of $x_e \ell_e'(x_e)$.

**The externality in LLM serving.** With chunked prefill [11] and a step budget of $B$ tokens, a replica decoding $n$ streams that admits an uncached prompt of $I$ tokens spends about $\lceil I / (B - n) \rceil$ steps on it, and every decode stream waits for each of those steps; this prefill-decode interference is the motivation for disaggregated serving [10]. If $t_p$ is the prefill time per token, each stream is delayed by roughly $I\,t_p$ and the aggregate delay is

```math
\Delta_{\mathrm{agg}} \approx n\, I\, t_p ,
```

which the own-cost rule does not see. For Llama 3.1 70B on four H100s, a 60k-token prompt occupies about eight steps of 0.6 s each, so every co-located stream stalls for several seconds.

## 4. What does not carry over

The results of section 3 assume nonatomic users, stationary flows and convex, continuous costs. LLM routing satisfies none of these:

- Requests are atomic, and one long prompt can saturate a replica on its own.
- Load is non-stationary and the state changes at every scheduler step.
- $M_j$ is a step function of latency, so expected misses are neither convex nor continuous in the placement.

Abyss uses the marginal-cost principle as a design rule. Its estimates come from simulation, and its evaluation in [evaluation.md](evaluation.md) is empirical.

## 5. Estimators

Abyss estimates each term of section 2 with two rollouts [8, 9] of a per-replica twin, a copy of the engine model of [design.md](design.md) that the router keeps synchronized with the observed token streams. All quantities below are evaluated at decision time $t$. Unless a reference is given, the estimators in this section are modeling choices of this work.

### 5.1 Miss probability

Predictions are converted to probabilities by assuming that the ratio of actual to predicted latency is lognormal with log-standard deviation $\sigma$, measured online (section 5.7). For a predicted latency $x$ and objective $s$,

```math
\hat P(x;\, s, \sigma) = \Phi\!\left(\frac{\ln x - \ln s}{\sqrt{\sigma^2 + \sigma_0^2}}\right), \qquad \sigma_0 = 0.12 .
```

### 5.2 Own risk

Fork the twin of replica $r$, inject $q$, and step the fork until $q$ emits its first token or the horizon $t + 3T_q + 1$ passes. If the first token is reached at $\hat f_q$, then $\widehat{\mathrm{ttft}} = \hat f_q - t$. Otherwise, with $u_q$ prompt tokens left, fork time $t_H$, nominal prefill time per token $c_p$ and prefill scale $\kappa_p$,

```math
\widehat{\mathrm{ttft}} = (t_H - t) + u_q\, c_p\, \kappa_p .
```

The fork then runs up to $W = 24$ further steps. Let $k \le W$ be the number of steps run and $\bar\tau_W$ their mean duration. A long-run step time uses the decode step model $d(n, \bar c)$ of [design.md](design.md) for $n$ sequences at mean context $\bar c$, the decode scale $\kappa_d$ and the twin's recent prefill duty cycle $\rho$:

```math
\tau_\infty = \frac{\kappa_d\, d(n + 1, \bar c)}{1 - \min(\rho, 0.85)} .
```

With $\hat o_q$ the expected output length, the two are blended by the share of the response the window covers:

```math
\omega = \min\!\left(\frac{k}{\max(\hat o_q - 1, 1)},\, 1\right), \qquad
\widehat{\mathrm{tpot}} = \omega\,\bar\tau_W + (1 - \omega)\,\max\!\big(\tau_\infty,\, \tfrac12 \bar\tau_W\big),
```

with $\widehat{\mathrm{tpot}} = \tau_\infty$ when $k = 0$. Treating the two misses as independent, the own term is

```math
\mathrm{own}_r(q) = w_q \Big[1 - \big(1 - \hat P(\widehat{\mathrm{ttft}};\, T_q, \sigma_T)\big)\big(1 - \hat P(\widehat{\mathrm{tpot}};\, P_q, \sigma_P)\big)\Big].
```

### 5.3 Externality

This term estimates the sum in the marginal-cost rule of section 2. A second fork without $q$ is stepped to $\hat f_q$, the time at which the first fork produced $q$'s first token. Let $k_0$ be its step count and $\ell = (\hat f_q - t)/k_0$ its mean step time. The extra decode cost per step that $q$ adds once it decodes, with $n$ running requests at mean context $\bar c$, is

```math
\Delta d = \kappa_d \max\!\left(0,\; d\!\left(n + 1, \frac{n\bar c + I_q}{n + 1}\right) - d(n, \bar c)\right).
```

For each request $j$ on the replica:

- **No first token yet.** Let $b_j$ and $v_j$ be its first-token times in the forks without and with $q$, with $v_j = \hat f_q + \ell$ if the fork with $q$ has not reached it. Requests whose first token the fork without $q$ has not reached are skipped. If $v_j > b_j$,

```math
\Delta_j = w_j \Big[\hat P(v_j - a_j;\, T_j, \sigma_T) - \hat P(b_j - a_j;\, T_j, \sigma_T)\Big].
```

- **Decoding.** Let $\lambda_j$ be the tokens produced in the fork without $q$ but not in the fork with it, $m_j$ the estimated remaining tokens, $g_j$ the tokens observed so far and $e_j = t - f_j$ the time since its first token. The delay attributed to $q$ and the resulting mean time per token are

```math
\delta_j = \max(0, \lambda_j)\,\ell + \Delta d\,\min(m_j, \hat o_q), \qquad
N_j = \max(g_j - 1 + m_j,\, 1),
```

```math
\bar\tau_j = \frac{e_j + m_j\,\ell}{N_j}, \qquad \bar\tau_j' = \bar\tau_j + \frac{\delta_j}{N_j}, \qquad
\Delta_j = w_j \Big[\hat P(\bar\tau_j';\, P_j, \sigma_P) - \hat P(\bar\tau_j;\, P_j, \sigma_P)\Big].
```

The externality is $\mathrm{ext}_r(q) = \max\big(0, \sum_j \Delta_j\big)$. A request that misses in both forks contributes close to zero, and a request near its deadline contributes close to its weight.

### 5.4 Cache

KV memory is managed in fixed-size pages and full prompt blocks are cached and evicted in LRU order, as in vLLM [12]. With block size $b$ tokens, page size $p$ tokens, $B_q$ prompt blocks of which $h$ are cached on $r$, the pages $q$ needs are

```math
\pi_q = \left\lceil \frac{b\,(B_q - h) + (I_q - b B_q) + \hat o_q}{p} \right\rceil .
```

If $\pi_q$ exceeds the free pages $\phi_r$, the first $k = \lceil (\pi_q - \phi_r) / (b/p) \rceil$ blocks of the twin's LRU list are evicted. Each is valued by its reuse probability times its rebuild cost $c_b \kappa_p$:

```math
K_r(q) = \frac{\eta}{\min(\bar T, T_{\max})} \sum_{i=1}^{k} \hat p(h_i)\; c_b\, \kappa_p, \qquad \eta = 1, \quad T_{\max} = 1.75\ \mathrm{s},
```

where $\bar T$ is a moving average of the TTFT objectives seen, which puts $K_r$ on the same scale as the probabilities. The cap $T_{\max}$ keeps $K_r$ from vanishing when the TTFT objective is loose: rebuilding evicted blocks still stalls decoding, and the TPOT objective does not loosen with it. For a block reused before, with moving-average reuse gap $g_h$ (floor 0.5 s), age $\alpha_h$ since its last use and the twin's measured residency $\theta$ from insertion to eviction,

```math
\hat p(h) = e^{-\alpha_h / 3 g_h}\left(1 - e^{-\theta / g_h}\right).
```

A block seen once uses the fleet-wide first-reuse gap $\bar g_1$ (floor 1 s) and the fraction $\hat\rho_1$ of blocks ever reused: $\hat p(h) = \hat\rho_1\, e^{-\alpha_h / 3\bar g_1}(1 - e^{-\theta/\bar g_1})$.

### 5.5 Price

A small tie-breaker separates replicas whose probabilities are all near zero:

```math
D_r(q) = \frac{\widehat{\mathrm{ttft}}}{T_q} + \frac14\,\frac{\widehat{\mathrm{tpot}}}{P_q} + \sum_{j\ \text{waiting}} \frac{v_j - b_j}{T_j} + \sum_{j\ \text{decoding}} \frac{\delta_j}{4 N_j P_j},
```

```math
\mathrm{price}_r(q) = \mathrm{own}_r(q) + \mathrm{ext}_r(q) + K_r(q) + \epsilon\, D_r(q), \qquad \epsilon = 0.05,
```

and $q$ is dispatched to $\arg\min_r \mathrm{price}_r(q)$.

### 5.6 Output length

Output lengths are unknown at dispatch. Abyss uses the mean residual life $\mathbb{E}[O - g \mid O > g]$ of the output length distribution [14], estimated empirically over the last 4096 completed responses $o_1, \dots, o_m$:

```math
\hat m(g) = \frac{\sum_{i:\, o_i > g} o_i}{\big|\{i : o_i > g\}\big|} - g ,
```

capped at $\texttt{max\_tokens} - g$ and floored at 1, with $\hat o_q = \hat m(0)$. Before 16 completions a prior of 256 tokens is used.

### 5.7 Online calibration

Each twin learns two speed scales and two error spreads from the streams it relays.

**Error spreads.** The spreads are exponentially weighted moving estimates, the same construction TCP uses to track round-trip time and its variation [13]. When a first token or a completion is observed with predicted value $\hat x$ and actual value $x$,

```math
\sigma^2 \leftarrow 0.95\,\sigma^2 + 0.05 \left(\ln \frac{x}{\hat x}\right)^2, \qquad \sigma_{\text{init}} = 0.3 .
```

**Decode scale.** Over a window with at least 64 observed tokens and 16 simulated steps, let $\bar g$ be the observed mean gap per token, $S$ the simulated steps, $\Sigma$ the simulated busy time and $\Pi$ its prefill part. If $\Sigma - \Pi > 0.3\,\Sigma$,

```math
r = \mathrm{clip}\!\left(\frac{\bar g\, S - \Pi}{\Sigma - \Pi},\, \tfrac12,\, 2\right), \qquad
\kappa_d \leftarrow \mathrm{clip}\big(\kappa_d\, r^{0.2},\, 0.33,\, 3\big).
```

**Prefill scale.** When a first token arrives after an observed $y$ seconds from dispatch and the twin's own simulation produced it after $\hat y \ge 0.02$ s,

```math
\kappa_p \leftarrow \mathrm{clip}\!\left(\kappa_p \exp\!\Big(0.025\; \mathrm{clip}\big(\ln \tfrac{y}{\hat y},\, -\tfrac12,\, \tfrac12\big)\Big),\, 0.33,\, 3\right).
```

The comparison uses the twin's own simulation rather than the rollout made at routing time, because the rollout of the chosen replica is biased toward optimism by the selection itself.

**Prefill duty cycle.** Between synchronizations $\Delta t$ apart, with prefill load $L_p$ measured as simulated prefill seconds per second,

```math
\rho \leftarrow (1 - a)\,\rho + a \min(L_p, 1), \qquad a = 1 - e^{-\Delta t / 20}.
```

## 6. A worked example

The test `TestAbyssPricesTheStallOnRunningStreams` in `internal/policy/policy_test.go` builds the following case with Llama 3.1 70B on two replicas of four H100s each.

- Replica 0 holds the first 30 of 60 prompt blocks of an incoming 30,920-token prompt in its prefix cache and is decoding 48 streams with a per-token objective of 24 ms. They currently produce about one token every 21 ms.
- Replica 1 is idle and has nothing cached.

The twin predicts a time to first token of 1.82 s on replica 0 and 2.78 s on replica 1, against an objective of 5.6 s. The own risk is 0.0003 on replica 0 and 0.014 on replica 1, so the own-cost rule selects replica 0. Placing the prompt there prefills its 15,560 uncached tokens in the same steps as the 48 decodes, and the rollouts estimate that 17.5 of the 48 streams are pushed past their objective. The prices are

```math
\mathrm{price}_0 = 17.83, \qquad \mathrm{price}_1 = 0.04,
```

so Abyss selects replica 1. With a 200 ms decode objective the externality on replica 0 falls to zero and the latency tie-breaker decides.

## 7. Relation to size-based assignment

For an M/G/1 queue with arrival rate $\lambda$, service time $S$ and load $\rho = \lambda\,\mathbb{E}[S]$, the Pollaczek-Khinchine formula gives the mean wait [15, 17]

```math
W_q = \frac{\lambda\, \mathbb{E}[S^2]}{2(1 - \rho)} .
```

The wait depends on the second moment of the job size, so a few very large jobs raise the wait of every job. Size-interval task assignment sends jobs above a cutoff $\theta$ to a dedicated pool, which lowers $\mathbb{E}[S^2]$ in the pool that serves short jobs; under high-variability job sizes it can outperform dynamic least-work-remaining assignment [16]. Prompt lengths in the Mooncake conversation trace have a mean of 13,403 and a 99th percentile of 94,764 tokens.

The size-interval baseline in this repository follows [16]. It places the $k$ replicas with the slowest prefill in the long pool $\mathcal{L}$, routes $q$ to $\mathcal{L}$ if $I_q > \theta$ and to its complement otherwise, and inside the pool chooses

```math
r^{\mathrm{SITA}}(q) = \arg\min_{r \in \mathrm{pool}(q)} \; c_r \Big( \sum_{j \in r,\ \text{waiting}} I_j + 64\,\big|\{ j \in r : \text{decoding} \}\big| + \max\big(I_q - b\, h_r(q),\, 1\big) \Big),
```

where $c_r$ is the replica's prefill time per token and $h_r(q)$ its cached blocks of $q$'s prompt. Least work is the same rule without pools. The work estimate inside the brackets is a choice of this work.

The externality term of section 5.3 often produces the same split, because a long prefill next to running decodes is expensive, but it is not tied to a cutoff: when a replica has room, a long prompt costs little there. The cutoff rule is strong near capacity, where giving up on long prompts costs little in request count, and weaker with spare capacity, when there is room for long prompts that it does not use. The evaluation compares the two directly.

### 7.1 When pricing separates long prompts

This section derives when the price of section 5 sends a long prompt away from replicas that serve short ones. Let $q$ have $u$ uncached prompt tokens and let $D_r(u)$ be its prefill time on replica $r$.

**Assumptions.** (A1) The time of a step is monotone and subadditive in its batch: for a batch $X$ and a prefill chunk $c$, $\max(\tau(X), p(c)) \le \tau(X \cup c) \le \tau(X) + p(c)$, where $p(c)$ is the time of a step that runs $c$ alone. The step model of [design.md](design.md) satisfies (A1) with its default and additive kernel shapes: compute time is linear in tokens with a matrix-multiply efficiency that rises with batch size, attention time is additive, the weights are read once per step, and the maximum of two sums is at most the sum of the maxima. `TestAddingAPrefillChunkIsMonotoneAndSubadditive` checks it on four deployments. The graph-padding shape pads decode-only batches and can break the lower bound by the padding. (A2) A request $j$ decodes in every step that carries a chunk of $q$ ("decodes throughout the prefill"). (A3) The router's estimates are those of section 5: $\hat P$ is nondecreasing in its first argument and lies in $[0, 1]$.

Let $q$ be prefilled in chunks $c_1, \dots, c_k$ on $r$, with $X_i$ the batch of step $i$ without $c_i$, and let $D_r(u) = \sum_i p(c_i)$ be the prefill time of $q$ with that chunking.

**Lemma 1 (delay).** Under (A1) and (A2), the delay $q$'s prefill adds to request $j$ satisfies

```math
D_r(u) - \sum_{i=1}^{k} \tau(X_i) \;\le\; \delta_j \;\le\; D_r(u), \qquad k = \left\lceil \frac{u}{B - n} \right\rceil
```

for a budget of $B$ tokens and $n$ decoding requests.

*Proof.* Step $i$ lasts $\tau(X_i \cup c_i)$ instead of $\tau(X_i)$, and $j$ waits for every step. By (A1), $\max(0, p(c_i) - \tau(X_i)) \le \tau(X_i \cup c_i) - \tau(X_i) \le p(c_i)$. Summing over $i$ gives the bounds. $\square$

The gap $\sum_i \tau(X_i)$ is $k$ decode steps, small next to $D_r(u)$ for a long prompt. For Llama 3.1 70B on four H100s with 32 decoding requests, the step model gives a delay of 0.27, 1.24, 2.90 and 7.51 s for prompts of 4k, 16k, 32k and 64k tokens, against prefill times of 0.29, 1.29, 2.99 and 7.68 s on an idle replica. Neither bound depends on $B$ except through $k$.

**Lemma 2 (saturation).** Let $\hat P_j$ be request $j$'s estimated miss probability in the fork without $q$, over the requests that section 5.3 counts, and $M_r = \sum_{j \in r} w_j (1 - \hat P_j)$, the expected weighted number of them that meet their objectives. Under (A3),

```math
0 \;\le\; \mathrm{ext}_r(q) \;\le\; M_r .
```

If, in addition, $\hat P$ approaches 1 as its first argument grows without bound, then $\mathrm{ext}_r(q) \to M_r$ as the delays $v_j - b_j$ and $\delta_j$ grow without bound.

*Proof.* Each $\Delta_j$ of section 5.3 has the form $w_j [\hat P(x'_j) - \hat P(x_j)]$ with $x'_j \ge x_j$: $v_j > b_j$ for a waiting request, and $\bar\tau'_j = \bar\tau_j + \delta_j / N_j \ge \bar\tau_j$ with $\delta_j \ge 0$ for a decoding one. By (A3), $0 \le \Delta_j \le w_j (1 - \hat P(x_j)) = w_j (1 - \hat P_j)$. Summing over $j$ and taking $\max(0, \cdot)$ gives the bounds. As $x'_j$ grows without bound, $\hat P(x'_j) \to 1$, so $\Delta_j \to w_j (1 - \hat P_j)$, and the sum converges to $M_r$. $\square$

With the lognormal $\hat P$ of section 5.1 the limit holds. Lemma 1 links the two lemmas: a prompt whose prefill time $D_r(u)$ exceeds the remaining slack $N_j (P_j - \bar\tau_j)$ of a request pushes that request's estimated miss probability toward 1, so a long enough prompt has $\mathrm{ext}_r(q)$ close to $M_r$.

**Proposition 1 (lost prompt).** Suppose $q$ is lost within $\eta$, meaning $\mathrm{own}_r(q) \ge w_q - \eta$ on every replica, and that its externality saturates within $\xi$, meaning $\mathrm{ext}_r(q) \ge M_r - \xi$ on every replica. Then the replica $r^\ast$ that Abyss chooses satisfies, for every replica $r$,

```math
M_{r^\ast} \;\le\; M_r + \eta + \xi + \big(K_r(q) - K_{r^\ast}(q)\big) + \epsilon \big(D_r(q) - D_{r^\ast}(q)\big).
```

*Proof.* Abyss minimizes $\mathrm{price}_r(q) = \mathrm{own}_r(q) + \mathrm{ext}_r(q) + K_r(q) + \epsilon D_r(q)$. Since $\mathrm{own}_r(q) \le w_q$ by (A3) and $\mathrm{ext}_r(q) \le M_r$ by Lemma 2, $\mathrm{price}_r(q) \le w_q + M_r + K_r(q) + \epsilon D_r(q)$. By the two hypotheses, $\mathrm{price}_{r^\ast}(q) \ge w_q - \eta + M_{r^\ast} - \xi + K_{r^\ast}(q) + \epsilon D_{r^\ast}(q)$. Optimality of $r^\ast$ gives $\mathrm{price}_{r^\ast}(q) \le \mathrm{price}_r(q)$; rearranging gives the claim. $\square$

Up to the cache and tie-break terms, a lost prompt therefore goes to the replica with the fewest requests still meeting their objectives. Without eviction ($K = 0$) and with $\epsilon = 0.05$, that replica's $M$ is within $\eta + \xi$ plus a small tie-break term of the minimum. A prompt that can still meet its objective has own terms that differ across replicas by up to $w_q$. When the $M_r$ are close, as on a homogeneous fleet where no replica has given up its requests, Proposition 1 does not apply, and the own and cache terms decide.

**Remark (reinforcement).** Placing a lost prompt on $r^\ast$ delays each of its requests by at least $D_{r^\ast}(u) - \sum_i \tau(X_i)$ (Lemma 1), which raises their miss probabilities and lowers $M_{r^\ast}$. The next lost prompt then meets the hypotheses of Proposition 1 with $r^\ast$ still the replica with the fewest requests at stake, unless its requests finish first. This is an argument about one decision at a time, not a proof that the pool persists. The pool of long prompts that forms is the set of replicas whose requests are already missing their objectives.

**Consequences.** On the 70B presets an idle replica prefills even a 98k prompt within its TTFT objective ($D/T$ is 0.37 at 16k, 0.51 at 32k and 0.89 at 98k), so long prompts become lost only through queueing. The model predicts that:

- separation appears with load as a threshold, not gradually with prompt length;
- tighter objectives raise separation at a fixed load and looser ones lower it;
- the chunk budget matters little, because the delay does not depend on it.

Size-interval assignment isolates long prompts before any replica is lost. Abyss isolates them only after a replica is lost, and below that point every replica pays the delay $D_r(u)$. The externality term charges only the requests present at dispatch. It does not charge the short requests that arrive at $A$ during the prefill, about $\lambda_A D_A(u)$ of them for an arrival rate $\lambda_A$, and those are the requests a fixed pool protects. Running Abyss's pricing inside size pools recovers them (section 6.7 of the paper).

**Check against the simulator.** `scripts/size-separation.py` runs `abyss` on the two homogeneous 70B presets, 3 trace windows per setting, and regenerates the tables below. "Top replica" is the replica that receives the most prompts of at least 32k tokens. At 0.25x few long prompts arrive, so their share on the top replica is high by chance.

Separation appears between 0.75x and 1x on both traces:

| Workload | Load | Abyss met | Prompts >= 32k on the top replica | Their share of its requests |
|---|---|---|---|---|
| toolagent-70b | 0.25x | 84.3% | 52% | 9% |
| toolagent-70b | 0.5x | 80.8% | 35% | 5% |
| toolagent-70b | 0.75x | 74.0% | 37% | 6% |
| toolagent-70b | 1x | 76.6% | 83% | 40% |
| toolagent-70b | 1.25x | 77.5% | 89% | 36% |
| conversation-70b | 0.25x | 90.7% | 52% | 17% |
| conversation-70b | 0.5x | 86.5% | 39% | 12% |
| conversation-70b | 0.75x | 76.8% | 46% | 18% |
| conversation-70b | 1x | 76.3% | 81% | 44% |
| conversation-70b | 1.25x | 75.4% | 91% | 39% |

At each dispatch, the most-lost replica is the one with the most in-flight requests that have already missed their TTFT objective (ties shared). Lost prompts go there; winnable ones go there about as often as chance (25%), and short ones avoid it:

| Workload | Load | Prompt tokens | Abyss met | On the most-lost replica |
|---|---|---|---|---|
| toolagent-70b | 0.75x | <16k | 74% | 16% |
| toolagent-70b | 0.75x | 16k-32k | 78% | 27% |
| toolagent-70b | 0.75x | 32k-64k | 65% | 31% |
| toolagent-70b | 0.75x | >=64k | 47% | 37% |
| toolagent-70b | 1x | <16k | 79% | 2% |
| toolagent-70b | 1x | 16k-32k | 67% | 28% |
| toolagent-70b | 1x | 32k-64k | 21% | 77% |
| toolagent-70b | 1x | >=64k | 2% | 96% |
| conversation-70b | 0.75x | <16k | 78% | 16% |
| conversation-70b | 0.75x | 16k-32k | 80% | 20% |
| conversation-70b | 0.75x | 32k-64k | 61% | 36% |
| conversation-70b | 0.75x | >=64k | 32% | 45% |
| conversation-70b | 1x | <16k | 82% | 5% |
| conversation-70b | 1x | 16k-32k | 74% | 21% |
| conversation-70b | 1x | 32k-64k | 24% | 74% |
| conversation-70b | 1x | >=64k | 2% | 94% |

Tightening either objective raises separation and loosening lowers it, on both traces. A chunk budget of 16,384 tokens leaves separation within 2 points of the default 8,192; a budget of 2,048 lowers it by 10 to 17 points:

| Setting | toolagent-70b met | toolagent-70b prompts >= 32k on the top replica | conversation-70b met | conversation-70b prompts >= 32k on the top replica |
|---|---|---|---|---|
| 0.75x | 74.0% | 37% | 76.8% | 46% |
| 0.75x, TPOT objective 0.05 s | 72.0% | 54% | 76.6% | 68% |
| 0.75x, TPOT objective 0.2 s | 80.0% | 34% | 81.0% | 32% |
| 0.75x, TTFT objective x0.5 | 65.8% | 65% | 52.8% | 52% |
| 1x | 76.6% | 83% | 76.3% | 81% |
| 1x, TTFT objective x2 | 78.5% | 78% | 83.2% | 72% |
| 1x, 2048 tokens per step | 64.2% | 73% | 75.4% | 64% |
| 1x, 16384 tokens per step | 84.0% | 81% | 76.7% | 80% |

The slack of present requests alone does not predict the threshold. A 32k prefill would push 3.0 short decoding requests past their TPOT objective on a toolagent-70b replica at 0.75x, where Abyss does not separate, and 1.1 on a conversation-70b replica at 1x, where it does. Without a lost replica, that delay falls on every replica alike and does not favor any of them.

The numbers come from the machine that produced the committed results.

## 8. Sources of the equations

| Equation | Section | Source |
|---|---|---|
| TTFT and TPOT objectives, attainment, goodput | 1 | DistServe [10] |
| Marginal-cost (externality) placement rule | 2 | Pigou [1], Beckmann et al. [3], Naor [4] |
| One-step lookahead and rollout estimation | 2, 5 | Bertsekas et al. [8, 9] |
| Pigou's two-link example, Wardrop equilibrium | 3 | Pigou [1], Wardrop [2] |
| Price of anarchy, $4/3$ bound, polynomial bound | 3 | Koutsoupias and Papadimitriou [5], Roughgarden and Tardos [6], Roughgarden [7] |
| Marginal-cost tolls $x\,\ell'(x)$ | 3 | Beckmann et al. [3] |
| Chunked-prefill stall $\Delta_{\mathrm{agg}}$ | 3 | Derived here from the scheduling of Sarathi-Serve [11] |
| Lognormal miss probability $\hat P$ | 5.1 | Modeling choice of this work |
| TTFT horizon, TPOT blend, independence of the two misses | 5.2 | Modeling choices of this work |
| Externality estimator $\Delta_j$, $\delta_j$, $\Delta d$ | 5.3 | This work, instantiating the rule of section 2 |
| Page accounting and LRU eviction | 5.4 | vLLM and PagedAttention [12] |
| Reuse probability $\hat p(h)$ | 5.4 | Modeling choice of this work |
| Tie-breaker $D_r$ and weight $\epsilon$ | 5.5 | Modeling choice of this work |
| Mean residual life $\hat m(g)$ | 5.6 | Guess and Proschan [14] |
| Moving estimate of the error spread | 5.7 | Jacobson [13] |
| Decode and prefill scale updates, duty cycle | 5.7 | Modeling choices of this work |
| Pollaczek-Khinchine mean wait | 7 | Kleinrock [15], Harchol-Balter [17] |
| Size-interval task assignment | 7 | Harchol-Balter, Crovella and Murta [16] |

## References

1. A. C. Pigou. *The Economics of Welfare*. Macmillan, 1920.
2. J. G. Wardrop. Some Theoretical Aspects of Road Traffic Research. *Proceedings of the Institution of Civil Engineers*, Part II, 1(3):325-378, 1952.
3. M. Beckmann, C. B. McGuire, C. B. Winsten. *Studies in the Economics of Transportation*. Yale University Press, 1956.
4. P. Naor. The Regulation of Queue Size by Levying Tolls. *Econometrica* 37(1):15-24, 1969.
5. E. Koutsoupias, C. Papadimitriou. Worst-case Equilibria. *STACS 1999*, LNCS 1563, 404-413, 1999.
6. T. Roughgarden, É. Tardos. How Bad is Selfish Routing? *Journal of the ACM* 49(2), 2002.
7. T. Roughgarden. The Price of Anarchy is Independent of the Network Topology. *Journal of Computer and System Sciences* 67(2), 2003.
8. D. P. Bertsekas, J. N. Tsitsiklis, C. Wu. Rollout Algorithms for Combinatorial Optimization. *Journal of Heuristics* 3(3):245-262, 1997.
9. D. P. Bertsekas, D. A. Castañon. Rollout Algorithms for Stochastic Scheduling Problems. *Journal of Heuristics* 5(1):89-108, 1999.
10. Y. Zhong et al. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. *OSDI 2024*.
11. A. Agrawal et al. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. *OSDI 2024*.
12. W. Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. *SOSP 2023*.
13. V. Jacobson. Congestion Avoidance and Control. *SIGCOMM 1988*.
14. F. Guess, F. Proschan. Mean Residual Life: Theory and Applications. In *Handbook of Statistics*, vol. 7, North-Holland, 215-224, 1988.
15. L. Kleinrock. *Queueing Systems, Volume 1: Theory*. Wiley, 1975.
16. M. Harchol-Balter, M. E. Crovella, C. D. Murta. On Choosing a Task Assignment Policy for a Distributed Server System. *Journal of Parallel and Distributed Computing* 59(2), 1999.
17. M. Harchol-Balter. *Performance Modeling and Design of Computer Systems: Queueing Theory in Action*. Cambridge University Press, 2013.
