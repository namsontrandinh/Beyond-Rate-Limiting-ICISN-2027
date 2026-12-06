# Supplementary Material

**Beyond Rate Limiting: Fixed and Learned Controls for Escaping Metastable Failures**

This document accompanies the paper and is not part of it. It contains details that were left out of the paper for space. Section numbers in brackets (e.g., [Sect. 3]) refer to the paper.

> Numbers marked **TODO** are to be filled from the final experiment summaries before the repository is made public.

**Names used in the paper and in this document.** The paper names scenarios and controllers by what they are. The code, logs and some tables here use short IDs. The mapping is:

| Paper name | ID | | Paper name | ID |
|---|---|---|---|---|
| `Spike` | S1 | | `NoControl` | B0 |
| `Long` | S2 | | `RateOnly` | B1 |
| `Slow` | S3 | | `AIMD` | B2 |
| `Retry` | S4 | | `DropOrig` | B3 |
| `Burst` | S6 | | `BestFixed` | B4 |
| `NoRetry` | S7 | | `Oracle` | B5 |
| `Unseen` (test only) | S5 | | `CQL-Rate` | B6 |
| | | | `BC` (behavior cloning) | B7 |
| | | | `TwoPhase` (reference) | — |

Section numbers of this document (S1–S11 below) are unrelated to the scenario IDs.

---

## S1. Model details [Sect. 3]

**Responses to failed attempts.** A rejected attempt is answered immediately. A dropped attempt is not answered, so the client only observes the failure when its timeout $d$ expires, and then sends its retry after the backoff. For $\theta \ge d$ this choice has no effect, because the client has already timed out when the attempt is dropped. For $\theta < d$ (we use $\theta = d/2$), an immediate response would make retries arrive earlier. We did not evaluate that variant.

**Why $\theta$ applies to the whole queue.** If $\theta$ were only checked when an attempt is taken from the queue, then under LIFO old attempts at the tail of the queue might never be taken and therefore never dropped.

**Remarks on the metastable label (Definition 5).**
- The label also applies when a controller rejects so many requests that most original requests fail. For the clients this is the same harm as a degraded service, so we do not separate the two cases.
- A service that is slowly draining a backlog while serving only expired requests is labeled metastable during that time. We separate such a slow recovery from a persistent failure by checking whether $\mathrm{meta} = 0$ at the end of the episode ("escaped").
- $\mathrm{meta}$ is evaluated on a grid of step $\delta$, so a time to escape can be overestimated by up to $\delta$.

**$G$ and $M$.** $G$ and $M$ are related but not equivalent: a policy can keep $M$ low and still lose goodput by rejecting more than necessary outside degraded periods. We set $\varepsilon = 1$ in Problem (2) and report $M$.

**Reward and goodput.** A retry is sent only after the previous attempt has failed, so each request has at most one useful attempt. The sum of per-step rewards $\mathrm{gp}([t_n, t_{n+1}))/\mu_0$ over an episode, divided by $T$, therefore equals $G/\mu_0$ up to requests at the boundaries of the episode (already in the system at time 0, or completing after $T$).

**Assumptions in full.** All requests are of the same type; client parameters $(d, K, b)$ are constant within a scenario; the server knows $d$ and can read the attempt index (e.g., from a request header); $\mu_0$ is known and is used only to label states and to scale the rate limit; the logged data covers the controls the learned policy selects in common situations.

---

## S2. Observations, actions and reward [Sect. 4]

All features are computed from the log $L_{\le t_n}$ only; the internal state $\xi$ is never used.

| # | Quantity over the last step $[t_{n-1}, t_n)$ | Normalization |
|---|---|---|
| 1 | Arrival rate of original attempts ($k = 0$) | $/\mu_0$ |
| 2 | Arrival rate of all attempts | $/\mu_0$ |
| 3 | Share of retries among arrivals | — |
| 4 | Reject rate | $/\mu_0$ |
| 5 | Drop rate | $/\mu_0$ |
| 6 | Completion rate | $/\mu_0$ |
| 7 | Goodput $\mathrm{gp}$ | $/\mu_0$ |
| 8 | Queue length $\lvert H_{t_n} \rvert$ | $/\mu_0$ |
| 9 | Age of the oldest queued attempt | $/d$ |
| 10 | Attempts in service $\lvert B_{t_n} \rvert$ | $/m$ |
| 11 | Median response time of completed attempts | $/d$ |
| 12 | p95 response time | $/d$ |
| 13 | Median processing time (start → complete) | $/\bar S^{\circ}$ |

- Each of the 13 quantities is also given as exponential moving averages with half-lives of 3 s and 15 s (39 features), because controls take effect with a delay.
- The current control is one-hot encoded: 6 rate limits + 3 values of $\theta$ + 3 orders (12 features).
- A flag marks steps without completions (features 11–13 then repeat the previous values).
- Total: 52 features, standardized with the mean and standard deviation of the training data.
- $\bar S^{\circ}$ is the median processing time of a healthy service at $\rho_0$: 0.106 s in the simulator, 100.4 ms on the JVM.
- Actions: $\lambda \in \{0.3, 0.5, 0.7, 0.9, 1.1\}\,\mu_0 \cup \{\infty\}$, $\theta \in \{\infty, d, d/2\}$, $p \in \{\mathrm{FIFO}, \mathrm{ORIG}, \mathrm{LIFO}\}$; $\Delta T = 1$ s. When $\lambda$ changes, the token bucket keeps its current tokens.
- Discount $\gamma = 0.99$. The end of an episode is a time limit (truncation), not a terminal state.

---

## S3. Data collection [Sect. 4]

- **Behavior controllers (17):** variants of B1 (fixed $\lambda$ only), B2 (three AIMD parameter sets), B3, B4, the settings $\lambda = 0.3\,\mu_0$, $\lambda = 0.5\,\mu_0$ and $(0.7\,\mu_0, d/2, \mathrm{LIFO})$, and three "random-hold" controllers that hold a uniformly random action for 5–10, 10–20 or 20–40 s.
- **Exploration:** at each step, with probability 0.2 a uniformly random action; in addition, neighbor noise (change of one control coordinate) with $\varepsilon \in \{0.1, 0.2\}$.
- **Protocols:** every controller is run under both protocols. Under protocol E, the steps before $t_{\mathrm{on}}$ use B0 without noise and are kept in the dataset with action B0.
- **Size:** 3,264 episodes, 975,936 transitions (before additional random-hold episodes: **TODO** final count).
- **Metastable transitions:** 6.3% overall (protocol E 8.4%, protocol P 4.3%; 5.7–8.9% in S1–S6, 1.3% in S7). All 54 actions occur in metastable states, at least 168 times each (median 423).
- **Deviation from the plan:** we had planned at least 20% of transitions in the metastable state and, if not reached, to increase the share of protocol E. Even with protocol E only the share would be about 8%, because most controllers leave the metastable state within seconds. We kept the planned design and report the actual share.
- **λ-only dataset (B6):** same number of episodes, scenarios and seeds; behavior restricted to the six λ-only actions; same 52 observation features.

---

## S4. Training and model selection [Sect. 4]

- d3rlpy 2.8.1, DiscreteCQL; Q-network MLP with two hidden layers of 256 units (ReLU); Adam, learning rate $3 \cdot 10^{-4}$; batch size 256; target update every 2,000 steps; 200,000 gradient steps; CPU.
- Grid $\alpha \in \{0.5, 1, 2, 4\}$ × 3 training seeds. Selection on validation seeds (protocol E, six training scenarios) by mean $G_{\mathrm{frac}}$ over the three training seeds; the final model of each run is used (no checkpoint selection). All three training seeds of the selected $\alpha$ are reported on test seeds.

| Mean validation $G_{\mathrm{frac}}$ | $\alpha = 0.5$ | $\alpha = 1$ | $\alpha = 2$ | $\alpha = 4$ |
|---|---|---|---|---|
| CQL (three controls) | **0.854** | 0.798 | 0.774 | 0.499 |
| B6 (CQL, λ only) | **0.376** | 0.244 | 0.129 | 0.110 |

B7 (behavior cloning, no $\alpha$): 0.208.

- **Bug fixed before selection (D-1):** under protocol E, the evaluated policy initially did not receive observations before $t_{\mathrm{on}}$, so its moving averages differed from those in the dataset. This affected evaluation only. After the fix, online and offline features match exactly; all validation runs were repeated, and the runs with the bug were discarded.
- **Order of steps:** the policy was trained and evaluated in simulation before the JVM experiment E3 (Sect. S10) was available. The training procedure, grid, selection rule and success criterion had been fixed beforehand.

---

## S5. Simulator [Sect. 5]

**Server model.** 100 worker threads share $c = 2$ cores. Each admitted request waits in the queue until a worker is free, then runs two phases, as in the testbed task of Huang et al.:
1. a CPU phase needing $w$ core-seconds, gamma-distributed with mean $\bar w$ and coefficient of variation 0.5; tasks in this phase share the cores equally and are slowed by a factor $1 + h$;
2. a sleep phase of $s = 0.1$ s (0.14 s in S3) that needs no CPU but still holds memory.

Each running task holds $M = 1.8$ MB of heap.

**Heap occupancy:** $U(t) = \min\big((n_{run} M + n_{queue} M_q)/H,\ 0.97\big)$, with $M_q = 0$.

**Occupancy seen by the garbage collector:** an asymmetric low-pass filter updated every 0.05 s,
$U_f \leftarrow U_f + (U - U_f)(1 - e^{-0.05/\tau})$, with $\tau = \tau_{up}$ when $U > U_f$ and $\tau = \tau_{down}$ otherwise.

**GC overhead:** $h(U_f) = g_0 + g_1\, U_f/(1 - U_f)$.

**Progress rate in the CPU phase:** $r = \min(1, c/n_{cpu}) / (1 + h(U_f))$.

| Parameter | Value | Source |
|---|---|---|
| $m$, $c$, $s$, $M$, $H$ | 100, 2, 0.1 s, 1.8 MB, 256 MB | testbed |
| $\bar w$ | 0.002347 core-s | fitted |
| $g_0$ | 0.9807 | fitted |
| $g_1$ | 1.2446 | fitted |
| $\tau_{up}$ | 0.25 s | fitted |
| $\tau_{down}$ | 10 s | fitted (results nearly unchanged for 5–40 s) |

**Fitting.** Step 1: random search over 240 sets of $(\bar w, g_0, g_1)$ to match a stable throughput at 270 req/s and the degraded throughput at 300 and 400 req/s (174.6 and 172.1 req/s on the testbed). Step 2: grid over $\tau_{up} \in \{0.1, 0.25, 0.5, 1, 2, 4\}$ s and $\tau_{down} \in \{5, 10, 20, 40\}$ s, matching the time with zero goodput after stalls of 5/10/20 s at 160 req/s (testbed: 76/88/284–356 s), with the constraint that 160 req/s with a 1 s stall recovers and 190 req/s with a 1 s stall stays degraded, as on the testbed. With $\tau_{up} \ge 1$ s, no parameter set reproduced the latter.

**Agreement with the testbed (no retries, 256 MB heap).**

| Feature | Testbed | Simulator |
|---|---|---|
| Stable at 270 req/s / collapse from 280 req/s | yes / yes | yes / yes |
| Degraded throughput at 300 / 400 req/s | 174.6 / 172.1 | 172.8 / 172.7 |
| 160 req/s, 1 s stall | recovers | recovers |
| 190 req/s, 1 s stall | stays degraded | stays degraded |
| Zero goodput after 5 / 10 / 20 s stall at 160 req/s | 76 / 88 / 284–356 s | 51 / 119 / 255 s |
| Spontaneous collapse in 600 s without trigger | yes (Sect. S6) | never |

**Known discrepancy.** With θ and LIFO (setting B4), the simulator keeps the service slow ($C \approx 5.1$) while the JVM recovers capacity ($C = 1.00$) (Sect. S10). One possible cause is that dropping old requests frees heap on the JVM faster than the filter with $\tau_{down} = 10$ s allows. **TODO:** result of the check with smaller $\tau_{down}$, if done.

---

## S6. JVM testbed [Sect. 5]

**Hardware and configuration.** Desktop PC with Ubuntu 24.04, 16 GB RAM, 4 physical cores / 8 hardware threads. Each run uses a Docker container with `--cpus=2 --cpuset-cpus=1,5` (one physical core and its hyper-thread sibling, matching the 2-vCPU m5.large instance of Huang et al.) and `-m 1g`, OpenJDK 8u452 built from the original Dockerfile. With 1 GB of memory, JDK 8 selects the serial garbage collector (the GC log shows `DefNew`). CPU governor `performance`, turbo boost disabled for all runs.

**Changes to the original scripts.** CPU pinning; automatic recovery detection disabled (the original code exits before writing its log); `-XX:+PrintCommandLineFlags`; `jstat -gcutil` every 100 ms; fixed CPU frequency. The task body (allocate about 1.8 MB, sleep 100 ms), the 100-thread pool and the Poisson load generator are unchanged.

**Modified version.** Replaces the executor queue with a queue supporting $\lambda$ (token bucket, one second of tokens), $\theta$ (applied to the whole queue) and the three orders; adds client timeouts and retries; logs the events of Definition 2.

**Nominal capacity.** Load tests of 150 s without trigger, first in steps of 50 req/s, then 10 req/s around the threshold; a load is stable if throughput ≥ 97% of the arrival rate and the backlog grows by less than 2% of the arrival rate per second.

| Version | Heap | $\mu_0$ | First collapse | Degraded throughput | GC share when overloaded |
|---|---|---|---|---|---|
| Original | 256 MB | 268 req/s | 280 req/s | ≈ 172 req/s (0.64 $\mu_0$) | 0.90–0.91 |
| Original | 384 MB | 318 req/s | 330 req/s | ≈ 244 req/s (0.77 $\mu_0$) | 0.95 |
| Modified | 256 MB | 262 req/s | 270 req/s | ≈ 178 req/s (0.68 $\mu_0$) | — |

Each load was measured once, so $\mu_0$ is accurate to about ±10 req/s.

**Pilot grid (original testbed, no retries, 300 s runs, trigger = stall of the load generator).**

| 256 MB, base load | stall 1 s | 3 s | 5 s | 10 s | 20 s | 40 s |
|---|---|---|---|---|---|---|
| 160 req/s (0.60 $\mu_0$) | recovers | 25 s | 78 s | 82 s | slow drain | slow drain |
| 190 req/s (0.71) | degraded | degraded | degraded | degraded | degraded | degraded |
| 215 req/s (0.80) | degraded | degraded | degraded | degraded | degraded | degraded |

| 384 MB, base load | stall 1 s | 3 s | 5 s | 10 s | 20 s | 40 s |
|---|---|---|---|---|---|---|
| 190 req/s (0.60) | recovers | 15 s | 28 s | 38–43 s | 78 s | 148 s |
| 225 req/s (0.71) | 22 s | 35 s | 48 s | 153 s | slow drain | slow drain |
| 255 req/s (0.80) | degraded | degraded | degraded | degraded | degraded | degraded |

Times are times to escape by the metastable label. In all runs that ended degraded, latency and GC share before the stall were within the range of healthy load tests. The boundary between recovery and persistent degradation lies where the base load equals the degraded throughput, almost independently of the stall length. Rows at 0.9 $\mu_0$ are omitted because of spontaneous collapse (below).

**Spontaneous collapse (600 s runs without trigger, 256 MB unless noted).**

| Base load | Collapsed / runs |
|---|---|
| 0.90 $\mu_0$ | 2 / 4 (one per heap size) |
| 0.80 $\mu_0$ | 1 / 2 (384 MB: 0 / 2) |
| 0.75 $\mu_0$ | 2 / 8 |
| 0.70 $\mu_0$ | 2 / 8 (1 / 8 within the first 300 s) |

Before collapsing, all runs were healthy. A sufficiently large random burst of Poisson arrivals acts as a small trigger, consistent with the vulnerable state described by Bronson et al. Lowering the base load from 0.75 to 0.70 $\mu_0$ did not reduce the rate, and about 0.65 $\mu_0$ would reach the degraded throughput. We therefore use $\rho_0 = 0.70\,\mu_0$.

**Validity rule for JVM runs with a trigger (fixed before E3).** A run is valid if goodput before the trigger is at least 0.9 of the original load and no second before the trigger has $\mathrm{meta} = 1$. Invalid runs are excluded and replaced. All 15 runs of E2 and all 25 runs of E3 were valid.

---

## S7. Scenarios [Sect. 5]

- **S3** slows the sleep part of each task (0.10 → 0.14 s), as after a deployment that slows a downstream call. Slowing the CPU part instead would reduce capacity below the base load, which is ordinary overload, not a metastable failure.
- **S6** uses the trigger of the garbage-collection testbed of Huang et al.: the load generator pauses for 10 s and then sends all delayed requests at once.
- **S7** has a base load of 0.55 $\mu_0$ and clients that do not retry. The service recovers by itself but spends about 100 s serving only expired requests. In the simulator, the same setting with $K = 1$ stays degraded in 3/3 runs at 0.50, 0.55 and 0.60 $\mu_0$, while $K = 0$ recovers in 3/3 runs (after 59–67, 94–100 and 187–203 s with zero goodput). 0.55 $\mu_0$ was chosen to keep the recovery well inside the episode.
- Triggers are absolute (1.5 or 2.0 $\mu_0$), not relative to the base load.

---

## S8. Baselines and the two-phase reference [Sect. 5]

- **B2 (AIMD):** starts at 1.1 $\mu_0$; every second, $\lambda \leftarrow 0.7\lambda$ if the p95 response time exceeds $d/2$, otherwise $\lambda \leftarrow \lambda + 0.05\,\mu_0$; kept within $[0.1, 1.5]\,\mu_0$.
- **B4 (best fixed setting over the training scenarios):** $\lambda = 0.7\,\mu_0$, $\theta = d/2$, LIFO, under both protocols.
- **Two-phase reference:** variants $(\lambda_b, T_b) \in \{(0.5\,\mu_0, 20\text{ s}), (0.6\,\mu_0, 40\text{ s})\}$, then $\lambda = \infty$ with $\theta = d/2$ and LIFO. Selected on validation seeds: $(0.6\,\mu_0, 40\text{ s})$ with 0.9720 vs. 0.9709. It was added after the sweep of fixed settings (an exploratory experiment). Under protocol P its first phase falls before the trigger, so it is only meaningful under protocol E.

---

## S9. Metrics and labeling parameters [Sect. 5]

- **Time to escape:** from the end of the trigger (P) or from $t_{\mathrm{on}}$ (E) to the end of the last period with $\mathrm{meta} = 1$; zero if $\mathrm{meta}$ never equals 1.
- **Escaped:** $\mathrm{meta} = 0$ at the end of the episode.
- **Capacity ratio** $C$: median processing time over the last 30 s divided by $\bar S^{\circ}$. $C_{mid}$: the same over 30–60 s after $t_{\mathrm{on}}$ (JVM only).
- **Labeling parameters**, fixed before the main experiments: $\kappa = 0.5$, $\eta = 1$, $\delta = 5$ s, $T_m = 10$ s. With $\delta = 1$ s, Poisson noise pushed the original load above $\eta\,\mu_0$ in single seconds while the service was clearly degraded, and the label flickered. With $\eta = 0.9$ and a base load of 0.9 $\mu_0$, the label was 1 in only 26–50% of the time after the trigger in runs that were fully degraded; with $\eta = 1$ it was 1 in 96–100% of that time in every degraded run of the pilot grid.
- **Statistics:** two-sided Mann–Whitney U tests unless noted; for RQ3, one-sided tests (learned policy vs. B4, protocol E) with Holm correction over the six training scenarios; learned policies pool 3 training seeds × 20 test seeds (60 episodes), B4 is deterministic per seed (20 episodes).

---

## S10. Additional results

**Capacity ratio $C$ in the simulator (protocol E, median over 20 test seeds).**

| Controller | S1 | S2 | S3 | S4 | S6 | S7 | S5 |
|---|---|---|---|---|---|---|---|
| B0 | 5.09 | 5.08 | 5.12 | 5.10 | 5.09 | 0.99 | 5.08 |
| B1 (λ = 0.3 $\mu_0$) | 0.99 | 5.08 | 1.36 | 0.99 | 0.99 | 0.99 | 5.08 |
| B2 (AIMD) | 1.00 | 1.00 | 1.38 | 1.00 | 1.00 | 0.99 | 5.08 |
| B4 | 5.06 | 5.05 | 5.11 | 5.09 | 5.08 | 0.99 | 5.08 |
| Two-phase | 1.00 | 1.00 | 1.38 | 1.00 | 1.00 | 0.99 | 1.00 |

In S3, recovered services have $C \approx 1.4$ rather than 1; we have not determined why. Over 840 episodes, $C$ correlates with the hidden GC overhead $h$ averaged over the last 30 s (Pearson $r = 0.993$, Spearman $\rho = 0.898$).

**JVM, experiment E2 (3 runs per setting, $\lambda = \infty$ unless noted).**

| Setting | $G_{\mathrm{frac}}$ | Escaped | $C_{mid}$ | $C$ |
|---|---|---|---|---|
| B0 | 0.000 | 0/3 | 5.90 | 4.98 |
| $\lambda = 0.6\,\mu_0$ | 0.000 | 0/3 | 6.02 | 4.91 |
| $\theta = d$, FIFO | 0.314 | 1/3 | 6.21 | 6.01 |
| $\theta = d$, LIFO | 0.996 | 3/3 | 1.00 | 1.00 |
| $\lambda = 0.6\,\mu_0$, $\theta = d$, ORIG | 0.851 | 3/3 | 1.00 | 1.00 |

**JVM, experiment E3 (5 runs per setting).** B4: $G_{\mathrm{frac}} = 0.992 \pm 0.003$, $C_{mid} = C = 1.00$. Two-phase: $0.969 \pm 0.003$, $C = 1.00$. B4 vs. two-phase: $p = 0.008$ (181.7 vs. 177.7 req/s). λ-only (0.3 $\mu_0$): $0.251 \pm 0.003$, $C_{mid} = 4.92$, $C = 1.00$. θ = d, FIFO: $0.345 \pm 0.016$, $C = 5.03$.

**Protocol P (simulator).** A rate limit alone prevents the failure but caps goodput at the limit (e.g., $\lambda = 0.5\,\mu_0$ gives $G_{\mathrm{frac}}$ 0.64–0.70). B4 reaches 0.84–0.95. AIMD vs. B4: no significant difference in S1, S2, S3, S5 ($p$ = 0.29–0.96); AIMD better in S6 ($p$ = 0.03); B4 better in S4 ($p$ = 0.006) and S7. The learned policy reaches 0.73–0.89.

**RQ3 tests (protocol E, Holm-corrected).**

| Scenario | G learned | G B4 | $p$ (learned > B4) | $p$ (learned < B4) |
|---|---|---|---|---|
| S1 | 142.2 | 163.8 | 1.00 | 0.46 |
| S2 | 163.2 | 161.9 | **0.0006** | 1.00 |
| S3 | 151.8 | 162.7 | 1.00 | 0.82 |
| S4 | 162.7 | 171.8 | 1.00 | 0.24 |
| S6 | 149.8 | 161.2 | 1.00 | 0.077 |
| S7 | 140.6 | 148.5 | 1.00 | **< 0.001** |
| S5 (not in criterion) | 171.3 | 171.4 | 0.010 (uncorrected) | — |

**Variation of the learned policy.** In S2 and S6 the learned policy restores capacity in many runs ($C \approx 1.0$, B4: 5.1); in S1, S3 and S4 it does not ($C \approx 5$). The share of runs that end healthy is 0.38–0.82. Results differ strongly between training seeds (S2: 0.99, 0.99, 0.61).

**Diagnosis.**
- *D1, behavior cloning:* $G_{\mathrm{frac}}$ 0.13–0.15 in S1–S6, below every good behavior in the data. Online and offline features match exactly, and CQL with the same pipeline reaches 0.85, so the pipeline is correct. The metastable states in the data come mostly from controllers that never escape (fixed λ = 0.9–1.1 $\mu_0$ have 22–25% of their transitions in the metastable state, B4 only 2%), so cloning learns to keep λ high. In one training seed, behavior cloning chose λ = 1.1 $\mu_0$ with FIFO for every step after $t_{\mathrm{on}}$.
- *D2, CQL vs. best behavior in the data:* CQL is below B4 on average in 4 of 6 training scenarios and above it in S2; it is far above AIMD everywhere.
- *D3, online RL:* not run. The decision rule fixed before E3 said that D3 is not needed if the JVM shows no headroom over B4, which E3 confirmed.

**Missing in the paper tables:** B3 per scenario (**TODO**).

---

## S11. Record of decisions and deviations

For transparency, we list decisions made during the study that changed the plan.

1. **Base load.** Initially 0.8 $\mu_0$; lowered to 0.75 and then 0.70 $\mu_0$ after spontaneous collapses in long runs without a trigger. At 0.70 $\mu_0$ we fixed in advance that we would keep this level whatever the outcome of further runs; the rate there turned out to be 2/8, the same as at 0.75 $\mu_0$.
2. **$\eta$.** Changed from 0.9 to 1 after pilot runs, before the main experiments (Sect. S9).
3. **S7** was added after pilot runs showed a slow-recovery regime, and defined after checking that it is reproduced by the calibrated simulator.
4. **RQ3.** The original plan was to drop RQ3 if a single fixed setting performed best in all scenarios. The sweep showed this, but the two-phase reference (added afterwards) suggested headroom for state-dependent control, so we kept RQ3 with the procedure and success criterion fixed before training. Before seeing the JVM experiment E3, we fixed a rule: if B4 restores capacity on the JVM or the two-phase reference does not beat it by at least 3 points, RQ3 is reported in reduced form without claiming any real-system benefit. E3 met this condition, and the paper follows the rule.
5. **Dataset.** The planned share of 20% metastable transitions was not reached (6.3%); see Sect. S3.
6. **Order of steps.** The policy was trained before E3 was available; the procedure had been fixed beforehand (Sect. S4).
