# Phase 2 — Request-Level Discrete-Event Simulator (`roofsim.des`)

> Milestone **M4-02**. Package: `src/roofsim/des/` (pure standard library, deterministic,
> no torch / numpy). CLI: `roofsim des`. Tests: `tests/test_des_*.py`.

The DES turns the L1 single-step engine into request-level latency distributions
(TTFT, TPOT, end-to-end), throughput, per-stage utilisation, a concurrency or rate sweep,
and the **SLO inflection point**. It queries L1 only through the
`StepCostOracle` protocol (`roofsim.engine.des_interface`). L1 cost equations, IR
dataclasses and schemas are unchanged.

---

## 1. Quick start

```bash
roofsim des \
  --graph configs/graphs/mini_sparse_moe.simgraph.json \
  --hardware configs/hardware/cluster_hetero_pd_b300_h200.json \
  --deployment configs/deployments/pd_hetero_b300_h200.json \
  --workload configs/workloads/des_mini_sweep.json \
  --concurrency 1,8,32,128 --requests 400 --warmup 20 \
  --out out/des --format table,json,csv,perfetto
```

| Option | Meaning |
| :--- | :--- |
| `--scenario NAME` | Workload scenario (default: first). Its `phase` is ignored: a DES request always runs prefill followed by decode. |
| `--concurrency C1,C2,…` | Closed-loop sweep: `C` clients with zero think time; each client sends its next request when the last token of the previous one arrives. Default: the scenario's `concurrency_list`, else `1`. |
| `--rate R1,R2,…` | Open-loop sweep: Poisson arrivals at `R` req/s (mutually exclusive with `--concurrency`). |
| `--requests N` | Requests issued per point. Default when `--duration` is absent: `max(200, 10 × concurrency)`. Without `--duration` the run continues until every request completes. |
| `--duration S` | Simulated horizon. No arrivals after `S`; requests still running at `S` are reported as *in flight*. |
| `--seed N` | Seed of every random stream (default 0). The same seed gives bit-identical output. |
| `--warmup N` | Excludes the first `N` requests (by arrival order) from the latency statistics and starts the throughput window at request `N`'s arrival. |
| `--size-dist fixed\|uniform\|exponential`, `--size-jitter F` | Seeded request sizes around the scenario values (uniform: ±`F`; exponential: mean = scenario value). `output_len ≤ 1` is never randomised. |
| `--bucket-bits K` | Oracle memo grid, `2^K` points per octave (default 6). A negative value means exact costing. See §4. |
| `--mode roofline_ideal\|calibrated` | L1 cost-model mode. |
| `--format` | `table` (stdout, plus `des_summary.txt` when `--out` is given), `json` (`des_results.json`), `csv` (`des_sweep.csv` + `des_requests.csv`), `perfetto` (`des_trace.perfetto.json`). |

Exit codes follow the other commands: `0` ok, `1` invalid documents or simulation error,
`2` usage error.

Python API: `build_from_documents(graph, topology, deployment, workload)` returns
`(DESConfig, MemoOracle, RequestSpec)`. Pass these to `run_point(...)` or `run_sweep(...)`.
Any object with `estimate_step(role, BatchStepState)` can serve as the oracle; wrap it in
`MemoOracle`.

---

## 2. Model

```text
arrival ─► Gateway ─► Tokenizer ─► Prefill worker ─► KV channel ─► Decode worker ─► last token
          FIFO, 1/max_rps   c-server FIFO   chunked prefill,     (serial only)    continuous batching
          + base_latency                    radix prefix cache
```

### 2.1 Parameter sources (no new schema fields)

| Stage | Source document → field |
| :--- | :--- |
| Gateway | `cluster_hardware.cluster_nodes[kind=gateway][0].attributes`: `max_rps` (single FIFO server, service time `1/max_rps`) and `base_latency_ms` (pure delay, no queueing). No gateway node means zero gateway time. |
| Tokenizer | `node_profiles[p].cpu` of the distinct nodes hosting the **entry role** (prefill in P-D, the pool role when colocated). `tokenizer_cores` is summed into one `c`-server FIFO queue; `tokens_per_core_sec` takes the slowest node. Service time = `tokenize_len / tokens_per_core_sec`, where `tokenize_len = new_input_len` (default `context_len`). |
| Prefill workers | `deployment.roles[prefill]`: `dp` workers, `chunk_size` (token budget per step; unlimited when absent), `max_running_requests` (cap on requests per prefill batch). |
| Radix prefix cache | `kv_cache.p_radix_cache` (default `true`). Cached tokens = `floor(prefix_hit_rate × context_len)`, capped at `context_len − 1`; only the missed tokens are prefilled. |
| P→D KV transfer | `kv_cache.pd_transfer.layerwise_async` (default `false`). The transfer time comes from the oracle (§2.3). |
| Decode workers | `deployment.roles[decode]`: `dp` workers, `max_running_requests` (unbounded when absent). |
| Mode | `deployment.mode`. `pd_disaggregated` with at least two roles uses prefill/decode roles chosen like the sharding pass (`"prefill"`/`"decode"` if present, else first/last role). Otherwise the deployment runs colocated (one pool, `--role` selects it; default is the first role). |
| Requests | Workload scenario: `context_len`, `new_input_len`, `output_len` (default 1), `prefix_hit_rate`, `concurrency_list`, `slo`. |

### 2.2 Engine

* An event heap ordered by `(time, sequence number)` with a simulated float-seconds clock.
  There is no wall clock and no threads. Random streams are `random.Random` instances seeded
  from strings (`"roofsim-des:<seed>:sizes"`, `":arrivals"`), so results do not depend on
  `PYTHONHASHSEED`.
* **Dispatch**: requests go round-robin to prefill workers (on leaving the tokenizer) and to
  decode workers (on KV arrival). This matches SGLang's default DP `round_robin` load
  balancing.
* **Prefill step**: an idle worker takes requests FIFO from its queue until the `chunk_size`
  token budget or the request cap is reached. The last request taken may be partially
  prefilled (chunked prefill); it stays at the queue head and continues in the next step.
* **Decode iteration**: at every iteration boundary the worker admits waiting requests up to
  `max_running_requests`, then advances every running request by one token. Bookkeeping is
  O(log n) per iteration: per-request token counts are implicit in the iteration index.
* **Colocated**: each worker runs *mixed* iterations. Each one decodes every running request
  and prefills up to `chunk_size` new tokens (phase `mixed` when both kinds are present,
  else `prefill` / `decode`). Requests that finish prefill join the running set at the next
  iteration.
* **Heterogeneous batch → oracle state**: `batch_size = n`,
  `active_tokens = ceil(Σ new tokens / n)` (1 per decode request),
  `context_tokens = ceil(Σ context / n)`, `prefix_hit_tokens = ceil(Σ cached / n)`.
  A decode request's context is `context_len + tokens generated so far`. A prefill chunk's
  context is `cached + already prefilled + chunk`.

### 2.3 KV transfer and first token

The L1 prefill step already bills the P→D hand-off to the prefill role. With
`layerwise_async` it runs on its own stream and overlaps the compute; otherwise it is serial
on the main stream. Let `kv(state)` be the sum of `t_total_ms` over the `kv_transfer` ops of
that step.

* `layerwise_async = true`: the prefill worker is busy for the full L1 step. The KV cache is
  at the decode side when the step ends, and the **first token** is emitted then.
* `layerwise_async = false`: the worker is busy for `step − kv(step)`. The request then
  occupies its prefill worker's **KV channel** (FIFO) for `kv(B=1, S_new=miss, S_ctx=context)`.
  The first token is emitted when the transfer completes.

In both modes, for a single request with no queueing:
`TTFT = gateway + tokenizer + L1 prefill step`. The test is
`tests/test_des_engine.py::TestLimitsVsL1`.

### 2.4 Oracle memoisation

`MemoOracle` caches `estimate_step` results by **bucketed** state.
`batch_size`, `active_tokens`, `context_tokens` and `prefix_hit_tokens` are rounded up onto a
geometric grid with `2^K` points per octave. Values below `2^(K+1)` and multiples of the local
step stay exact; the relative rounding of each count is below `2^-K`. For roofline-type step
functions (non-decreasing and at most linear in each count), the bucketed latency is
**conservative**, and its relative error is at most `(1 + 2^-K)^d − 1`:

* `d = 3` for prefill/mixed steps: < 4.8 % at `K = 6`.
* `d = 2` for decode steps: < 3.2 % at `K = 6`.

`tests/test_des_core.py` checks this bound against un-bucketed L1 calls. `--bucket-bits -1`
disables bucketing (exact, slower).

---

## 3. What is *not* modelled (simplifications)

* **Preemption / KV-capacity admission**: decode admission is limited by
  `max_running_requests` only. HBM capacity is neither checked per request nor evicted or
  recomputed. Oracle steps that report `oom` are counted in `metrics.oom_steps`.
* **Speculative decoding** (`dynamic_stats.spec_decode`): ignored; one token per iteration.
* **MoE routing skew** (`dynamic_stats.moe_routing`): only as far as the L1 oracle models it.
* **Expert-parallel synchronisation across DP replicas**: workers step independently. The
  all-to-all barrier between DP attention ranks is not modelled.
* **Network jitter, GC pauses, scheduler CPU overhead, detokenisation, streaming
  back-pressure**: not modelled. The gateway latency is a constant.
* **Tokenizer batching**: each request is tokenised by one core at a constant rate.
* **Radix cache dynamics**: the hit rate is a fixed per-request fraction (no LRU, no
  capacity limit, no cross-request sharing); `d_radix_cache` is ignored.
* **KV fabric contention**: one FIFO KV channel per prefill worker. Transfers from different
  prefill workers do not contend on shared links (L1 routes each transfer independently).
* **Mixed batches** are costed by L1 with the prefill-phase graph (`L1StepCostOracle` maps
  `mixed → prefill`), using the batch-summary state of §2.2.
* **Load balancing**: round-robin only (no shortest-queue, no cache-aware routing).
* **Arrival processes**: closed loop with zero think time, and Poisson open loop. Other
  processes (trace replay, bursty, diurnal) would need a workload-schema block, which is not
  proposed in M4-02.

---

## 4. Reading the outputs

`des_results.json` (`format: roofsim.des.v0.1`) contains `config`, `request_spec`,
`settings`, `sweep` (`axis`, `values`, `slo`, `slo_met`, `inflection`), `oracle` memo
statistics, and one entry per point in `runs`:

| Field | Definition |
| :--- | :--- |
| `metrics.ttft_s` | `first_token − arrival`: `avg`, `p50`, `p90`, `p99`, `max` (linear-interpolated percentiles, NumPy's default). |
| `metrics.tpot_s` | `(last_token − first_token) / (output_len − 1)` for `output_len ≥ 2`. This includes waiting for decode admission. |
| `metrics.e2e_s` | `last_token − arrival`. |
| `metrics.throughput` | Requests, input tokens (`context_len`) and output tokens of the requests completing in the window `[t0, t1]`. `t0` is the arrival of request `warmup` (0 without warm-up). `t1` is the horizon (`--duration`) or the last completion. Completion-based rates are lumpy when closed-loop cohorts complete in sync; use long runs or `stages.decode.decode_tokens_per_s`. |
| `metrics.stages` | `gateway` / `tokenizer` (servers, utilisation, time-averaged and max queue), `prefill` / `decode` (or `pool`): utilisation, steps, mean/max batch, `prefill_tokens_per_s`, `decode_tokens_per_s`, queue stats, `per_worker`. Also `kv_transfer` in serial P-D mode. Utilisation, `busy_s` and queue lengths are averaged over `[0, horizon]`; a step or service still running at the horizon contributes only its in-window part, so `0 ≤ utilization ≤ 1`. |
| `metrics.requests` | `arrived = completed + in_flight`; `measured` = requests in the latency statistics. |
| `metrics.tokens` | `generated == completed_output + in_flight_output` (`conserved`). |
| `slo` | One check per `slo` key `<ttft\|tpot\|e2e>_<avg\|p50\|p90\|p99>_<s\|ms>`. A point meets the SLO when every value ≤ its limit; a statistic with no samples fails. |
| `sweep.inflection` | The largest concurrency (or rate) whose point meets every SLO. `null` if none does or no SLO is defined. |
| `runs[].requests` | Per-request timeline: `arrival`, `gateway_start/done`, `tokenize_start`, `tokenized`, `prefill_start/end`, `kv_start/done`, `decode_start`, `first_token`, `last_token`, and the worker indices. |

The Perfetto trace has one process per sweep point and one thread per track (`gateway`,
`tokenizer[k]`, `prefill[i]`, `kv[i]`, `decode[i]` / `pool[i]`). Steps appear as `X` events
with batch size and token counts in `args`. Traces are capped at 200 000 spans per point;
`metrics.trace_spans_dropped` reports the overflow.

### Interpreting monotonicity

Under an **open-loop** (fixed) arrival process, a faster chip never worsens any latency
percentile, and neither does a higher prefix hit rate. The tests check both. In a
**closed loop** whose bottleneck is *not* the GPU, this does not hold. Little's law fixes
`e2e = N / X`, so for example with the gateway saturated at `max_rps`, faster GPUs move
waiting time into the gateway queue and TTFT rises (pinned by
`test_closed_loop_gateway_bound_counter_example`). Check `stages.*.utilization` to see which
stage saturates first.

---

## 5. Validation (tests)

| Acceptance | Test |
| :--- | :--- |
| M/D/1, M/M/1 (prefill worker, batch cap 1) and M/M/c (tokenizer, c = 2) mean wait within 3 % at ρ ∈ {0.3, 0.7, 0.9}. Each case uses 8 seeded replications, with run lengths sized so the standard error is ≤ 1.2 % (asserted). | `test_des_queueing.py` |
| Closed loop with one client: e2e equals the deterministic sum of stage times. | `test_des_engine.py::TestClosedLoopOneClient` |
| Conservation, no overlapping steps, batch ≤ `max_running_requests`, non-decreasing event times. | `test_des_engine.py::TestConservation` |
| Determinism (API and CLI JSON). | `TestDeterminism`, `test_des_cli.py` |
| Concurrency 1 vs L1 (to 1e-9); saturated decode throughput = `max_batch / step(max_batch)`. | `TestLimitsVsL1` |
| Monotonicity in concurrency, prefix hit rate and chip speed. | `TestMonotonicity` |
| End-to-end CLI on the bundled samples, all exports, torch blocked. | `test_des_cli.py::TestDesCli` |
| 10⁵ decode iterations < 10 s with the memoised L1 oracle (prints the measured time). | `test_des_cli.py::TestPerformance` |
