"""Request-level discrete-event simulator (Phase 2, Milestone M4-02).

Pipeline (P-D disaggregated)::

    arrival -> Gateway (FIFO, 1/max_rps) -> +base_latency
            -> Tokenizer (c cores, FIFO, tokens / tokens_per_core_sec)
            -> Prefill worker (round-robin over dp replicas; chunked prefill,
               radix prefix cache)            -> first token (layerwise_async)
            -> KV channel of the prefill worker (serial transfer, FIFO)
                                              -> first token (serial)
            -> Decode worker (round-robin over dp replicas; continuous batching)
            -> last token

Colocated mode replaces prefill / KV / decode by one pool of ``dp`` workers
running mixed prefill + decode iterations.

Every step latency comes from the oracle (:class:`~roofsim.des.oracle.MemoOracle`
over any :class:`~roofsim.engine.des_interface.StepCostOracle`).  Batch states
of heterogeneous batches are summarised as ``batch_size = n``,
``active_tokens = ceil(sum(new tokens) / n)``, ``context_tokens =
ceil(sum(context) / n)``, ``prefix_hit_tokens = ceil(sum(cached) / n)``.
See ``docs/DES.md`` for the full model and its simplifications.
"""

from __future__ import annotations

import heapq
import random
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from roofsim.des.config import DESConfig, PoolParams, RequestSpec
from roofsim.des.events import EventLoop
from roofsim.des.oracle import MemoOracle

_INF = float("inf")


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


@dataclass(slots=True, eq=False)
class Request:
    rid: int
    client: int | None
    context_len: int
    tokenize_len: int
    output_len: int
    cached_tokens: int
    arrival: float
    gateway_start: float | None = None
    gateway_done: float | None = None
    tokenize_start: float | None = None
    tokenized: float | None = None
    prefill_start: float | None = None
    prefill_end: float | None = None
    kv_start: float | None = None
    kv_done: float | None = None
    decode_start: float | None = None
    first_token: float | None = None
    last_token: float | None = None
    prefill_worker: int | None = None
    decode_worker: int | None = None
    prefilled: int = 0

    @property
    def miss_tokens(self) -> int:
        return self.context_len - self.cached_tokens


class Level:
    """Time-weighted level (queue length / batch size) statistics."""

    __slots__ = ("t", "v", "area", "max")

    def __init__(self) -> None:
        self.t = 0.0
        self.v = 0
        self.area = 0.0
        self.max = 0

    def set(self, now: float, v: int) -> None:
        self.area += self.v * (now - self.t)
        self.t = now
        self.v = v
        if v > self.max:
            self.max = v

    def mean(self, t_end: float) -> float:
        if t_end <= 0:
            return 0.0
        return (self.area + self.v * max(0.0, t_end - self.t)) / t_end


def _busy_within(done_s: float, span: tuple[float, float] | None, t_end: float) -> float:
    """Busy time inside ``[0, t_end]``: completed spans plus the overlap of the active one.

    Completed spans all ended at or before the simulation clock, which never
    exceeds the reported horizon, so they lie entirely inside the window; a span
    still running at the horizon only contributes ``[start, min(end, t_end)]``.
    """
    if span is None:
        return done_s
    start, dur = span
    return done_s + max(0.0, min(dur, t_end - start))


class Tracer:
    """Bounded list of ``(track, name, start_s, dur_s, args)`` spans."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.spans: list[tuple[str, str, float, float, dict[str, Any]]] = []
        self.dropped = 0
        self.tracks: list[str] = []

    def track(self, name: str) -> str:
        self.tracks.append(name)
        return name

    def span(self, track: str, name: str, start: float, dur: float, args: dict[str, Any]) -> None:
        if len(self.spans) < self.limit:
            self.spans.append((track, name, start, dur, args))
        else:
            self.dropped += 1


# --------------------------------------------------------------------------- #
# Stages                                                                      #
# --------------------------------------------------------------------------- #
class ServerPool:
    """``servers`` identical FIFO servers (lowest free server id first)."""

    def __init__(self, sim: Simulator, name: str, servers: int, start_attr: str | None = None) -> None:
        self.sim = sim
        self.name = name
        self.servers = servers
        self.start_attr = start_attr
        self._free = list(range(servers))
        self._queue: deque[tuple[Any, float, Callable[[Any], None]]] = deque()
        self.busy_s = [0.0] * servers  # completed service time per server
        self._active: list[tuple[float, float] | None] = [None] * servers
        self.qlen = Level()
        self.served = 0
        self.tracks: list[str] = []
        if sim.record_trace:
            self.tracks = [sim.tracer.track(f"{name}[{i}]" if servers > 1 else name) for i in range(servers)]

    def submit(self, item: Any, service_s: float, done: Callable[[Any], None]) -> None:
        if service_s <= 0.0 and self._free:
            # A zero-time server never queues: bypass the event heap (exact).
            if self.start_attr is not None:
                setattr(item, self.start_attr, self.sim.loop.now)
            self.served += 1
            done(item)
        elif self._free:
            self._start(heapq.heappop(self._free), item, service_s, done)
        else:
            self._queue.append((item, service_s, done))
            self.qlen.set(self.sim.loop.now, len(self._queue))

    def _start(self, sid: int, item: Any, service_s: float, done: Callable[[Any], None]) -> None:
        loop = self.sim.loop
        now = loop.now
        if self.start_attr is not None:
            setattr(item, self.start_attr, now)
        self._active[sid] = (now, service_s)
        self.served += 1
        if self.sim.record_trace:
            self.sim.tracer.span(self.tracks[sid], f"req {item.rid}", now, service_s, {"rid": item.rid})
        loop.schedule(now + service_s, self._finish, sid, item, done)

    def _finish(self, sid: int, item: Any, done: Callable[[Any], None]) -> None:
        span = self._active[sid]
        assert span is not None
        self.busy_s[sid] += span[1]
        self._active[sid] = None
        if self._queue:
            nxt = self._queue.popleft()
            self.qlen.set(self.sim.loop.now, len(self._queue))
            self._start(sid, *nxt)
        else:
            heapq.heappush(self._free, sid)
        done(item)

    def stats(self, t_end: float) -> dict[str, Any]:
        busy = [_busy_within(b, a, t_end) for b, a in zip(self.busy_s, self._active, strict=True)]
        util = [b / t_end if t_end > 0 else 0.0 for b in busy]
        return {
            "servers": self.servers,
            "served": self.served,
            "busy_s": sum(busy),
            "utilization": sum(util) / len(util),
            "mean_queue": self.qlen.mean(t_end),
            "max_queue": self.qlen.max,
        }


class _Worker:
    """Common bookkeeping of a batching GPU worker (one step at a time)."""

    kind = "worker"

    def __init__(self, sim: Simulator, idx: int, pool: PoolParams) -> None:
        self.sim = sim
        self.idx = idx
        self.pool = pool
        self.role = pool.role
        self.cap = pool.max_running_requests or _INF
        self.busy = False
        self.busy_s = 0.0  # completed step time
        self._span: tuple[float, float] | None = None  # latest step (start, duration)
        self.steps = 0
        self.batch_sum = 0
        self.max_batch = 0
        self.prefill_tokens = 0
        self.decode_tokens = 0
        self.qlen = Level()
        self.track = sim.tracer.track(f"{self.kind}[{idx}]") if sim.record_trace else ""

    def _begin(self, batch: int, dur: float, name: str, args: dict[str, Any]) -> None:
        assert not self.busy, "worker started a step while busy"
        self.busy = True
        if self._span is not None:
            self.busy_s += self._span[1]
        now = self.sim.loop.now
        self._span = (now, dur)
        self.steps += 1
        self.batch_sum += batch
        if batch > self.max_batch:
            self.max_batch = batch
        if self.sim.record_trace:
            self.sim.tracer.span(self.track, name, self.sim.loop.now, dur, args)

    def stats(self, t_end: float) -> dict[str, Any]:
        busy = _busy_within(self.busy_s, self._span, t_end)
        return {
            "busy_s": busy,
            "utilization": busy / t_end if t_end > 0 else 0.0,
            "steps": self.steps,
            "mean_batch": self.batch_sum / self.steps if self.steps else 0.0,
            "max_batch": self.max_batch,
            "prefill_tokens": self.prefill_tokens,
            "decode_tokens": self.decode_tokens,
            "mean_queue": self.qlen.mean(t_end),
            "max_queue": self.qlen.max,
        }


def _form_prefill(queue: deque[Request], budget: float, cap: float) -> tuple[list[tuple[Request, int]], int, int, int]:
    """FIFO chunk formation: ``(batch, new_tokens, context_sum, cached_sum)``."""
    batch: list[tuple[Request, int]] = []
    tot = ctx = cached = 0
    for req in queue:
        if budget <= 0 or len(batch) >= cap:
            break
        take = req.miss_tokens - req.prefilled
        if take > budget:
            take = int(budget)
        batch.append((req, take))
        budget -= take
        tot += take
        ctx += req.cached_tokens + req.prefilled + take
        cached += req.cached_tokens
    return batch, tot, ctx, cached


class _DecodeState:
    """Continuous-batching set advanced one token per iteration in O(log n).

    A request joining before iteration ``j`` with ``t0`` tokens already emitted
    decodes at iteration ``k`` with context ``context_len + t0 + (k - j)`` and
    finishes after iteration ``j + output_len - t0 - 1``; the batch context sum
    is ``base + n * k``.
    """

    __slots__ = ("heap", "n", "base", "k", "seq")

    def __init__(self) -> None:
        self.heap: list[tuple[int, int, Request, int, int]] = []
        self.n = 0
        self.base = 0
        self.k = 0
        self.seq = 0

    def join(self, req: Request, t0: int, j: int) -> None:
        offset = req.context_len + t0 - j
        heapq.heappush(self.heap, (j + req.output_len - t0 - 1, self.seq, req, offset, t0))
        self.seq += 1
        self.base += offset
        self.n += 1

    def context_sum(self) -> int:
        return self.base + self.n * self.k

    def advance(self) -> list[Request]:
        kd = self.k
        self.k += 1
        done: list[Request] = []
        heap = self.heap
        while heap and heap[0][0] == kd:
            _, _, req, offset, _ = heapq.heappop(heap)
            self.base -= offset
            self.n -= 1
            done.append(req)
        return done

    def emitted(self) -> int:
        """Tokens emitted so far by the running requests (incl. their first token)."""
        return sum(t0 + (self.k - (r.context_len + t0 - off)) for _, _, r, off, t0 in self.heap)


class PrefillWorker(_Worker):
    kind = "prefill"

    def __init__(self, sim: Simulator, idx: int, pool: PoolParams) -> None:
        super().__init__(sim, idx, pool)
        self.queue: deque[Request] = deque()
        self.budget = pool.chunk_size or _INF

    def enqueue(self, req: Request) -> None:
        self.queue.append(req)
        self.qlen.set(self.sim.loop.now, len(self.queue))
        if not self.busy:
            self._start()

    def _start(self) -> None:
        if not self.queue:
            return
        sim = self.sim
        batch, tot, ctx, cached = _form_prefill(self.queue, self.budget, self.cap)
        n = len(batch)
        cost = sim.oracle.step(
            self.role, "prefill", n, _ceil_div(tot, n), _ceil_div(ctx, n), _ceil_div(cached, n)
        )
        dur = cost.seconds if sim.config.layerwise_async else cost.seconds - cost.kv_seconds
        if cost.oom:
            sim.oom_steps += 1
        now = sim.loop.now
        for req, _ in batch:
            if req.prefill_start is None:
                req.prefill_start = now
        self._begin(n, dur, f"prefill B={n}", {"batch": n, "new_tokens": tot, "rids": [r.rid for r, _ in batch]})
        sim.loop.schedule(now + dur, self._end, batch)

    def _end(self, batch: list[tuple[Request, int]]) -> None:
        self.busy = False
        done: list[Request] = []
        for req, take in batch:
            req.prefilled += take
            self.prefill_tokens += take
            if req.prefilled >= req.miss_tokens:
                done.append(req)
        for req in done:
            head = self.queue.popleft()
            assert head is req
        self.qlen.set(self.sim.loop.now, len(self.queue))
        self._start()
        for req in done:
            self.sim.prefill_done(req, self.idx)


class DecodeWorker(_Worker):
    kind = "decode"

    def __init__(self, sim: Simulator, idx: int, pool: PoolParams) -> None:
        super().__init__(sim, idx, pool)
        self.waiting: deque[Request] = deque()
        self.state = _DecodeState()

    def admit(self, req: Request) -> None:
        self.waiting.append(req)
        self.qlen.set(self.sim.loop.now, len(self.waiting))
        if not self.busy:
            self._start()

    def _start(self) -> None:
        sim, st = self.sim, self.state
        now = sim.loop.now
        if self.waiting:
            while self.waiting and st.n < self.cap:
                req = self.waiting.popleft()
                req.decode_start = now
                st.join(req, 1, st.k)
            self.qlen.set(now, len(self.waiting))
        n = st.n
        if n == 0:
            return
        cost = sim.oracle.step(self.role, "decode", n, 1, _ceil_div(st.context_sum(), n))
        if cost.oom:
            sim.oom_steps += 1
        self._begin(n, cost.seconds, f"decode B={n}", {"batch": n, "iteration": st.k})
        sim.loop.schedule(now + cost.seconds, self._end)

    def _end(self) -> None:
        self.busy = False
        self.sim.tokens_generated += self.state.n
        self.decode_tokens += self.state.n
        done = self.state.advance()
        self._start()
        for req in done:
            self.sim.complete(req)


class MixedWorker(_Worker):
    """Colocated worker: each iteration decodes every running request and prefills
    up to ``chunk_size`` new tokens (phase ``mixed`` when both are present)."""

    kind = "pool"

    def __init__(self, sim: Simulator, idx: int, pool: PoolParams) -> None:
        super().__init__(sim, idx, pool)
        self.queue: deque[Request] = deque()
        self.state = _DecodeState()
        self.budget = pool.chunk_size or _INF

    def enqueue(self, req: Request) -> None:
        self.queue.append(req)
        self.qlen.set(self.sim.loop.now, len(self.queue))
        if not self.busy:
            self._start()

    def _start(self) -> None:
        sim, st = self.sim, self.state
        n_d = st.n
        batch: list[tuple[Request, int]] = []
        tot = ctx = cached = 0
        if self.queue and n_d < self.cap:
            batch, tot, ctx, cached = _form_prefill(self.queue, self.budget, self.cap - n_d)
        n_p = len(batch)
        if n_d == 0 and n_p == 0:
            return
        n = n_d + n_p
        phase = "mixed" if n_d and n_p else ("decode" if n_d else "prefill")
        cost = sim.oracle.step(
            self.role, phase, n, _ceil_div(n_d + tot, n), _ceil_div(st.context_sum() + ctx, n),
            _ceil_div(cached, n),
        )
        if cost.oom:
            sim.oom_steps += 1
        now = sim.loop.now
        for req, _ in batch:
            if req.prefill_start is None:
                req.prefill_start = now
        self._begin(n, cost.seconds, f"{phase} B={n}", {"batch": n, "decode": n_d, "prefill": n_p,
                                                        "new_tokens": tot})
        sim.loop.schedule(now + cost.seconds, self._end, batch, n_d)

    def _end(self, batch: list[tuple[Request, int]], n_d: int) -> None:
        sim, st = self.sim, self.state
        self.busy = False
        now = sim.loop.now
        sim.tokens_generated += n_d
        self.decode_tokens += n_d
        finished = st.advance()
        for req, take in batch:
            req.prefilled += take
            self.prefill_tokens += take
            if req.prefilled >= req.miss_tokens:
                assert self.queue.popleft() is req
                req.prefill_end = req.kv_done = now
                sim.first_token(req)
                if req.output_len > 1:
                    req.decode_start = now
                    st.join(req, 1, st.k)
                else:
                    finished.append(req)
        self.qlen.set(now, len(self.queue))
        self._start()
        for req in finished:
            sim.complete(req)


# --------------------------------------------------------------------------- #
# Simulator                                                                   #
# --------------------------------------------------------------------------- #
class Simulator:
    """One DES run.  Drive it with :meth:`run_closed_loop` or :meth:`run_open_loop`."""

    def __init__(
        self,
        config: DESConfig,
        oracle: MemoOracle,
        spec: RequestSpec,
        *,
        seed: int = 0,
        record_trace: bool = False,
        max_trace_spans: int = 200_000,
    ) -> None:
        self.config = config
        self.oracle = oracle
        self.spec = spec
        self.seed = int(seed)
        self.loop = EventLoop()
        self.record_trace = record_trace
        self.tracer = Tracer(max_trace_spans)
        self._rng_sizes = random.Random(f"roofsim-des:{self.seed}:sizes")
        self._rng_arrivals = random.Random(f"roofsim-des:{self.seed}:arrivals")
        self.requests: list[Request] = []
        self.completed = 0
        self.tokens_generated = 0
        self.oom_steps = 0
        self._rr_prefill = 0
        self._rr_decode = 0
        self._max_requests: int | None = None
        self._duration: float | None = None
        self.driver = ""
        self.concurrency: int | None = None
        self.rate: float | None = None

        self.gateway = ServerPool(self, "gateway", 1, "gateway_start")
        self.tokenizer = ServerPool(self, "tokenizer", config.tokenizer.cores, "tokenize_start")
        pd = config.decode is not None
        cls = PrefillWorker if pd else MixedWorker
        self.prefill: list[Any] = [cls(self, i, config.prefill) for i in range(config.prefill.workers)]
        self.kv: list[ServerPool] = []
        self.decode: list[DecodeWorker] = []
        if config.decode is not None:
            if not config.layerwise_async:
                self.kv = [ServerPool(self, f"kv[{i}]", 1, "kv_start") for i in range(len(self.prefill))]
            self.decode = [DecodeWorker(self, i, config.decode) for i in range(config.decode.workers)]

    # -- request flow ------------------------------------------------------ #
    def submit(self, client: int | None = None) -> Request:
        ctx, tok, out = self.spec.sample(self._rng_sizes)
        cached = 0
        if self.config.radix_cache and self.spec.prefix_hit_rate > 0:
            cached = min(int(self.spec.prefix_hit_rate * ctx), ctx - 1)
        req = Request(len(self.requests), client, ctx, tok, out, cached, self.loop.now)
        self.requests.append(req)
        self.gateway.submit(req, self.config.gateway.service_s, self._gateway_served)
        return req

    def _gateway_served(self, req: Request) -> None:
        lat = self.config.gateway.base_latency_s
        if lat > 0:
            self.loop.schedule(self.loop.now + lat, self._gateway_out, req)
        else:
            self._gateway_out(req)

    def _gateway_out(self, req: Request) -> None:
        req.gateway_done = self.loop.now
        self.tokenizer.submit(req, self.config.tokenizer.service_s(req.tokenize_len), self._tokenized)

    def _tokenized(self, req: Request) -> None:
        req.tokenized = self.loop.now
        idx = self._rr_prefill % len(self.prefill)
        self._rr_prefill += 1
        req.prefill_worker = idx
        self.prefill[idx].enqueue(req)

    def prefill_done(self, req: Request, worker: int) -> None:
        """P-D: prefill of ``req`` finished on prefill worker ``worker``."""
        req.prefill_end = self.loop.now
        if self.kv:
            kv_s = self.oracle.step(
                self.config.prefill.role, "prefill", 1, req.miss_tokens, req.context_len, req.cached_tokens
            ).kv_seconds
            self.kv[worker].submit(req, kv_s, self._kv_done)
        else:
            self._kv_done(req)

    def _kv_done(self, req: Request) -> None:
        req.kv_done = self.loop.now
        self.first_token(req)
        if req.output_len > 1:
            idx = self._rr_decode % len(self.decode)
            self._rr_decode += 1
            req.decode_worker = idx
            self.decode[idx].admit(req)
        else:
            self.complete(req)

    def first_token(self, req: Request) -> None:
        if req.output_len >= 1:
            req.first_token = self.loop.now
            self.tokens_generated += 1

    def complete(self, req: Request) -> None:
        req.last_token = self.loop.now
        self.completed += 1
        if req.client is not None and self._can_issue():
            self.submit(req.client)

    # -- drivers ----------------------------------------------------------- #
    def _can_issue(self) -> bool:
        if self._max_requests is not None and len(self.requests) >= self._max_requests:
            return False
        return self._duration is None or self.loop.now < self._duration

    def _set_limits(self, max_requests: int | None, duration: float | None) -> None:
        if max_requests is None and duration is None:
            raise ValueError("a run needs max_requests and/or duration")
        if max_requests is not None and max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if duration is not None and not duration > 0:
            raise ValueError("duration must be > 0")
        self._max_requests = max_requests
        self._duration = duration

    def run_closed_loop(
        self, concurrency: int, *, max_requests: int | None = None, duration: float | None = None
    ) -> None:
        """``concurrency`` clients, think time 0: each re-issues on its last token."""
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self._set_limits(max_requests, duration)
        self.driver, self.concurrency = "closed", int(concurrency)
        for c in range(concurrency):
            if self._can_issue():
                self.submit(c)
        self.loop.run(until=duration)

    def run_open_loop(
        self, rate: float, *, max_requests: int | None = None, duration: float | None = None
    ) -> None:
        """Poisson arrivals at ``rate`` requests/s."""
        if not rate > 0:
            raise ValueError("rate must be > 0")
        self._set_limits(max_requests, duration)
        self.driver, self.rate = "open", float(rate)
        self.loop.schedule(self._rng_arrivals.expovariate(rate), self._arrive)
        self.loop.run(until=duration)

    def _arrive(self) -> None:
        if not self._can_issue():
            return
        self.submit(None)
        if self._can_issue():
            self.loop.schedule(self.loop.now + self._rng_arrivals.expovariate(self.rate or 1.0), self._arrive)

    # -- end-of-run -------------------------------------------------------- #
    @property
    def horizon(self) -> float:
        return self.loop.now

    def inflight_tokens(self) -> int:
        """Tokens already emitted by requests that have not completed."""
        total = 0
        for w in self.decode:
            total += w.state.emitted() + len(w.waiting)
        for w in self.prefill:
            if isinstance(w, MixedWorker):
                total += w.state.emitted()
        # P-D: requests whose first token was emitted but which wait between stages
        # are counted through the decode waiting queues above.
        return total


__all__ = [
    "DecodeWorker",
    "Level",
    "MixedWorker",
    "PrefillWorker",
    "Request",
    "ServerPool",
    "Simulator",
    "Tracer",
]
