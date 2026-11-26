"""Deterministic discrete-event core: a simulated clock and an event heap.

Events are ordered by ``(time, sequence number)``: equal-time events fire in
scheduling order, so a run is a pure function of its inputs and seeds.  There is
no wall clock and no threading.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable
from typing import Any


class EventLoop:
    """Min-heap of ``(time_s, seq, callback, args)`` driven by :meth:`run`."""

    __slots__ = ("now", "_heap", "_seq", "n_events")

    def __init__(self) -> None:
        self.now = 0.0
        self._heap: list[tuple[float, int, Callable[..., Any], tuple[Any, ...]]] = []
        self._seq = 0
        self.n_events = 0

    def schedule(self, time_s: float, callback: Callable[..., Any], *args: Any) -> None:
        """Run ``callback(*args)`` at simulated time ``time_s`` (never in the past)."""
        if time_s < self.now:
            raise ValueError(f"cannot schedule an event in the past ({time_s} < {self.now})")
        heapq.heappush(self._heap, (time_s, self._seq, callback, args))
        self._seq += 1

    def pending(self) -> int:
        return len(self._heap)

    def run(self, until: float | None = None) -> None:
        """Fire events in order; stop before the first event later than ``until``."""
        heap = self._heap
        pop = heapq.heappop
        while heap:
            if until is not None and heap[0][0] > until:
                break
            t, _, callback, args = pop(heap)
            self.now = t
            self.n_events += 1
            callback(*args)
        if until is not None and until > self.now:
            self.now = until


__all__ = ["EventLoop"]
