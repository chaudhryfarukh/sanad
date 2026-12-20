"""Per-client request rate limiting."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable


class RateLimiter:
    """A token bucket per client: `per_minute` requests may arrive at once,
    and the allowance refills evenly over a minute.

    The limit guards the expensive routes (answers can cost a model call,
    uploads cost parsing and embedding) against a runaway script, not
    against a distributed attack. State lives in process memory, which fits
    the one-process-per-data-directory design.
    """

    def __init__(
        self,
        per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_clients: int = 10_000,
    ) -> None:
        self.per_minute = per_minute
        self._clock = clock
        self._max_clients = max_clients
        self._lock = threading.Lock()
        # Least recently seen first, so the oldest client is evicted when full.
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def acquire(self, client: str) -> int:
        """Take one request from `client`'s allowance. Returns 0 if allowed,
        otherwise the whole seconds until one is available."""
        if self.per_minute <= 0:
            return 0
        rate = self.per_minute / 60.0
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.pop(client, (float(self.per_minute), now))
            tokens = min(float(self.per_minute), tokens + (now - last) * rate)
            allowed = tokens >= 1.0
            if allowed:
                tokens -= 1.0
            self._buckets[client] = (tokens, now)
            if len(self._buckets) > self._max_clients:
                self._buckets.popitem(last=False)
        return 0 if allowed else max(1, math.ceil((1.0 - tokens) / rate))
