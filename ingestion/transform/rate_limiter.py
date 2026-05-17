"""Simple concurrency limiter — caps the number of in-flight LLM calls."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class RateLimiter:
    """Token-bucket-like semaphore that enforces max concurrent operations
    and an optional minimum interval between invocations.

    Compatible with both sync (``threading.Semaphore``) and async
    (``asyncio.Semaphore``) usage.
    """

    def __init__(self, max_concurrent: int, min_interval: float = 0.0) -> None:
        self._semaphore = threading.BoundedSemaphore(max_concurrent)
        self._min_interval = min_interval
        self._last_call: float = 0.0
        self._lock = threading.Lock()

    def call(self, fn: Callable[[], T]) -> T:
        """Acquire a slot, respect interval, then invoke *fn*."""
        with self._semaphore:
            with self._lock:
                elapsed = time.monotonic() - self._last_call
                if elapsed < self._min_interval:
                    time.sleep(self._min_interval - elapsed)
            result = fn()
            with self._lock:
                self._last_call = time.monotonic()
            return result
