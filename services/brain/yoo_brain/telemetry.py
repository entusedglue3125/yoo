"""Thread-safe rolling latency telemetry with structured JSON logging."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Iterator

logger = logging.getLogger("yoo.telemetry")

STANDARD_STAGES: tuple[str, ...] = (
    "capture_diff_ms",
    "ground_lookup_ms",
    "tier1_guard_ms",
    "actuate_ms",
    "e2e_turn_ms",
)

def _parse_window_size(raw: str | None, default: int = 512) -> int:
    try:
        val = int(raw or default)
        return val if val > 0 else default
    except (TypeError, ValueError):
        return default


DEFAULT_WINDOW_SIZE: int = _parse_window_size(os.getenv("YOO_TELEMETRY_WINDOW"), 512)


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a non-empty sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * weight


class LatencyTracker:
    """Thread-safe rolling ring-buffer tracker for per-stage action timings."""

    def __init__(self, max_samples: int = DEFAULT_WINDOW_SIZE) -> None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        self._max_samples = max_samples
        self._lock = threading.Lock()
        self._buffers: dict[str, deque[float]] = {}

    @property
    def max_samples(self) -> int:
        return self._max_samples

    def record_stage(
        self,
        stage: str,
        duration_ms: float,
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Record a single timing sample and emit a structured JSON log line."""
        value = max(0.0, float(duration_ms))
        with self._lock:
            buf = self._buffers.get(stage)
            if buf is None:
                buf = deque(maxlen=self._max_samples)
                self._buffers[stage] = buf
            buf.append(value)

        payload: dict[str, Any] = {
            "event": "stage_timing",
            "stage": stage,
            "duration_ms": round(value, 3),
            "ts_ms": round(time.time() * 1000.0, 3),
        }
        if meta:
            payload["meta"] = meta
        logger.info(json.dumps(payload, separators=(",", ":"), default=str))

    @contextmanager
    def stage_timer(
        self,
        stage: str,
        meta: dict[str, Any] | None = None,
    ) -> Iterator[None]:
        """Context manager measuring elapsed wall-clock ms for a stage."""
        start = time.perf_counter()
        merged_meta = dict(meta) if meta else None
        try:
            yield
        except BaseException as exc:
            if merged_meta is None:
                merged_meta = {}
            merged_meta["error"] = type(exc).__name__
            raise
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.record_stage(stage, elapsed_ms, meta=merged_meta)

    def get_rolling_stats(
        self,
        window: int | None = None,
    ) -> dict[str, dict[str, float]]:
        """Return `{stage: {p50_ms, p95_ms, count, last_ms, max_ms}}`."""
        with self._lock:
            snapshot = {stage: list(buf) for stage, buf in self._buffers.items() if buf}

        stats: dict[str, dict[str, float]] = {}
        for stage, samples in snapshot.items():
            if window is not None and window > 0:
                samples = samples[-window:]
            if not samples:
                continue
            last_ms = samples[-1]
            ordered = sorted(samples)
            stats[stage] = {
                "p50_ms": round(_percentile(ordered, 50.0), 3),
                "p95_ms": round(_percentile(ordered, 95.0), 3),
                "count": int(len(samples)),
                "last_ms": round(last_ms, 3),
                "max_ms": round(ordered[-1], 3),
            }
        return stats

    def reset(self) -> None:
        """Clear all recorded timing buffers."""
        with self._lock:
            self._buffers.clear()


tracker = LatencyTracker()


def record_stage(
    stage: str,
    duration_ms: float,
    meta: dict[str, Any] | None = None,
) -> None:
    """Record a stage timing on the default global telemetry tracker."""
    tracker.record_stage(stage, duration_ms, meta=meta)


def stage_timer(
    stage: str,
    meta: dict[str, Any] | None = None,
):
    """Return a context manager timing a stage on the default global tracker."""
    return tracker.stage_timer(stage, meta=meta)


def get_rolling_stats(
    window: int | None = None,
) -> dict[str, dict[str, float]]:
    """Return rolling percentile stats from the default global tracker."""
    return tracker.get_rolling_stats(window=window)


def reset() -> None:
    """Clear all buffers on the default global telemetry tracker."""
    tracker.reset()


__all__ = [
    "DEFAULT_WINDOW_SIZE",
    "STANDARD_STAGES",
    "LatencyTracker",
    "get_rolling_stats",
    "record_stage",
    "reset",
    "stage_timer",
    "tracker",
]
