from __future__ import annotations

import time
from collections.abc import Callable

import psutil


def benchmark_predictor(
    predict_fn: Callable[[list], object],
    sample_batches: list[list],
    repeats: int,
    warmup: int,
) -> tuple[float, float, float]:
    process = psutil.Process()
    for batch in sample_batches[:warmup]:
        predict_fn(batch)
    latencies: list[float] = []
    peak_memory = process.memory_info().rss / 1_000_000
    for repeat in range(repeats):
        batch = sample_batches[repeat % len(sample_batches)]
        before = process.memory_info().rss / 1_000_000
        start = time.perf_counter()
        predict_fn(batch)
        elapsed = (time.perf_counter() - start) * 1000
        after = process.memory_info().rss / 1_000_000
        peak_memory = max(peak_memory, before, after)
        latencies.append(elapsed / max(len(batch), 1))
    latency_ms = sum(latencies) / max(len(latencies), 1)
    throughput = 1000.0 / latency_ms if latency_ms else 0.0
    return latency_ms, throughput, peak_memory
