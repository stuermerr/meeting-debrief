"""CUDA stage metrics, with no inference dependencies imported at module load."""

import gc
from collections.abc import Callable
from time import perf_counter
from typing import Protocol, TypeVar

from audio_transcriptions.domain import StageMeasurement

T = TypeVar("T")


class CudaMetrics(Protocol):
    """The subset of torch.cuda required for synchronized stage measurements."""

    def synchronize(self) -> None: ...

    def reset_peak_memory_stats(self) -> None: ...

    def max_memory_allocated(self) -> int: ...

    def max_memory_reserved(self) -> int: ...


def measure_stage(
    name: str, operation: Callable[[], T], cuda: CudaMetrics
) -> tuple[T, StageMeasurement]:
    """Measure completed GPU work; public memory fields use binary megabytes.

    Synchronizing before reset excludes previous asynchronous work. Synchronizing
    after the operation includes all kernels in its elapsed wall-clock time.
    """
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    started = perf_counter()
    result = operation()
    cuda.synchronize()
    elapsed = perf_counter() - started
    return result, StageMeasurement(
        stage=name,
        elapsed_seconds=elapsed,
        peak_allocated_mb=cuda.max_memory_allocated() / 1024**2,
        peak_reserved_mb=cuda.max_memory_reserved() / 1024**2,
    )


def release_cuda() -> None:
    """Collect released model references before returning unused CUDA blocks.

    Callers must drop their models first. Emptying the cache cannot free tensors
    that a caller still owns, nor does it release CTranslate2-owned allocations.
    """
    gc.collect()
    import torch

    torch.cuda.empty_cache()
