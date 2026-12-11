"""Stage timing uses an injected CUDA interface, without importing torch."""

import sys
from types import SimpleNamespace

import pytest

from audio_transcriptions.measurements import measure_stage, release_cuda


class FakeCuda:
    def __init__(self) -> None:
        self.events: list[str] = []

    def synchronize(self) -> None:
        self.events.append("synchronize")

    def reset_peak_memory_stats(self) -> None:
        self.events.append("reset")

    def max_memory_allocated(self) -> int:
        self.events.append("allocated")
        return 3 * 1024**2

    def max_memory_reserved(self) -> int:
        self.events.append("reserved")
        return 5 * 1024**2


def test_stage_resets_peaks_synchronizes_and_returns_result(monkeypatch) -> None:
    cuda = FakeCuda()
    clock = iter([10.0, 12.5])
    monkeypatch.setattr(
        "audio_transcriptions.measurements.perf_counter", lambda: next(clock)
    )
    sentinel = object()

    def operation() -> object:
        cuda.events.append("operation")
        return sentinel

    result, measurement = measure_stage("transcribe", operation, cuda)
    assert result is sentinel
    assert measurement.stage == "transcribe"
    assert measurement.elapsed_seconds == 2.5
    assert measurement.peak_allocated_mb == 3.0
    assert measurement.peak_reserved_mb == 5.0
    assert cuda.events == [
        "synchronize",
        "reset",
        "operation",
        "synchronize",
        "allocated",
        "reserved",
    ]


def test_each_stage_resets_peaks() -> None:
    cuda = FakeCuda()
    for _ in range(2):
        measure_stage("align", lambda: None, cuda)
    assert cuda.events.count("reset") == 2


def test_operation_failure_propagates() -> None:
    def fail() -> None:
        raise ValueError("stage failed")

    with pytest.raises(ValueError, match="stage failed"):
        measure_stage("align", fail, FakeCuda())


def test_release_collects_before_emptying_cuda_cache(monkeypatch) -> None:
    events: list[str] = []
    monkeypatch.setattr(
        "audio_transcriptions.measurements.gc.collect", lambda: events.append("collect")
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(empty_cache=lambda: events.append("empty"))
        ),
    )
    release_cuda()
    assert events == ["collect", "empty"]
