"""Offline community-1 diarization, isolated from public transcript data."""

import math
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

from audio_transcriptions.config import SpeakerConstraints
from audio_transcriptions.domain import DiarizationTurn, StageMeasurement
from audio_transcriptions.measurements import measure_stage, release_cuda
from audio_transcriptions.model_assets import (
    DIARIZATION_MODEL,
    ModelPreparationError,
    _configure_environment,
    _offline_diarization_snapshot,
)
from audio_transcriptions.stages.asr import MediaDecoder, MediaDecoderRuntime


@dataclass(frozen=True)
class DiarizationResult:
    """Raw overlapping turns and public model identity; no embeddings/models."""

    turns: tuple[DiarizationTurn, ...]
    model_id: str
    speakers: tuple[str, ...]
    measurements: tuple[StageMeasurement, ...] = ()


class DiarizationRuntime(Protocol):
    def diarize(
        self, path: Path, constraints: SpeakerConstraints
    ) -> DiarizationResult: ...


class DiarizationError(RuntimeError):
    """A credential-free failure, without model-bearing library tracebacks."""


def diarize_audio(
    path: Path, constraints: SpeakerConstraints, runtime: DiarizationRuntime
) -> DiarizationResult:
    return runtime.diarize(path, constraints)


def _turns_from_pyannote(
    annotation: Any, duration_seconds: float
) -> tuple[DiarizationTurn, ...]:
    turns = []
    for interval, _, label in annotation.itertracks(yield_label=True):
        start, end, speaker = float(interval.start), float(interval.end), str(label)
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or not 0 <= start <= end
            or not speaker.strip()
        ):
            raise ValueError("Diarization returned an invalid turn")
        # community-1 reconstructs on a padded inference grid. Intersect its
        # annotation with the samples actually present in the source media.
        if start >= duration_seconds:
            continue
        end = min(end, duration_seconds)
        turns.append(DiarizationTurn(start, end, speaker))
    return tuple(sorted(turns, key=lambda turn: (turn.start, turn.end, turn.speaker)))


class PyannoteDiarizationAdapter:
    """Stage-local CUDA pipeline using the already prepared local snapshot.

    Share a MediaDecoder with ASR/alignment to reuse the 16 kHz CPU waveform.
    pyannote 4.0.7 always computes/returns centroids internally; its public apply
    API has no return_embeddings flag. Never request hooks, serialize that output,
    or retain it beyond conversion to primitive turns.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        decoder: MediaDecoderRuntime | None = None,
        revision: str | None = None,
    ) -> None:
        self._revision = revision
        self._cache_dir = cache_dir.expanduser().resolve()
        _configure_environment(self._cache_dir, offline=True)
        self._torch: Any = import_module("torch")
        if not self._torch.cuda.is_available():
            raise ModelPreparationError("CUDA is required for diarization.")
        self._hub: Any = import_module("huggingface_hub")
        self._pyannote: Any = import_module("pyannote.audio")
        self._decoder = decoder if decoder is not None else MediaDecoder()

    def diarize(self, path: Path, constraints: SpeakerConstraints) -> DiarizationResult:
        media = self._decoder.decode_media(path)
        counts = {
            name: value
            for name, value in (
                ("num_speakers", constraints.num_speakers),
                ("min_speakers", constraints.min_speakers),
                ("max_speakers", constraints.max_speakers),
            )
            if value is not None
        }

        def infer() -> DiarizationResult:
            pipeline = output = None
            try:
                # from_pretrained has no local_files_only flag. Resolve the
                # cached snapshot offline, then give it the local directory.
                snapshot = (
                    str(_offline_diarization_snapshot(self._cache_dir, self._revision))
                    if self._revision
                    else self._hub.snapshot_download(
                        DIARIZATION_MODEL,
                        cache_dir=str(self._cache_dir / "huggingface"),
                        token=False,
                        local_files_only=True,
                    )
                )
                pipeline = self._pyannote.Pipeline.from_pretrained(
                    snapshot,
                    token=False,
                    cache_dir=str(self._cache_dir / "huggingface"),
                )
                if pipeline is None:
                    raise ModelPreparationError(
                        "The local diarization pipeline is missing."
                    )
                pipeline.to(self._torch.device("cuda"))
                output = pipeline(
                    {
                        "waveform": self._torch.from_numpy(media.waveform).unsqueeze(0),
                        "sample_rate": 16000,
                    },
                    **counts,
                )
                turns = _turns_from_pyannote(
                    output.speaker_diarization, media.info.duration_seconds
                )
                return DiarizationResult(
                    turns,
                    DIARIZATION_MODEL,
                    tuple(sorted({turn.speaker for turn in turns})),
                )
            finally:
                del output, pipeline

        failed = False
        try:
            result, measurement = measure_stage("diarization", infer, self._torch.cuda)
        except Exception:  # noqa: BLE001 - drop external traceback and private diagnostics
            failed = True
        finally:
            # The except suite has ended: even a failed library call's traceback
            # no longer keeps its pipeline/embedding tensors alive during cleanup.
            release_cuda()
        if failed:
            raise DiarizationError(
                "Diarization failed; check prepared local models and CUDA availability."
            )
        return replace(result, measurements=(measurement,))
