"""Version 1.0 transcript contract, independent of inference libraries."""

import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from audio_transcriptions.config import TranscribeOptions


@dataclass(frozen=True)
class Word:
    text: str
    start: float | None = None
    end: float | None = None
    confidence: float | None = None
    speaker: str | None = None


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    speaker: str
    words: tuple[Word, ...] = ()


@dataclass(frozen=True)
class DiarizationTurn:
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class SourceInfo:
    """Source identity uses the SHA-256 of original media bytes, in lowercase hex."""

    filename: str
    sha256: str = field(kw_only=True)
    duration_seconds: float
    media_format: str | None = None
    sample_rate: int | None = None
    channels: int | None = None


@dataclass(frozen=True)
class StageMeasurement:
    stage: str
    elapsed_seconds: float
    peak_allocated_mb: float | None = None
    peak_reserved_mb: float | None = None


@dataclass(frozen=True)
class OutputPaths:
    json_path: Path
    markdown_path: Path


@dataclass(frozen=True)
class ModelRevisions:
    """Immutable Hub commit hashes, never local cache paths or mutable refs."""

    asr: str
    diarization: str

    def __post_init__(self) -> None:
        if any(
            not re.fullmatch(r"[0-9a-f]{40}", item)
            for item in (self.asr, self.diarization)
        ):
            raise ValueError("model revisions must be immutable Hub commit hashes")


RUN_WALL_TIME_BASIS = (
    "current transcription entry through output reservation; includes CLI offline "
    "preflight, inference or checkpoint reuse, assignment and output-lock wait; "
    "excludes final rendering/publication and CLI printing"
)


@dataclass(frozen=True)
class StageReuse:
    asr: bool
    alignment: bool
    diarization: bool
    assignment: bool


@dataclass(frozen=True)
class RunMetadata:
    wall_seconds: float
    stage_reuse: StageReuse
    wall_time_basis: str = RUN_WALL_TIME_BASIS


@dataclass(frozen=True)
class TranscriptDocument:
    """Completed run: alignment succeeded, was disabled, or degraded after request.

    `degraded` covers failed or incomplete alignment with fallback timing retained;
    the result state is explicit and never inferred from a selected model.
    """

    source: SourceInfo
    processed_at: datetime
    options: TranscribeOptions
    alignment_status: Literal["completed", "disabled", "degraded"] = field(kw_only=True)
    segments: tuple[Segment, ...] = ()
    diarization_turns: tuple[DiarizationTurn, ...] = ()
    speakers: tuple[str, ...] = ()
    language: str | None = None
    warnings: tuple[str, ...] = ()
    measurements: tuple[StageMeasurement, ...] = ()
    alignment_model: str | None = None
    diarization_model: str | None = None
    model_revisions: ModelRevisions | None = None
    run: RunMetadata | None = None
    schema_version: str = "1.0"

    def to_dict(self) -> dict[str, object]:
        """Return JSON primitives, deliberately excluding paths and credentials."""
        validate_transcript(self)
        # Explicit selection prevents future private configuration fields leaking.
        config = {
            "language": self.options.language,
            "batch_size": self.options.batch_size,
            "beam_size": self.options.beam_size,
            "align": self.options.align,
            "compute_type": self.options.compute_type,
            "num_speakers": self.options.num_speakers,
            "min_speakers": self.options.min_speakers,
            "max_speakers": self.options.max_speakers,
        }
        segments = []
        for segment in self.segments:
            item = asdict(segment)
            item["words"] = [
                {key: value for key, value in asdict(word).items() if value is not None}
                for word in segment.words
            ]
            segments.append(item)
        return {
            "schema_version": self.schema_version,
            "source": asdict(self.source),
            "processed_at": self.processed_at.isoformat().replace("+00:00", "Z"),
            "language": self.language,
            "alignment_status": self.alignment_status,
            "speakers": sorted(self.speakers),
            "segments": segments,
            "diarization_turns": [asdict(turn) for turn in self.diarization_turns],
            "warnings": [_public_warning(warning) for warning in self.warnings],
            "models": {
                "asr": self.options.model_name,
                "alignment": self.alignment_model,
                "diarization": self.diarization_model,
                "asr_revision": self.model_revisions.asr
                if self.model_revisions
                else None,
                "diarization_revision": (
                    self.model_revisions.diarization if self.model_revisions else None
                ),
            },
            "config": config,
            "measurements": [asdict(measurement) for measurement in self.measurements],
            "run": asdict(self.run) if self.run is not None else None,
        }


# Public warnings are fixed templates, never raw exception/log messages. Unknown
# text is withheld in full, since searching for secret patterns cannot prove it safe.
_PUBLIC_WARNINGS = {
    "alignment_incomplete": "Alignment incomplete.",
    "alignment_disabled": "Alignment disabled.",
    "alignment_failed": "Alignment failed; segment timing retained.",
    "alignment_unavailable": "Word alignment unavailable for this language; segment timing retained.",
    "diarization_incomplete": "Diarization incomplete.",
    "speaker_assignment_incomplete": "Speaker assignment incomplete.",
    "unassigned speaker": "Speaker assignment incomplete (unassigned speaker).",
}


def _public_warning(warning: str) -> str:
    if warning in _PUBLIC_WARNINGS.values():
        return warning
    return _PUBLIC_WARNINGS.get(warning, "Processing warning (details omitted).")


def _validate_model_identifier(identifier: str | None) -> None:
    # Only public bare names or owner/name hub IDs; no filesystem paths, URLs,
    # assignments, or common credential prefixes (even when syntactically a name).
    if identifier is None:
        return
    component = r"[A-Za-z0-9][A-Za-z0-9._-]*"
    if not re.fullmatch(rf"{component}(?:/{component})?", identifier) or re.search(
        r"(?:^|/)(?:hf_|sk-|ghp_|github_pat_|AKIA)", identifier, re.IGNORECASE
    ):
        raise ValueError("model identifier must be a public name or owner/name ID")


def _nonnegative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _interval(start: float, end: float, duration: float, name: str) -> None:
    _nonnegative(start, f"{name}.start")
    _nonnegative(end, f"{name}.end")
    if start > end or end > duration:
        raise ValueError(f"{name} must satisfy 0 <= start <= end <= duration")


def validate_transcript(document: TranscriptDocument) -> None:
    """Reject unsupported schemas and inconsistent public transcript data."""
    if document.schema_version != "1.0":
        raise ValueError("unsupported schema_version")
    # SHA-256 is supplied by the media stage after hashing original file bytes.
    # Canonical lowercase hex avoids multiple spellings of the same digest.
    if not re.fullmatch(r"[0-9a-f]{64}", document.source.sha256):
        raise ValueError(
            "source.sha256 must be a lowercase 64-character SHA-256 digest"
        )
    if document.alignment_status not in ("completed", "disabled", "degraded"):
        raise ValueError("invalid alignment_status")
    if (document.alignment_status == "disabled") != (not document.options.align):
        raise ValueError(
            "alignment_status must agree with whether alignment was requested"
        )
    for identifier in (
        document.options.model_name,
        document.alignment_model,
        document.diarization_model,
    ):
        _validate_model_identifier(identifier)
    filename = document.source.filename
    if (
        not filename
        or filename in (".", "..")
        or "/" in filename
        or "\\" in filename
        or ":" in filename
        or "\x00" in filename
    ):
        raise ValueError("source filename must be a filename only")
    _nonnegative(document.source.duration_seconds, "duration_seconds")
    for name, value in (
        ("sample_rate", document.source.sample_rate),
        ("channels", document.source.channels),
    ):
        if value is not None and (not isinstance(value, int) or value <= 0):
            raise ValueError(f"{name} must be a positive integer")
    if (
        document.processed_at.tzinfo is None
        or document.processed_at.utcoffset() != timedelta(0)
    ):
        raise ValueError("processed_at must be UTC and timezone-aware")
    if len(set(document.speakers)) != len(document.speakers):
        raise ValueError("speaker labels must be unique")
    if any(not speaker.strip() for speaker in document.speakers):
        raise ValueError("speaker labels must not be blank")
    duration = document.source.duration_seconds
    for items, name in (
        (document.segments, "segment"),
        (document.diarization_turns, "diarization_turn"),
    ):
        previous_start = -1.0
        for item in items:
            _interval(item.start, item.end, duration, name)
            if item.start < previous_start:
                raise ValueError(f"{name}s must be ordered by start time")
            previous_start = item.start
            if item.speaker not in document.speakers:
                raise ValueError(f"{name} references an unknown speaker")
    for segment in document.segments:
        previous_word_start = segment.start
        for word in segment.words:
            if word.speaker is not None and (
                not word.speaker.strip() or word.speaker not in document.speakers
            ):
                raise ValueError("word references an unknown or blank speaker")
            if (word.start is None) != (word.end is None):
                raise ValueError("word timing must include both start and end")
            if word.start is not None and word.end is not None:
                _interval(word.start, word.end, segment.end, "word")
                if word.start < previous_word_start:
                    raise ValueError("words must be ordered and inside their segment")
                previous_word_start = word.start
            if word.confidence is not None:
                _nonnegative(word.confidence, "confidence")
                if word.confidence > 1:
                    raise ValueError("confidence must be at most one")
    if document.run is not None:
        if type(document.run.wall_seconds) not in (float, int):
            raise ValueError("run wall_seconds must be numeric")
        _nonnegative(document.run.wall_seconds, "run wall_seconds")
        if document.run.wall_time_basis != RUN_WALL_TIME_BASIS:
            raise ValueError("unknown run wall time basis")
        if any(
            type(value) is not bool
            for value in asdict(document.run.stage_reuse).values()
        ):
            raise ValueError("run stage reuse must contain booleans")
    for measurement in document.measurements:
        if not measurement.stage.strip():
            raise ValueError("measurement stage must not be blank")
        _nonnegative(measurement.elapsed_seconds, "elapsed_seconds")
        for memory in (measurement.peak_allocated_mb, measurement.peak_reserved_mb):
            if memory is not None:
                _nonnegative(memory, "peak memory")
