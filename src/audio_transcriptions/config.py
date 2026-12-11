"""Validated configuration and project paths for transcription runs."""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


class ConfigurationError(ValueError):
    """Raised when a transcription option or input path is invalid."""


def validate_input_file(path: Path) -> Path:
    """Return the resolved input path if it names an existing regular file."""
    resolved_path = path.expanduser().resolve()
    if not resolved_path.is_file():
        raise ConfigurationError(f"input_path must be an existing file: {path}")
    return resolved_path


@dataclass(frozen=True)
class SpeakerConstraints:
    """Speaker count constraints passed to diarization."""

    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None


@dataclass(frozen=True)
class TranscribeOptions:
    """Options for one transcription run."""

    input_path: Path
    language: str | None = None
    batch_size: int = 4
    beam_size: int = 5
    align: bool = True
    compute_type: Literal["float16"] = "float16"
    model_name: str = "large-v3"
    num_speakers: int | None = 3
    min_speakers: int | None = None
    max_speakers: int | None = None
    force: bool = False
    merge_pause_seconds: float = 1.5

    def validated(self) -> "TranscribeOptions":
        """Validate options and return a copy using the resolved input path."""
        input_path = validate_input_file(self.input_path)
        if not math.isfinite(self.merge_pause_seconds) or self.merge_pause_seconds < 0:
            raise ConfigurationError(
                "merge_pause_seconds must be finite and nonnegative"
            )
        if self.batch_size <= 0:
            raise ConfigurationError("batch_size must be positive")
        if self.beam_size <= 0:
            raise ConfigurationError("beam_size must be positive")
        if self.language is not None and not re.fullmatch(r"[a-z]{2,3}", self.language):
            raise ConfigurationError("language must be a two- or three-letter code")
        if self.num_speakers is not None and (
            self.min_speakers is not None or self.max_speakers is not None
        ):
            raise ConfigurationError(
                "num_speakers cannot be combined with min_speakers or max_speakers"
            )
        if (
            self.min_speakers is not None
            and self.max_speakers is not None
            and self.min_speakers > self.max_speakers
        ):
            raise ConfigurationError("min_speakers cannot exceed max_speakers")
        for name, count in (
            ("num_speakers", self.num_speakers),
            ("min_speakers", self.min_speakers),
            ("max_speakers", self.max_speakers),
        ):
            if count is not None and count <= 0:
                raise ConfigurationError(f"{name} must be positive")
        return TranscribeOptions(
            input_path=input_path,
            language=self.language,
            batch_size=self.batch_size,
            beam_size=self.beam_size,
            align=self.align,
            compute_type=self.compute_type,
            model_name=self.model_name,
            num_speakers=self.num_speakers,
            min_speakers=self.min_speakers,
            max_speakers=self.max_speakers,
            force=self.force,
            merge_pause_seconds=self.merge_pause_seconds,
        )


@dataclass(frozen=True)
class ProjectPaths:
    """Well-known directories belonging to a transcription project."""

    root: Path
    recordings: Path
    outputs: Path
    cache: Path
    models: Path
