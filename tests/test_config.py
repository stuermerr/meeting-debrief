from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from audio_transcriptions.config import (
    ConfigurationError,
    SpeakerConstraints,
    TranscribeOptions,
    validate_input_file,
)


def test_transcribe_options_have_immutable_defaults(tmp_path: Path) -> None:
    recording = tmp_path / "call.wav"
    recording.touch()
    options = TranscribeOptions(input_path=recording)

    assert options.batch_size == 4
    assert options.beam_size == 5
    assert options.align is True
    assert options.language is None
    assert options.num_speakers == 3
    assert options.compute_type == "float16"
    assert options.model_name == "large-v3"
    with pytest.raises(FrozenInstanceError):
        options.batch_size = 8  # type: ignore[misc]


def test_exact_speaker_count_is_valid(tmp_path: Path) -> None:
    recording = tmp_path / "call.wav"
    recording.touch()
    options = TranscribeOptions(input_path=recording, num_speakers=2).validated()

    assert options.num_speakers == 2
    assert SpeakerConstraints(num_speakers=2).num_speakers == 2


@pytest.mark.parametrize("path_kind", ["missing", "directory"])
def test_input_must_be_an_existing_file(tmp_path: Path, path_kind: str) -> None:
    path = tmp_path / "recording"
    if path_kind == "directory":
        path.mkdir()

    with pytest.raises(ConfigurationError):
        validate_input_file(path)


def test_non_positive_batch_size_fails(tmp_path: Path) -> None:
    recording = tmp_path / "call.wav"
    recording.touch()

    with pytest.raises(ConfigurationError, match="batch_size"):
        TranscribeOptions(input_path=recording, batch_size=0).validated()


def test_non_positive_beam_size_fails(tmp_path: Path) -> None:
    recording = tmp_path / "call.wav"
    recording.touch()

    with pytest.raises(ConfigurationError, match="beam_size"):
        TranscribeOptions(input_path=recording, beam_size=-1).validated()


def test_language_override_accepts_other_whisper_codes(tmp_path: Path) -> None:
    recording = tmp_path / "call.wav"
    recording.touch()
    assert TranscribeOptions(input_path=recording, language="fr").validated().language == "fr"


def test_invalid_language_override_fails(tmp_path: Path) -> None:
    recording = tmp_path / "call.wav"
    recording.touch()
    with pytest.raises(ConfigurationError, match="language"):
        TranscribeOptions(input_path=recording, language="auto").validated()


def test_conflicting_speaker_constraints_fail_before_runtime(tmp_path: Path) -> None:
    recording = tmp_path / "call.wav"
    recording.touch()
    with pytest.raises(ConfigurationError, match="num_speakers"):
        TranscribeOptions(input_path=recording, num_speakers=2, min_speakers=2).validated()


def test_minimum_speakers_cannot_exceed_maximum(tmp_path: Path) -> None:
    recording = tmp_path / "call.wav"
    recording.touch()

    with pytest.raises(ConfigurationError, match="min_speakers"):
        TranscribeOptions(
            input_path=recording, min_speakers=4, max_speakers=2
        ).validated()
