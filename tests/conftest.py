from datetime import UTC, datetime
from pathlib import Path

import pytest

from audio_transcriptions.config import TranscribeOptions
from audio_transcriptions.domain import (
    DiarizationTurn,
    Segment,
    SourceInfo,
    StageMeasurement,
    TranscriptDocument,
    Word,
)


@pytest.fixture
def sample_document() -> TranscriptDocument:
    return TranscriptDocument(
        alignment_status="degraded",
        source=SourceInfo("meeting.wav", 65.0, "wav", 16000, 1, sha256="a" * 64),
        processed_at=datetime(2026, 11, 16, 12, 30, tzinfo=UTC),
        options=TranscribeOptions(input_path=Path("/private/recordings/meeting.wav")),
        segments=(
            Segment(0.0, 1.0, "Hello", "SPEAKER_00", (Word("Hello", 0.0, 1.0, 0.9),)),
            Segment(2.5, 3.0, "again.", "SPEAKER_00", (Word("again."),)),
            Segment(64.0, 65.0, "Goodbye.", "SPEAKER_01"),
        ),
        diarization_turns=(
            DiarizationTurn(0.0, 3.0, "SPEAKER_00"),
            DiarizationTurn(64.0, 65.0, "SPEAKER_01"),
        ),
        speakers=("SPEAKER_01", "SPEAKER_00"),
        language="en",
        warnings=("Alignment incomplete.",),
        measurements=(StageMeasurement("asr", 2.0, 100.0, 200.0),),
        alignment_model="alignment-en",
        diarization_model="speaker-diarization-community-1",
    )


@pytest.fixture
def prepared_cache(tmp_path):
    """Minimal on-disk Hub layout; inference remains at the injected boundary."""
    cache = tmp_path / "models"
    repositories = (
        (
            "asr/models--Systran--faster-whisper-large-v3",
            "a" * 40,
            (
                "config.json",
                "model.bin",
                "preprocessor_config.json",
                "tokenizer.json",
                "vocabulary.json",
            ),
        ),
        (
            "huggingface/models--pyannote--speaker-diarization-community-1",
            "b" * 40,
            ("config.yaml",),
        ),
    )
    for name, revision, files in repositories:
        repo = cache / name
        (repo / "refs").mkdir(parents=True)
        (repo / "refs/main").write_text(revision)
        snapshot = repo / "snapshots" / revision
        snapshot.mkdir(parents=True)
        for filename in files:
            (snapshot / filename).write_bytes(b"fixture asset")
    return cache
