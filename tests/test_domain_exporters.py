import json
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from audio_transcriptions import exporters
from audio_transcriptions.domain import (
    DiarizationTurn,
    Segment,
    SourceInfo,
    TranscriptDocument,
    Word,
    validate_transcript,
)
from audio_transcriptions.exporters import publish_outputs, render_json, render_markdown


def test_json_contract_is_safe_and_complete(
    sample_document: TranscriptDocument,
) -> None:
    rendered = render_json(sample_document)
    data = json.loads(rendered)
    assert data["schema_version"] == "1.0"
    assert data["source"] == {
        "sha256": "a" * 64,
        "filename": "meeting.wav",
        "duration_seconds": 65.0,
        "media_format": "wav",
        "sample_rate": 16000,
        "channels": 1,
    }
    assert data["processed_at"] == "2026-11-16T12:30:00Z"
    assert data["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    assert data["segments"][1]["words"] == [{"text": "again."}]
    assert data["segments"][0]["words"][0]["confidence"] == 0.9
    assert data["diarization_turns"][0] == {
        "start": 0.0,
        "end": 3.0,
        "speaker": "SPEAKER_00",
    }
    assert data["models"]["asr"] == "large-v3"
    assert data["models"]["alignment"] == "alignment-en"
    assert data["config"]["beam_size"] == 5
    assert data["measurements"][0] == {
        "stage": "asr",
        "elapsed_seconds": 2.0,
        "peak_allocated_mb": 100.0,
        "peak_reserved_mb": 200.0,
    }
    assert data["warnings"] == ["Alignment incomplete."]
    assert "/private" not in rendered and "input_path" not in rendered
    assert "token" not in rendered.lower() and "embedding" not in rendered.lower()
    assert rendered == render_json(sample_document)
    assert sample_document.to_dict() == data
    with pytest.raises(FrozenInstanceError):
        sample_document.language = "de"  # type: ignore[misc]


def test_markdown_contains_metadata_and_chronological_merged_turns_without_timestamps(
    sample_document: TranscriptDocument,
) -> None:
    rendered = render_markdown(sample_document)
    assert "2026-11-16T12:30:00Z" in rendered
    for value in (
        "meeting.wav",
        "65",
        "16000",
        "wav",
        "large-v3",
        "Alignment incomplete.",
    ):
        assert value in rendered
    assert "SPEAKER_00: Hello again." in rendered
    assert "SPEAKER_01: Goodbye." in rendered
    assert "[00:00:00]" not in rendered
    assert "[00:01:04]" not in rendered
    assert rendered.index("SPEAKER_00: Hello again.") < rendered.index(
        "SPEAKER_01: Goodbye."
    )


@pytest.mark.parametrize("gap, count", [(1.5, 1), (1.5001, 2)])
def test_merge_pause_boundary(
    sample_document: TranscriptDocument, gap: float, count: int
) -> None:
    document = replace(
        sample_document,
        segments=(
            Segment(0, 1, "A", "SPEAKER_00"),
            Segment(1 + gap, 3, "B", "SPEAKER_00"),
        ),
        diarization_turns=(),
    )
    assert render_markdown(document).count("SPEAKER_00:") == count


@pytest.mark.parametrize(
    "turn",
    [
        DiarizationTurn(0.5, 0.8, "SPEAKER_01"),
        DiarizationTurn(2.7, 2.9, "SPEAKER_01"),
        DiarizationTurn(1.2, 1.8, "SPEAKER_01"),
    ],
)
def test_other_speaker_activity_prevents_merging(
    sample_document: TranscriptDocument,
    turn: DiarizationTurn,
) -> None:
    document = replace(
        sample_document,
        segments=sample_document.segments[:2],
        diarization_turns=(turn,),
    )
    assert render_markdown(document).count("SPEAKER_00:") == 2


def test_overlapping_segments_prevent_merging(
    sample_document: TranscriptDocument,
) -> None:
    document = replace(
        sample_document,
        segments=(
            Segment(0, 2, "A", "SPEAKER_00"),
            Segment(1, 1.5, "B", "SPEAKER_01"),
            Segment(2, 3, "C", "SPEAKER_00"),
        ),
        diarization_turns=(),
    )
    assert render_markdown(document).count("SPEAKER_00:") == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": "2.0"},
        {"source": SourceInfo("/private/meeting.wav", 65, sha256="a" * 64)},
        {"source": SourceInfo("../meeting.wav", 65, sha256="a" * 64)},
        {"source": SourceInfo("C:\\secret\\meeting.wav", 65, sha256="a" * 64)},
        {"source": SourceInfo("meeting.wav", float("nan"), sha256="a" * 64)},
        {"processed_at": datetime(2026, 1, 1)},
        {"processed_at": datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=1)))},
        {"segments": (Segment(2, 1, "bad", "SPEAKER_00"),)},
        {"segments": (Segment(-1, 1, "bad", "SPEAKER_00"),)},
        {"segments": (Segment(0, 66, "bad", "SPEAKER_00"),)},
        {
            "segments": (
                Segment(2, 3, "B", "SPEAKER_00"),
                Segment(0, 1, "A", "SPEAKER_00"),
            )
        },
        {"segments": (Segment(0, 1, "A", "unknown"),)},
        {"segments": (Segment(0, 1, "A", "SPEAKER_00", (Word("A", 0, None),)),)},
        {"segments": (Segment(0, 1, "A", "SPEAKER_00", (Word("A", confidence=1.1),)),)},
        {"segments": (Segment(0, 1, "A", "SPEAKER_00", (Word("A", 0, 2),)),)},
        {"diarization_turns": (DiarizationTurn(0, 66, "SPEAKER_00"),)},
    ],
)
def test_invalid_document_rejected_before_publication(
    sample_document: TranscriptDocument,
    tmp_path: Path,
    changes: dict[str, object],
) -> None:
    document = replace(sample_document, **changes)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_transcript(document)
    with pytest.raises(ValueError):
        publish_outputs(document, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_public_exports_are_json_and_markdown_only(
    sample_document: TranscriptDocument,
    tmp_path: Path,
) -> None:
    paths = publish_outputs(sample_document, tmp_path)
    assert {path.suffix for path in tmp_path.iterdir()} == {".json", ".md"}
    assert paths.json_path.name == "meeting.json"
    assert paths.markdown_path.name == "meeting.md"
    assert paths.json_path.read_text() == render_json(sample_document)
    assert paths.markdown_path.read_text() == render_markdown(sample_document)


@pytest.mark.parametrize("existing", [False, True])
def test_replace_failure_rolls_back_pair_and_cleans_temps(
    sample_document: TranscriptDocument,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    existing: bool,
) -> None:
    if existing:
        (tmp_path / "meeting.json").write_text("old json")
        (tmp_path / "meeting.md").write_text("old markdown")
    real_replace = exporters.os.replace
    calls = 0

    def fail_second(source: str | Path, destination: str | Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected replacement failure")
        real_replace(source, destination)

    monkeypatch.setattr(exporters.os, "replace", fail_second)
    with pytest.raises(OSError, match="injected"):
        publish_outputs(sample_document, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == (
        ["meeting.json", "meeting.md"] if existing else []
    )
    if existing:
        assert (tmp_path / "meeting.json").read_text() == "old json"
        assert (tmp_path / "meeting.md").read_text() == "old markdown"


def test_render_failure_leaves_existing_outputs_untouched(
    sample_document: TranscriptDocument,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "meeting.json").write_text("old")
    (tmp_path / "meeting.md").write_text("old")

    def fail_render(
        document: TranscriptDocument, merge_pause_seconds: float = 1.5
    ) -> str:
        raise ValueError("render failed")

    monkeypatch.setattr(exporters, "render_markdown", fail_render)
    with pytest.raises(ValueError, match="render failed"):
        publish_outputs(sample_document, tmp_path)
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == {
        "meeting.json": "old",
        "meeting.md": "old",
    }


def test_overlapping_same_speaker_segments_merge(
    sample_document: TranscriptDocument,
) -> None:
    document = replace(
        sample_document,
        segments=(
            Segment(0, 2, "A", "SPEAKER_00"),
            Segment(1, 1.5, "B", "SPEAKER_00"),
            Segment(3.5, 4, "C", "SPEAKER_00"),
        ),
        diarization_turns=(),
    )
    assert "SPEAKER_00: A B C" in render_markdown(document)


def test_temporary_write_failure_preserves_pair(
    sample_document: TranscriptDocument,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "meeting.json").write_text("old json")
    (tmp_path / "meeting.md").write_text("old markdown")
    real_fsync = exporters.os.fsync
    calls = 0

    def fail_second(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected fsync failure")
        real_fsync(descriptor)

    monkeypatch.setattr(exporters.os, "fsync", fail_second)
    with pytest.raises(OSError, match="injected fsync"):
        publish_outputs(sample_document, tmp_path)
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == {
        "meeting.json": "old json",
        "meeting.md": "old markdown",
    }


def test_nested_segment_cannot_hide_other_speaker_overlap(
    sample_document: TranscriptDocument,
) -> None:
    document = replace(
        sample_document,
        segments=(
            Segment(0, 2, "A", "SPEAKER_00"),
            Segment(1, 1.5, "B", "SPEAKER_00"),
        ),
        diarization_turns=(DiarizationTurn(1.7, 1.8, "SPEAKER_01"),),
    )
    assert render_markdown(document).count("SPEAKER_00:") == 2


def test_source_fingerprint_is_public_in_both_exports(
    sample_document: TranscriptDocument,
) -> None:
    # Digest of the literal bytes b"abc", independently known SHA-256 vector.
    digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    document = replace(
        sample_document, source=replace(sample_document.source, sha256=digest)
    )
    assert json.loads(render_json(document))["source"]["sha256"] == digest
    assert f"SHA-256: {digest}" in render_markdown(document)


@pytest.mark.parametrize("digest", ["", "0" * 63, "g" * 64, "A" * 64, "0" * 65])
def test_invalid_source_fingerprint_rejected(
    sample_document: TranscriptDocument,
    digest: str,
) -> None:
    document = replace(
        sample_document, source=replace(sample_document.source, sha256=digest)
    )
    for render in (render_json, render_markdown):
        with pytest.raises(ValueError, match="sha256"):
            render(document)


@pytest.mark.parametrize(
    "status, align",
    [
        ("completed", True),
        ("disabled", False),
        ("degraded", True),
    ],
)
def test_actual_alignment_status_is_public(
    sample_document: TranscriptDocument,
    status: str,
    align: bool,
) -> None:
    document = replace(
        sample_document,
        alignment_status=status,
        options=replace(sample_document.options, align=align),
    )
    assert json.loads(render_json(document))["alignment_status"] == status
    assert f"Alignment: {status}" in render_markdown(document)


@pytest.mark.parametrize(
    "status, align",
    [
        ("unknown", True),
        ("completed", False),
        ("degraded", False),
        ("disabled", True),
    ],
)
def test_invalid_alignment_status_rejected(
    sample_document: TranscriptDocument,
    status: str,
    align: bool,
) -> None:
    document = replace(
        sample_document,
        alignment_status=status,
        options=replace(sample_document.options, align=align),
    )
    for render in (render_json, render_markdown):
        with pytest.raises(ValueError, match="alignment_status"):
            render(document)


@pytest.mark.parametrize(
    "model",
    [
        "/private/models/asr",
        "C:\\private\\models\\asr",
        "\\\\host\\models\\asr",
        "~/models/asr",
        "../models/asr",
        "hf_syntheticCredential1234567890",
        "sk-syntheticCredential1234567890",
        "token=syntheticCredential",
    ],
)
@pytest.mark.parametrize("field", ["asr", "alignment", "diarization"])
def test_private_model_metadata_rejected_before_either_export(
    sample_document: TranscriptDocument,
    tmp_path: Path,
    model: str,
    field: str,
) -> None:
    document = (
        replace(
            sample_document, options=replace(sample_document.options, model_name=model)
        )
        if field == "asr"
        else replace(sample_document, **{f"{field}_model": model})
    )
    for render in (render_json, render_markdown):
        with pytest.raises(ValueError, match="model identifier"):
            render(document)
    with pytest.raises(ValueError, match="model identifier"):
        publish_outputs(document, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_hub_model_identifier_is_public(sample_document: TranscriptDocument) -> None:
    document = replace(
        sample_document, diarization_model="pyannote/speaker-diarization-community-1"
    )
    for render in (render_json, render_markdown):
        assert "pyannote/speaker-diarization-community-1" in render(document)


@pytest.mark.parametrize(
    "warning",
    [
        "token=syntheticCredential",
        "Authorization: Bearer syntheticCredential",
        "Cannot read /private/recordings/meeting.wav",
        "password: syntheticCredential",
        "hf_syntheticCredential1234567890",
        "entirely unrecognized diagnostic",
    ],
)
def test_free_form_warnings_never_reach_either_export(
    sample_document: TranscriptDocument,
    warning: str,
) -> None:
    # Public warnings use fixed templates; arbitrary runtime exception text is withheld.
    document = replace(sample_document, warnings=(warning, "alignment_incomplete"))
    assert json.loads(render_json(document))["warnings"] == [
        "Processing warning (details omitted).",
        "Alignment incomplete.",
    ]
    for render in (render_json, render_markdown):
        output = render(document)
        assert warning not in output
        assert "Processing warning (details omitted)." in output
        assert "Alignment incomplete." in output


def test_concurrent_pair_publication_is_process_serialized(sample_document, tmp_path):
    import fcntl
    import multiprocessing
    import os
    from dataclasses import replace

    context = multiprocessing.get_context("fork")
    first_json = context.Event()
    release = context.Event()
    second_ready = context.Event()
    original_replace = exporters.os.replace

    def worker(text, pause):
        document = replace(
            sample_document, segments=(replace(sample_document.segments[0], text=text),)
        )
        if pause:

            def paused_replace(source, target):
                original_replace(source, target)
                if str(target).endswith(".json"):
                    first_json.set()
                    assert release.wait(10)

            exporters.os.replace = paused_replace
        else:
            second_ready.set()
        exporters.publish_outputs(document, tmp_path)

    first = context.Process(target=worker, args=("first generation", True))
    second = context.Process(target=worker, args=("second generation", False))
    first.start()
    try:
        assert first_json.wait(10)
        second.start()
        assert second_ready.wait(10)
        descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(descriptor)
    finally:
        release.set()
        first.join(10)
        if second.pid:
            second.join(10)
        for process in (first, second):
            if process.is_alive():
                process.terminate()
                process.join()
    assert first.exitcode == second.exitcode == 0
    data = json.loads((tmp_path / "meeting.json").read_text())
    assert data["segments"][0]["text"] in (tmp_path / "meeting.md").read_text()
    # Kernel releases directory locks on process exit; no stale lockfile exists.
    exporters.publish_outputs(sample_document, tmp_path)
    assert {p.suffix for p in tmp_path.iterdir()} == {".md", ".json"}


def test_exporters_include_safe_current_run_metadata(sample_document):
    from audio_transcriptions.domain import ModelRevisions, RunMetadata, StageReuse

    document = replace(
        sample_document,
        run=RunMetadata(0.25, StageReuse(True, True, True, True)),
        model_revisions=ModelRevisions("a" * 40, "b" * 40),
    )
    data = json.loads(render_json(document))
    assert data["run"]["wall_seconds"] == 0.25
    assert all(data["run"]["stage_reuse"].values())
    markdown = render_markdown(document)
    assert "Current invocation:" in markdown
    assert '"wall_seconds": 0.25' in markdown
    for rendered in (render_json(document), markdown):
        assert str(document.options.input_path) not in rendered
        assert "hf_private" not in rendered
        assert '"asr_revision": "' + "a" * 40 in rendered


@pytest.mark.parametrize("wall", [-1, float("inf"), float("nan"), True])
def test_current_run_wall_time_must_be_finite_nonnegative(sample_document, wall):
    from audio_transcriptions.domain import RunMetadata, StageReuse

    document = replace(
        sample_document, run=RunMetadata(wall, StageReuse(True, True, True, True))
    )
    with pytest.raises(ValueError):
        render_json(document)
