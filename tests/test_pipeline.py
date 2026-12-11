"""Pipeline behavior with CPU-only stage doubles and real JSON checkpoints."""

from dataclasses import replace

import pytest

from audio_transcriptions import exporters
from audio_transcriptions.checkpoints import fingerprint_file
from audio_transcriptions.config import ProjectPaths, TranscribeOptions
from audio_transcriptions.domain import DiarizationTurn, Segment, StageMeasurement, Word
from audio_transcriptions.pipeline import (
    PipelineDependencies,
    resolve_output_directory,
    run_transcription,
)
from audio_transcriptions.stages.alignment import AlignmentResult
from audio_transcriptions.stages.asr import AsrResult, DecodedMedia, MediaInfo
from audio_transcriptions.stages.assignment import assign_speakers
from audio_transcriptions.stages.diarization import DiarizationResult


@pytest.fixture
def setup(tmp_path, prepared_cache):
    source = tmp_path / "meeting.wav"
    source.write_bytes(b"first recording")
    paths = ProjectPaths(
        tmp_path,
        tmp_path,
        tmp_path / "outputs",
        tmp_path / "cache",
        prepared_cache,
    )
    events = []
    info = MediaInfo(3.0, "wav", 16000, 1)
    segments = (Segment(0.0, 1.0, "Hello", "UNKNOWN", (Word("Hello", 0.0, 1.0),)),)

    class Runtime:
        fail = False
        language = "en"

        def decode_media(self, path):
            events.append("decode")
            return DecodedMedia(object(), info)

        def transcribe(self, media, options):
            events.extend(("asr", "cleanup_asr"))
            return AsrResult(
                self.language,
                segments,
                "large-v3",
                info,
                measurements=(StageMeasurement("asr", 1.0),),
            )

        def align(self, path, asr):
            events.extend(("alignment", "cleanup_alignment"))
            return AlignmentResult(asr.language, segments, "alignment-en", True, info)

        def diarize(self, path, constraints):
            events.extend(("diarization", "cleanup_diarization"))
            if self.fail:
                raise RuntimeError("inference failed")
            return DiarizationResult(
                (DiarizationTurn(0, 2, "SPEAKER_00"),),
                "pyannote/speaker-diarization-community-1",
                ("SPEAKER_00",),
            )

    def assign(alignment, diarization):
        events.append("assignment")
        return assign_speakers(alignment, diarization)

    def publish(document, directory, pause):
        events.append("export")
        return exporters.publish_outputs(document, directory, pause)

    runtime = Runtime()
    deps = PipelineDependencies(
        asr_runtime=runtime,
        alignment_runtime=runtime,
        diarization_runtime=runtime,
        assign=assign,
        publish=publish,
        dependency_versions={"test": "1"},
    )
    return TranscribeOptions(source), paths, deps, events, runtime


def test_stage_order_cleanup_document_and_identical_reuse(setup):
    options, paths, deps, events, _ = setup
    first = run_transcription(options, paths, deps)
    assert events == [
        "decode",
        "asr",
        "cleanup_asr",
        "alignment",
        "cleanup_alignment",
        "diarization",
        "cleanup_diarization",
        "assignment",
        "export",
    ]
    assert first.document.source.sha256 == fingerprint_file(options.input_path)
    assert first.document.alignment_status == "completed"
    assert first.document.segments[0].speaker == "SPEAKER_00"
    assert first.document.measurements[0].stage == "asr"
    assert not first.reuse.asr
    events.clear()
    second = run_transcription(options, paths, deps)
    assert events == ["export"]
    assert (
        second.reuse.asr
        and second.reuse.alignment
        and second.reuse.diarization
        and second.reuse.assignment
    )
    assert second.document.segments == first.document.segments
    assert second.outputs == first.outputs


def test_detected_language_uses_alignment_and_reuses_checkpoint(setup):
    options, paths, deps, events, runtime = setup
    runtime.language = "fr"
    first = run_transcription(options, paths, deps)
    assert first.document.language == "fr"
    assert first.document.alignment_status == "completed"
    assert "alignment" in events
    events.clear()
    second = run_transcription(options, paths, deps)
    assert second.reuse.asr and second.reuse.alignment
    assert events == ["export"]


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"merge_pause_seconds": 3.0}, ["export"]),
        (
            {"num_speakers": 2},
            ["diarization", "cleanup_diarization", "assignment", "export"],
        ),
        ({"align": False}, ["assignment", "export"]),
        (
            {"force": True},
            [
                "decode",
                "asr",
                "cleanup_asr",
                "alignment",
                "cleanup_alignment",
                "diarization",
                "cleanup_diarization",
                "assignment",
                "export",
            ],
        ),
    ],
)
def test_effective_option_invalidation(setup, change, expected):
    options, paths, deps, events, _ = setup
    run_transcription(options, paths, deps)
    events.clear()
    result = run_transcription(replace(options, **change), paths, deps)
    assert events == expected
    if change.get("align") is False:
        assert result.document.alignment_status == "disabled"
        assert "alignment_disabled" in result.document.warnings
        assert result.reuse.asr and result.reuse.diarization
        assert not result.reuse.alignment and not result.reuse.assignment


def test_enabling_alignment_reuses_asr_and_diarization(setup):
    options, paths, deps, events, _ = setup
    run_transcription(replace(options, align=False), paths, deps)
    events.clear()
    result = run_transcription(options, paths, deps)
    assert events == ["alignment", "cleanup_alignment", "assignment", "export"]
    assert result.reuse.asr and result.reuse.diarization


def test_failure_retains_earlier_checkpoints_and_cause(setup):
    options, paths, deps, events, runtime = setup
    runtime.fail = True
    with pytest.raises(RuntimeError, match="diarization") as error:
        run_transcription(options, paths, deps)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert len(list(paths.cache.rglob("*.json"))) == 2
    runtime.fail = False
    events.clear()
    result = run_transcription(options, paths, deps)
    assert result.reuse.asr and result.reuse.alignment
    assert events == ["diarization", "cleanup_diarization", "assignment", "export"]


def test_changed_source_is_not_published(setup):
    options, paths, deps, _, _ = setup
    original_assign = deps.assign

    def mutate_source(alignment, diarization):
        options.input_path.write_bytes(b"changed while processing")
        return original_assign(alignment, diarization)

    with pytest.raises(RuntimeError, match="assignment") as failure:
        run_transcription(options, paths, replace(deps, assign=mutate_source))
    assert "Source recording changed" in str(failure.value.__cause__)
    assert not list((paths.cache / "assignment").glob("*.json"))
    assert not list(paths.outputs.rglob("*.json"))
    assert not list(paths.outputs.rglob("*.md"))


def test_changed_source_during_asr_is_not_cached(setup):
    options, paths, deps, _, runtime = setup
    original_transcribe = runtime.transcribe

    def mutate_source(media, options):
        options.input_path.write_bytes(b"changed during ASR")
        return original_transcribe(media, options)

    runtime.transcribe = mutate_source
    with pytest.raises(RuntimeError, match="asr") as failure:
        run_transcription(options, paths, deps)
    assert "Source recording changed" in str(failure.value.__cause__)
    assert not list(paths.cache.rglob("*.json"))


def test_same_stem_collision(setup, tmp_path):
    options, paths, deps, _, _ = setup
    first = run_transcription(options, paths, deps)
    other = tmp_path / "other" / "meeting.wav"
    other.parent.mkdir()
    other.write_bytes(b"second recording")
    before = first.outputs.json_path.read_bytes()
    second = run_transcription(replace(options, input_path=other), paths, deps)
    assert first.outputs.json_path.parent == paths.outputs / "meeting"
    assert (
        second.outputs.json_path.parent
        == paths.outputs / f"meeting-{fingerprint_file(other)[:12]}"
    )
    assert first.outputs.json_path.read_bytes() == before
    assert (
        resolve_output_directory(other, fingerprint_file(other), paths.outputs)
        == second.outputs.json_path.parent
    )


@pytest.mark.parametrize("previous", [False, True])
def test_renderer_failure_preserves_pair_and_leaves_no_temporary(
    setup, monkeypatch, previous
):
    options, paths, deps, _, _ = setup
    if previous:
        result = run_transcription(options, paths, deps)
        before = {
            p: p.read_bytes()
            for p in (result.outputs.json_path, result.outputs.markdown_path)
        }
    else:
        before = {}

    def fail(document, merge_pause_seconds=1.5):
        raise ValueError("renderer failed")

    monkeypatch.setattr(exporters, "render_markdown", fail)
    with pytest.raises(RuntimeError, match="export"):
        run_transcription(options, paths, deps)
    assert {
        p: p.read_bytes()
        for p in paths.outputs.rglob("*")
        if p.suffix in (".json", ".md")
    } == before
    assert not list(paths.outputs.rglob("*.tmp"))


@pytest.mark.parametrize(
    "field", ["application_version", "payload_version", "dependency_versions"]
)
def test_version_changes_invalidate_cached_stages(setup, field):
    options, paths, deps, events, _ = setup
    run_transcription(options, paths, deps)
    events.clear()
    value = {"test": "2"} if field == "dependency_versions" else "2"
    result = run_transcription(options, paths, replace(deps, **{field: value}))
    assert not any(
        (
            result.reuse.asr,
            result.reuse.alignment,
            result.reuse.diarization,
            result.reuse.assignment,
        )
    )
    assert "asr" in events and "alignment" in events and "diarization" in events


def test_asr_option_changes_preserve_independent_diarization(setup):
    options, paths, deps, events, _ = setup
    run_transcription(options, paths, deps)
    events.clear()
    result = run_transcription(replace(options, beam_size=8), paths, deps)
    assert result.reuse.diarization
    assert (
        not result.reuse.asr
        and not result.reuse.alignment
        and not result.reuse.assignment
    )
    assert "diarization" not in events


@pytest.mark.parametrize("stage", ["asr", "alignment", "diarization", "assignment"])
def test_ill_typed_checkpoint_is_recomputed(setup, stage):
    import json

    options, paths, deps, events, _ = setup
    run_transcription(options, paths, deps)
    checkpoint = next((paths.cache / stage).glob("*.json"))
    envelope = json.loads(checkpoint.read_text())
    envelope["payload"] = {"segments": "invalid"}
    checkpoint.write_text(json.dumps(envelope))
    events.clear()
    result = run_transcription(options, paths, deps)
    assert getattr(result.reuse, stage) is False
    assert stage in events
    assert result.document.segments[0].text == "Hello"


def test_incomplete_alignment_retains_explicit_status_and_all_warnings(setup):
    options, paths, deps, _, runtime = setup

    class Incomplete:
        def align(self, path, asr):
            return AlignmentResult(
                asr.language,
                asr.segments,
                "alignment-en",
                False,
                asr.media_info,
                ("alignment_incomplete", "private exception hf_secret"),
            )

    result = run_transcription(
        options, paths, replace(deps, alignment_runtime=Incomplete())
    )
    assert result.document.alignment_status == "degraded"
    assert "alignment_incomplete" in result.document.warnings
    assert "private exception" not in result.outputs.json_path.read_text()
    assert "private exception" not in result.outputs.markdown_path.read_text()
    assert runtime is deps.asr_runtime


def test_default_adapters_are_lazy_and_share_one_decoder(setup, monkeypatch):
    from audio_transcriptions import pipeline

    options, paths, deps, _, runtime = setup
    decoders = []

    def adapter(cache_dir, *, decoder, revision=None):
        assert cache_dir == paths.models
        decoders.append(decoder)
        return runtime

    monkeypatch.setattr(pipeline, "WhisperXAsrAdapter", adapter)
    monkeypatch.setattr(pipeline, "WhisperXAlignmentAdapter", adapter)
    monkeypatch.setattr(pipeline, "PyannoteDiarizationAdapter", adapter)
    defaults = replace(
        deps, asr_runtime=None, alignment_runtime=None, diarization_runtime=None
    )
    run_transcription(options, paths, defaults)
    assert len(decoders) == 3
    assert decoders[0] is decoders[1] is decoders[2]
    decoders.clear()
    run_transcription(options, paths, defaults)
    assert decoders == []


def test_disabled_alignment_does_not_construct_default_adapter(setup, monkeypatch):
    from audio_transcriptions import pipeline

    options, paths, deps, _, _ = setup

    def forbidden(*args, **kwargs):
        raise AssertionError("Disabled alignment initialized CUDA")

    monkeypatch.setattr(pipeline, "WhisperXAlignmentAdapter", forbidden)
    result = run_transcription(
        replace(options, align=False), paths, replace(deps, alignment_runtime=None)
    )
    assert result.document.alignment_status == "disabled"


@pytest.mark.parametrize("pause", [-1.0, float("nan"), float("inf")])
def test_invalid_formatting_option_fails_before_inference(setup, pause):
    options, paths, deps, events, _ = setup
    with pytest.raises(ValueError, match="merge_pause_seconds"):
        run_transcription(replace(options, merge_pause_seconds=pause), paths, deps)
    assert events == []


def test_source_byte_change_invalidates_every_stage_and_preserves_previous_outputs(
    setup,
):
    options, paths, deps, events, _ = setup
    first = run_transcription(options, paths, deps)
    before = first.outputs.json_path.read_bytes()
    options.input_path.write_bytes(b"changed recording")
    events.clear()
    second = run_transcription(options, paths, deps)
    assert not any(
        (
            second.reuse.asr,
            second.reuse.alignment,
            second.reuse.diarization,
            second.reuse.assignment,
        )
    )
    assert first.outputs.json_path.read_bytes() == before
    assert second.outputs.json_path.parent != first.outputs.json_path.parent


@pytest.mark.parametrize(
    "stage,field,value",
    [
        ("asr", "model_id", "/private/models"),
        ("alignment", "language", "de"),
        (
            "diarization",
            "turns",
            [{"start": 0.0, "end": 10.0, "speaker": "SPEAKER_00"}],
        ),
        ("assignment", "speakers", ["WRONG"]),
    ],
)
def test_inconsistent_checkpoint_is_recomputed(setup, stage, field, value):
    import json

    options, paths, deps, events, _ = setup
    run_transcription(options, paths, deps)
    checkpoint = next((paths.cache / stage).glob("*.json"))
    envelope = json.loads(checkpoint.read_text())
    envelope["payload"][field] = value
    checkpoint.write_text(json.dumps(envelope))
    events.clear()
    result = run_transcription(options, paths, deps)
    assert not getattr(result.reuse, stage)
    assert stage in events


def test_unknown_existing_output_directory_is_preserved(tmp_path):
    existing = tmp_path / "meeting"
    existing.mkdir()
    previous = existing / "meeting.json"
    previous.write_bytes(b"unowned output")
    chosen = resolve_output_directory(tmp_path / "meeting.wav", "a" * 64, tmp_path)
    assert chosen.name == "meeting-aaaaaaaaaaaa"
    assert previous.read_bytes() == b"unowned output"


def test_completed_alignment_checkpoint_without_model_is_recomputed(setup):
    import json

    options, paths, deps, events, _ = setup
    run_transcription(options, paths, deps)
    checkpoint = next((paths.cache / "alignment").glob("*.json"))
    envelope = json.loads(checkpoint.read_text())
    assert envelope["payload"]["aligned"] is True
    envelope["payload"]["model_id"] = None
    checkpoint.write_text(json.dumps(envelope))
    events.clear()

    result = run_transcription(options, paths, deps)

    assert result.reuse.alignment is False
    assert events == ["alignment", "cleanup_alignment", "export"]
    assert result.reuse.asr and result.reuse.diarization and result.reuse.assignment
    assert result.document.alignment_status == "completed"
    assert result.document.alignment_model == "alignment-en"
    assert json.loads(checkpoint.read_text())["payload"]["model_id"] == "alignment-en"


@pytest.mark.parametrize("stage", ["asr", "diarization"])
def test_changed_cached_model_revision_invalidates_only_dependents(setup, stage):
    import json
    import shutil

    options, paths, deps, events, _ = setup
    first = run_transcription(options, paths, deps)
    repository = paths.models / (
        "asr/models--Systran--faster-whisper-large-v3"
        if stage == "asr"
        else "huggingface/models--pyannote--speaker-diarization-community-1"
    )
    ref = repository / "refs/main"
    shutil.copytree(
        repository / "snapshots" / ref.read_text(),
        repository / "snapshots" / ("c" * 40),
    )
    ref.write_text("c" * 40)
    events.clear()
    second = run_transcription(options, paths, deps)
    assert not getattr(second.reuse, stage)
    assert not second.reuse.assignment
    assert second.reuse.diarization == (stage == "asr")
    assert second.reuse.asr == (stage == "diarization")
    assert second.reuse.alignment == (stage == "diarization")
    assert first.document.segments == second.document.segments
    data = json.loads(second.outputs.json_path.read_text())
    assert data["models"][f"{stage}_revision"] == "c" * 40
    assert str(paths.models) not in second.outputs.json_path.read_text()


def test_output_reservation_and_publication_hold_process_lock(setup):
    import fcntl
    import os

    options, paths, deps, _, _ = setup
    original = deps.publish

    def publish(document, directory, pause):
        descriptor = os.open(paths.outputs, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(descriptor)
        return original(document, directory, pause)

    run_transcription(options, paths, replace(deps, publish=publish))


def test_current_run_wall_and_reuse_are_distinct_from_cached_measurements(setup):
    import json

    options, paths, deps, _, _ = setup
    ticks = iter((10.0, 22.0, 30.0, 30.25))
    deps = replace(deps, clock=lambda: next(ticks))
    first = run_transcription(options, paths, deps)
    first_data = json.loads(first.outputs.json_path.read_text())
    second = run_transcription(options, paths, deps)
    second_data = json.loads(second.outputs.json_path.read_text())
    assert first_data["run"]["wall_seconds"] == 12
    assert second_data["run"]["wall_seconds"] == 0.25
    assert first_data["run"]["stage_reuse"] == dict.fromkeys(
        ("asr", "alignment", "diarization", "assignment"), False
    )
    assert all(second_data["run"]["stage_reuse"].values())
    assert "publication" in second_data["run"]["wall_time_basis"]
    assert first_data["measurements"] == second_data["measurements"]
    assert second_data["measurements"][0]["elapsed_seconds"] == 1


def test_legacy_checkpoint_without_immutable_model_identity_is_recomputed(setup):
    import json

    from audio_transcriptions.checkpoints import StageName, make_stage_key

    options, paths, deps, events, _ = setup
    run_transcription(options, paths, deps)
    checkpoint = next((paths.cache / "asr").glob("*.json"))
    envelope = json.loads(checkpoint.read_text())
    envelope["key"] = make_stage_key(
        StageName.ASR,
        fingerprint_file(options.input_path),
        {
            "language": options.language,
            "batch_size": options.batch_size,
            "beam_size": options.beam_size,
            "compute_type": options.compute_type,
        },
        {"asr": options.model_name},
        deps.dependency_versions,
        deps.application_version,
        deps.payload_version,
    )
    legacy = checkpoint.with_name(envelope["key"] + ".json")
    checkpoint.rename(legacy)
    legacy.write_text(json.dumps(envelope))
    events.clear()
    result = run_transcription(options, paths, deps)
    assert not result.reuse.asr
    assert "asr" in events
