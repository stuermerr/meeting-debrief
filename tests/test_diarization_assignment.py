"""Diarization library boundary and reproducible interval speaker assignment."""

import json
import subprocess
import sys
import weakref
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from audio_transcriptions.checkpoints import CheckpointStore, StageName
from audio_transcriptions.config import SpeakerConstraints
from audio_transcriptions.domain import (
    DiarizationTurn,
    Segment,
    TranscriptDocument,
    Word,
    validate_transcript,
)
from audio_transcriptions.model_assets import DIARIZATION_MODEL, ModelPreparationError
from audio_transcriptions.stages.alignment import AlignmentResult
from audio_transcriptions.stages.asr import DecodedMedia, MediaInfo
from audio_transcriptions.stages.assignment import assign_speakers
from audio_transcriptions.stages.diarization import (
    DiarizationError,
    DiarizationResult,
    PyannoteDiarizationAdapter,
    diarize_audio,
)


def aligned(*segments: Segment) -> AlignmentResult:
    return AlignmentResult("en", segments, None, True, MediaInfo(10, "wav", 16000, 1))


def diarization(*turns: DiarizationTurn) -> DiarizationResult:
    return DiarizationResult(
        turns, DIARIZATION_MODEL, tuple(sorted({turn.speaker for turn in turns}))
    )


@pytest.fixture
def concrete_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    import audio_transcriptions.stages.diarization as module

    events: list[tuple[str, Any]] = []
    refs: list[weakref.ReferenceType[Any]] = []
    state = {"failure": False, "cuda": True, "missing": False}
    turns = [(1.0, 3.0, "B"), (0.0, 2.0, "A"), (1.0, 2.5, "A")]

    class Annotation:
        def itertracks(self, *, yield_label: bool) -> Any:
            assert yield_label
            for start, end, speaker in turns:
                yield SimpleNamespace(start=start, end=end), "track", speaker

    class Embeddings:
        pass

    class Output:
        def __init__(self) -> None:
            self.speaker_diarization = Annotation()
            self.speaker_embeddings = Embeddings()
            refs.append(weakref.ref(self.speaker_embeddings))

        @property
        def exclusive_speaker_diarization(self) -> None:
            raise AssertionError("Must preserve the original overlapping turns")

    class Pipeline:
        def to(self, device: str) -> None:
            events.append(("device", device))

        def __call__(self, audio: Any, **kwargs: Any) -> Output:
            events.append(("infer", (audio, kwargs)))
            if state["failure"]:
                raise RuntimeError("diarization failed")
            output = Output()
            refs.append(weakref.ref(output))
            return output

    def load(source: str, **kwargs: Any) -> Pipeline | None:
        events.append(("load", (source, kwargs)))
        if state["missing"]:
            return None
        model = Pipeline()
        refs.append(weakref.ref(model))
        return model

    def snapshot_download(model_id: str, **kwargs: Any) -> str:
        events.append(("snapshot", (model_id, kwargs)))
        return str(tmp_path / "snapshot")

    class Cuda:
        def is_available(self) -> bool:
            return state["cuda"]

        def synchronize(self) -> None:
            pass

        def reset_peak_memory_stats(self) -> None:
            pass

        def max_memory_allocated(self) -> int:
            return 1024**2

        def max_memory_reserved(self) -> int:
            return 2 * 1024**2

    class Tensor:
        def unsqueeze(self, dimension: int) -> str:
            assert dimension == 0
            return "mono-tensor"

    modules = {
        "torch": SimpleNamespace(
            cuda=Cuda(), device=lambda device: device, from_numpy=lambda audio: Tensor()
        ),
        "huggingface_hub": SimpleNamespace(snapshot_download=snapshot_download),
        "pyannote.audio": SimpleNamespace(
            Pipeline=SimpleNamespace(from_pretrained=load)
        ),
    }
    monkeypatch.setattr(module, "import_module", lambda name: modules[name])

    def release() -> None:
        assert all(ref() is None for ref in refs)
        events.append(("release", None))

    monkeypatch.setattr(module, "release_cuda", release)
    media = DecodedMedia(object(), MediaInfo(10, "wav", 16000, 1))

    class Decoder:
        def decode_media(self, path: Path) -> DecodedMedia:
            events.append(("decode", path))
            return media

    return SimpleNamespace(
        cache=tmp_path,
        events=events,
        refs=refs,
        state=state,
        turns=turns,
        decoder=Decoder(),
    )


@pytest.mark.parametrize(
    "constraints, expected",
    [
        (SpeakerConstraints(), {}),
        (SpeakerConstraints(num_speakers=4), {"num_speakers": 4}),
        (SpeakerConstraints(min_speakers=2), {"min_speakers": 2}),
        (SpeakerConstraints(max_speakers=7), {"max_speakers": 7}),
        (
            SpeakerConstraints(min_speakers=2, max_speakers=7),
            {"min_speakers": 2, "max_speakers": 7},
        ),
    ],
)
def test_cuda_local_pipeline_and_count_passthrough(
    concrete_environment: Any, constraints: SpeakerConstraints, expected: dict[str, int]
) -> None:
    env = concrete_environment
    runtime = PyannoteDiarizationAdapter(env.cache, decoder=env.decoder)
    result = diarize_audio(Path("meeting.wav"), constraints, runtime)
    assert (
        "snapshot",
        (
            DIARIZATION_MODEL,
            {
                "cache_dir": str(env.cache / "huggingface"),
                "token": False,
                "local_files_only": True,
            },
        ),
    ) in env.events
    assert (
        "load",
        (
            str(env.cache / "snapshot"),
            {
                "token": False,
                "cache_dir": str(env.cache / "huggingface"),
            },
        ),
    ) in env.events
    assert ("device", "cuda") in env.events
    audio, kwargs = next(value for event, value in env.events if event == "infer")
    assert audio == {"waveform": "mono-tensor", "sample_rate": 16000}
    assert kwargs == expected  # no unsupported return_embeddings argument or hook
    assert result.turns == (
        DiarizationTurn(0, 2, "A"),
        DiarizationTurn(1, 2.5, "A"),
        DiarizationTurn(1, 3, "B"),
    )
    assert result.model_id == DIARIZATION_MODEL and result.speakers == ("A", "B")
    assert result.measurements[0].stage == "diarization"
    assert result.measurements[0].peak_allocated_mb == 1.0
    assert env.events[-1][0] == "release"
    assert all(ref() is None for ref in env.refs)
    assert "embedding" not in json.dumps(asdict(result))
    store = CheckpointStore(env.cache / "checkpoints")
    store.save_json(
        StageName.DIARIZATION, "abc", json.loads(json.dumps(asdict(result)))
    )
    assert "embedding" not in store.path_for(StageName.DIARIZATION, "abc").read_text()


@pytest.mark.parametrize("failure", ["failure", "missing"])
def test_failed_diarization_releases_models_and_cuda(
    concrete_environment: Any, failure: str
) -> None:
    env = concrete_environment
    env.state[failure] = True
    runtime = PyannoteDiarizationAdapter(env.cache, decoder=env.decoder)
    with pytest.raises((RuntimeError, ModelPreparationError)):
        diarize_audio(Path("meeting.wav"), SpeakerConstraints(), runtime)
    assert env.events[-1][0] == "release"
    assert all(ref() is None for ref in env.refs)


def test_cuda_required(concrete_environment: Any) -> None:
    env = concrete_environment
    env.state["cuda"] = False
    with pytest.raises(ModelPreparationError, match="CUDA"):
        PyannoteDiarizationAdapter(env.cache, decoder=env.decoder)
    assert not env.events


def test_assignment_sums_per_speaker_and_assigns_words_independently() -> None:
    alignment = aligned(
        Segment(
            0,
            4,
            "one two",
            "UNKNOWN",
            (
                Word("one", 0, 1, 0.9),
                Word("two", 2, 3, 0.8),
            ),
        )
    )
    raw = diarization(
        DiarizationTurn(0, 1, "B"),
        DiarizationTurn(1, 2, "A"),
        DiarizationTurn(2, 3, "A"),
        DiarizationTurn(2, 2.5, "B"),
    )
    segments, speakers, warnings = assign_speakers(alignment, raw)
    assert segments[0].speaker == "A"
    assert tuple(word.speaker for word in segments[0].words) == ("B", "A")
    assert segments[0].words[0].confidence == 0.9
    assert speakers == ("A", "B") and not warnings
    assert alignment.segments[0].speaker == "UNKNOWN"
    assert len(raw.turns) == 4  # overlapping source evidence remains separate


def test_exact_ties_use_lexical_label_and_preserve_chronological_overlap() -> None:
    source = aligned(
        Segment(2, 4, "late", "UNKNOWN"),
        Segment(0, 3, "early", "UNKNOWN", (Word("early", 0, 2),)),
    )
    raw = diarization(DiarizationTurn(0, 4, "B"), DiarizationTurn(0, 4, "A"))
    for turns in (raw.turns, tuple(reversed(raw.turns))):
        segments, speakers, warnings = assign_speakers(
            source, replace(raw, turns=turns)
        )
        assert [(segment.start, segment.end) for segment in segments] == [
            (0, 3),
            (2, 4),
        ]
        assert [segment.speaker for segment in segments] == ["A", "A"]
        assert segments[0].words[0].speaker == "A"
        assert speakers == ("A", "B") and not warnings


@pytest.mark.parametrize("start,end", [(1, 2), (0, 0), (2, 3)])
def test_no_positive_half_open_overlap_is_unknown(start: float, end: float) -> None:
    source = aligned(Segment(start, end, "gap", "OLD", (Word("gap", start, end),)))
    raw = diarization(DiarizationTurn(0, 1, "A"), DiarizationTurn(3, 4, "B"))
    segments, speakers, warnings = assign_speakers(source, raw)
    assert segments[0].speaker == "UNKNOWN"
    assert segments[0].words[0].speaker == "UNKNOWN"
    assert speakers == ("A", "B", "UNKNOWN")
    assert warnings and "unassigned speaker" in warnings[0]


def test_untimed_word_is_unknown_without_inheriting_segment_speaker() -> None:
    source = aligned(Segment(0, 2, "hello", "UNKNOWN", (Word("hello"),)))
    segments, speakers, warnings = assign_speakers(
        source, diarization(DiarizationTurn(0, 2, "A"))
    )
    assert segments[0].speaker == "A" and segments[0].words[0].speaker == "UNKNOWN"
    assert speakers == ("A", "UNKNOWN")
    assert "unassigned speaker" in warnings[0]


def test_empty_diarization_and_empty_transcript() -> None:
    segments, speakers, warnings = assign_speakers(aligned(), diarization())
    assert (segments, speakers, warnings) == ((), (), ())
    segments, speakers, warnings = assign_speakers(
        aligned(Segment(0, 1, "hello", "UNKNOWN")), diarization()
    )
    assert segments[0].speaker == "UNKNOWN" and speakers == ("UNKNOWN",)
    assert "unassigned speaker" in warnings[0]


def test_word_speaker_public_serialization_and_constructor_compatibility(
    sample_document: TranscriptDocument,
) -> None:
    old_word = Word("hello", 0, 1, 0.9)
    assert old_word.speaker is None
    document = replace(
        sample_document, segments=(Segment(0, 1, "hello", "SPEAKER_00", (old_word,)),)
    )
    assert "speaker" not in document.to_dict()["segments"][0]["words"][0]  # type: ignore[index]
    document = replace(
        document,
        segments=(
            replace(
                document.segments[0], words=(replace(old_word, speaker="SPEAKER_01"),)
            ),
        ),
    )
    assert document.to_dict()["segments"][0]["words"][0]["speaker"] == "SPEAKER_01"  # type: ignore[index]


@pytest.mark.parametrize("speaker", ["", " ", "missing"])
def test_invalid_word_speaker_rejected(
    sample_document: TranscriptDocument, speaker: str
) -> None:
    document = replace(
        sample_document,
        segments=(
            Segment(
                0, 1, "hello", "SPEAKER_00", (Word("hello", 0, 1, speaker=speaker),)
            ),
        ),
    )
    with pytest.raises(ValueError, match="speaker"):
        validate_transcript(document)


@pytest.mark.parametrize(
    "turn",
    [(-1, 2, "A"), (2, 1, "A"), (float("nan"), 2, "A"), (0, 2, " ")],
)
def test_invalid_external_turns_fail_without_leaking_raw_output(
    concrete_environment: Any, turn: tuple[float, float, str]
) -> None:
    env = concrete_environment
    env.turns[:] = [turn]
    runtime = PyannoteDiarizationAdapter(env.cache, decoder=env.decoder)
    with pytest.raises(DiarizationError, match="Diarization failed") as caught:
        diarize_audio(Path("meeting.wav"), SpeakerConstraints(), runtime)
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    assert all(ref() is None for ref in env.refs)
    assert env.events[-1][0] == "release"


def test_diarization_crops_padded_output_to_media_support(
    concrete_environment: Any,
) -> None:
    env = concrete_environment
    env.turns[:] = [(9.5, 10.086, "A"), (10.001, 10.1, "B")]

    result = diarize_audio(
        Path("meeting.wav"),
        SpeakerConstraints(min_speakers=2, max_speakers=3),
        PyannoteDiarizationAdapter(env.cache, decoder=env.decoder),
    )

    assert result.turns == (DiarizationTurn(9.5, 10.0, "A"),)
    assert result.speakers == ("A",)


def test_each_invocation_loads_and_releases_a_fresh_pipeline(
    concrete_environment: Any,
) -> None:
    env = concrete_environment
    runtime = PyannoteDiarizationAdapter(env.cache, decoder=env.decoder)
    first = diarize_audio(Path("meeting.wav"), SpeakerConstraints(), runtime)
    env.turns.clear()
    second = diarize_audio(Path("meeting.wav"), SpeakerConstraints(), runtime)
    assert len(first.turns) == 3 and second.turns == () and second.speakers == ()
    assert [event for event, _ in env.events].count("load") == 2
    assert [event for event, _ in env.events].count("release") == 2
    assert all(ref() is None for ref in env.refs)


def test_assignment_warning_survives_public_export(
    sample_document: TranscriptDocument,
) -> None:
    segments, speakers, warnings = assign_speakers(
        aligned(Segment(0, 1, "hello", "UNKNOWN", (Word("hello", 0, 1),))),
        diarization(),
    )
    document = replace(
        sample_document,
        segments=segments,
        speakers=speakers,
        diarization_turns=(),
        warnings=warnings,
    )
    data = document.to_dict()
    assert data["warnings"] == ["Speaker assignment incomplete (unassigned speaker)."]
    assert data["segments"][0]["words"][0]["speaker"] == "UNKNOWN"  # type: ignore[index]


def test_diarization_and_assignment_imports_do_not_load_ml_libraries() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import audio_transcriptions.stages.diarization; "
                "import audio_transcriptions.stages.assignment; "
                "assert not ({'torch', 'whisperx', 'pyannote.audio', 'numpy'} & sys.modules.keys())"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_timed_word_in_gap_does_not_inherit_known_segment_or_nearest_speaker() -> None:
    source = aligned(Segment(0, 4, "in gap", "UNKNOWN", (Word("in gap", 1, 2),)))
    segments, speakers, warnings = assign_speakers(
        source,
        diarization(DiarizationTurn(0, 1, "A"), DiarizationTurn(2, 4, "A")),
    )
    assert segments[0].speaker == "A"
    assert segments[0].words[0].speaker == "UNKNOWN"
    assert speakers == ("A", "UNKNOWN") and warnings == ("unassigned speaker",)


def test_diarization_loader_keeps_resolved_revision_when_main_moves(
    concrete_environment,
    prepared_cache,
):
    import shutil

    env = concrete_environment
    shutil.copytree(prepared_cache / "huggingface", env.cache / "huggingface")
    repository = (
        env.cache / "huggingface/models--pyannote--speaker-diarization-community-1"
    )
    shutil.copytree(
        repository / "snapshots" / ("b" * 40), repository / "snapshots" / ("c" * 40)
    )
    runtime = PyannoteDiarizationAdapter(
        env.cache, decoder=env.decoder, revision="b" * 40
    )
    (repository / "refs/main").write_text("c" * 40)
    diarize_audio(Path("meeting.wav"), SpeakerConstraints(), runtime)
    assert not any(event == "snapshot" for event, _ in env.events)
    source, kwargs = next(value for event, value in env.events if event == "load")
    assert source == str(repository / "snapshots" / ("b" * 40))
    assert kwargs["token"] is False
