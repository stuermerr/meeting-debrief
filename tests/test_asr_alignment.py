"""Stage contracts and concrete WhisperX call boundaries, without model downloads."""

import json
import subprocess
import sys
import wave
import weakref
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from audio_transcriptions.config import TranscribeOptions
from audio_transcriptions.domain import Segment, Word
from audio_transcriptions.stages.alignment import (
    AlignmentResult,
    WhisperXAlignmentAdapter,
    align_transcript,
)
from audio_transcriptions.stages.asr import (
    AsrResult,
    DecodedMedia,
    MediaDecodeError,
    MediaDecoder,
    MediaInfo,
    WhisperXAsrAdapter,
    transcribe_audio,
)


class FakeRuntime:
    def __init__(self) -> None:
        self.media = DecodedMedia(object(), MediaInfo(3.0, "wav", 48000, 2))
        self.decoded: list[Path] = []
        self.loaded_models: list[str] = []
        self.transcription_language = "de"
        self.options: TranscribeOptions | None = None
        self.align_calls = 0
        self.segments = (Segment(0.25, 2.75, "Hallo Welt", "UNKNOWN"),)

    def decode_media(self, path: Path) -> DecodedMedia:
        self.decoded.append(path)
        return self.media

    def transcribe(self, media: DecodedMedia, options: TranscribeOptions) -> AsrResult:
        assert media is self.media
        self.loaded_models.append(options.model_name)
        self.options = options
        return AsrResult(
            options.language or self.transcription_language,
            self.segments,
            options.model_name,
            media.info,
        )

    def align(self, path: Path, asr: AsrResult) -> AlignmentResult:
        self.align_calls += 1
        return AlignmentResult(
            asr.language,
            (replace(asr.segments[0], words=(Word("Hallo", 0.3, 0.8, 0.9),)),),
            "VOXPOPULI_ASR_BASE_10K_DE",
            True,
            asr.media_info,
        )


@pytest.mark.parametrize("language", [None, "de", "en"])
def test_asr_decodes_once_and_preserves_timing(language: Any) -> None:
    runtime = FakeRuntime()
    options = TranscribeOptions(Path("meeting.wav"), language=language)
    result = transcribe_audio(options.input_path, options, runtime)
    assert runtime.decoded == [options.input_path]
    assert result.media_info == MediaInfo(3.0, "wav", 48000, 2)
    assert result.segments == runtime.segments
    assert result.language == (language or "de")
    assert runtime.options == options
    assert runtime.loaded_models == ["large-v3"]
    json.dumps(asdict(result))


def test_unreadable_media_reports_filename_and_decoder_cause() -> None:
    class BrokenRuntime(FakeRuntime):
        def decode_media(self, path: Path) -> DecodedMedia:
            raise RuntimeError("decoder could not find an audio stream")

    options = TranscribeOptions(Path("/private/meeting.bad"))
    with pytest.raises(MediaDecodeError, match="meeting.bad.*audio stream") as caught:
        transcribe_audio(options.input_path, options, BrokenRuntime())
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_other_detected_language_reaches_alignment() -> None:
    runtime = FakeRuntime()
    runtime.transcription_language = "fr"
    options = TranscribeOptions(Path("meeting.wav"))
    asr = transcribe_audio(options.input_path, options, runtime)
    alignment = align_transcript(options.input_path, asr, runtime)
    assert asr.language == alignment.language == "fr"
    assert alignment.aligned
    assert runtime.loaded_models == ["large-v3"]
    assert runtime.align_calls == 1


def test_disabled_alignment_keeps_asr_without_loading_runtime() -> None:
    runtime = FakeRuntime()
    path = Path("meeting.wav")
    asr = transcribe_audio(path, TranscribeOptions(path), runtime)
    result = align_transcript(path, asr, runtime, align=False)
    assert result.segments is asr.segments
    assert result.language == asr.language
    assert result.media_info is asr.media_info
    assert not result.aligned
    assert result.model_id is None
    assert result.warnings == ("alignment_disabled",)
    assert runtime.align_calls == 0


def test_alignment_retains_words() -> None:
    runtime = FakeRuntime()
    path = Path("meeting.wav")
    asr = transcribe_audio(path, TranscribeOptions(path), runtime)
    result = align_transcript(path, asr, runtime)
    assert result.aligned
    assert result.segments[0].words == (Word("Hallo", 0.3, 0.8, 0.9),)


class FakeCuda:
    def is_available(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass

    def reset_peak_memory_stats(self) -> None:
        pass

    def max_memory_allocated(self) -> int:
        return 1024**2

    def max_memory_reserved(self) -> int:
        return 2 * 1024**2


@pytest.fixture
def concrete_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Stub the locked library boundary, retaining no strong model references."""
    import audio_transcriptions.stages.alignment as alignment_module
    import audio_transcriptions.stages.asr as asr_module

    events: list[tuple[str, Any]] = []
    refs: list[weakref.ReferenceType[Any]] = []
    output: dict[str, Any] = {
        "segments": [{"start": 0.25, "end": 2.75, "text": "Hallo Welt"}],
        "language": "de",
    }
    aligned: dict[str, Any] = {
        "segments": [
            {
                "start": 0.3,
                "end": 2.5,
                "text": "Hallo Welt",
                "words": [
                    {"word": "Hallo", "start": 0.3, "end": 0.8, "score": 0.9},
                    {"word": "Welt", "start": 0.9, "end": 2.5, "score": 0.8},
                ],
            }
        ],
    }

    class Model:
        def transcribe(self, audio: object, **kwargs: Any) -> dict[str, Any]:
            events.append(("transcribe", (audio, kwargs)))
            if output.get("failure"):
                raise RuntimeError("inference failed")
            return output

    def load_model(source: str, device: str, **kwargs: Any) -> Model:
        events.append(("load_model", (source, device, kwargs)))
        model = Model()
        refs.append(weakref.ref(model))
        return model

    def load_align_model(language: str, device: str, **kwargs: Any) -> Any:
        events.append(("load_align_model", (language, device, kwargs)))
        model = Model()
        refs.append(weakref.ref(model))
        return model, {"language": language}

    def align(*args: Any, **kwargs: Any) -> dict[str, Any]:
        # Do not record the model argument; cleanup tests must not retain it.
        events.append(("align", (args[0], args[3], args[4], kwargs)))
        if aligned.get("failure"):
            raise RuntimeError("alignment failed")
        return aligned

    modules: dict[str, Any] = {
        "torch": SimpleNamespace(cuda=FakeCuda(), device=lambda name: name),
        "whisperx": SimpleNamespace(
            load_model=load_model, load_align_model=load_align_model, align=align
        ),
        "whisperx.alignment": SimpleNamespace(
            DEFAULT_ALIGN_MODELS_TORCH={
                "de": "VOXPOPULI_ASR_BASE_10K_DE",
                "en": "WAV2VEC2_ASR_BASE_960H",
                "fr": "VOXPOPULI_ASR_BASE_10K_FR",
            },
            DEFAULT_ALIGN_MODELS_HF={},
        ),
        "whisperx.vads.pyannote": SimpleNamespace(
            Pyannote=lambda *args, **kwargs: object()
        ),
        "nltk": SimpleNamespace(
            data=SimpleNamespace(path=[], find=lambda *args, **kwargs: object())
        ),
    }
    for module in (asr_module, alignment_module):
        monkeypatch.setattr(module, "import_module", lambda name: modules[name])
        monkeypatch.setattr(
            module, "release_cuda", lambda: events.append(("release", None))
        )
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    monkeypatch.setattr(
        asr_module, "_offline_asr_snapshot", lambda path, revision=None: snapshot
    )
    (tmp_path / "vad").mkdir()
    (tmp_path / "vad" / "pytorch_model.bin").write_bytes(b"vad")
    (tmp_path / "align").mkdir()
    for name in (
        "wav2vec2_voxpopuli_base_10k_asr_de.pt",
        "wav2vec2_fairseq_base_ls960_asr_ls960.pth",
    ):
        (tmp_path / "align" / name).write_bytes(b"align")
    media = DecodedMedia(object(), MediaInfo(3.0, "wav", 48000, 2))

    class Decoder:
        def decode_media(self, path: Path) -> DecodedMedia:
            return media

    return SimpleNamespace(
        cache=tmp_path,
        events=events,
        refs=refs,
        output=output,
        aligned=aligned,
        decoder=Decoder(),
        media=media,
        snapshot=snapshot,
    )


@pytest.mark.parametrize("language", [None, "de", "en"])
def test_concrete_asr_uses_locked_decoding_api(
    concrete_environment: Any, language: Any
) -> None:
    env = concrete_environment
    runtime = WhisperXAsrAdapter(env.cache, decoder=env.decoder)
    options = TranscribeOptions(Path("meeting.wav"), language=language)
    result = transcribe_audio(options.input_path, options, runtime)
    load = next(value for event, value in env.events if event == "load_model")
    source, device, kwargs = load
    assert source == str(env.snapshot)
    assert device == "cuda"
    assert kwargs["compute_type"] == "float16"
    assert kwargs["asr_options"] == {"beam_size": 5}
    assert kwargs["local_files_only"] is True
    assert kwargs["use_auth_token"] is False
    assert kwargs["download_root"] == str(env.cache / "asr")
    assert (
        "language" not in kwargs if language is None else kwargs["language"] == language
    )
    audio, kwargs = next(v for event, v in env.events if event == "transcribe")
    assert audio is env.media.waveform
    assert kwargs["batch_size"] == 4
    assert (
        "language" not in kwargs if language is None else kwargs["language"] == language
    )
    assert result.model_id == "large-v3"
    assert result.segments == (Segment(0.25, 2.75, "Hallo Welt", "UNKNOWN"),)
    assert result.measurements[0].stage == "asr"
    assert result.measurements[0].peak_allocated_mb == 1.0
    assert env.events[-1][0] == "release"
    assert all(ref() is None for ref in env.refs)


def test_concrete_asr_clamps_tiny_segment_end_padding_to_media_duration(
    concrete_environment: Any,
) -> None:
    env = concrete_environment
    env.output["segments"][0]["end"] = env.media.info.duration_seconds + 0.019

    result = WhisperXAsrAdapter(env.cache, decoder=env.decoder).transcribe(
        env.media, TranscribeOptions(Path("meeting.wav"), language="de")
    )

    assert result.segments[0].end == env.media.info.duration_seconds


def test_concrete_asr_rejects_segment_start_outside_media(
    concrete_environment: Any,
) -> None:
    env = concrete_environment
    env.output["segments"][0]["start"] = env.media.info.duration_seconds + 0.001
    env.output["segments"][0]["end"] = env.media.info.duration_seconds + 0.1

    with pytest.raises(ValueError, match="segment timing"):
        WhisperXAsrAdapter(env.cache, decoder=env.decoder).transcribe(
            env.media, TranscribeOptions(Path("meeting.wav"), language="de")
        )


@pytest.mark.parametrize(
    "language,model_id",
    [
        ("de", "VOXPOPULI_ASR_BASE_10K_DE"),
        ("en", "WAV2VEC2_ASR_BASE_960H"),
        ("fr", "VOXPOPULI_ASR_BASE_10K_FR"),
    ],
)
def test_concrete_alignment_uses_language_and_disables_characters(
    concrete_environment: Any, language: str, model_id: str
) -> None:
    env = concrete_environment
    runtime = WhisperXAlignmentAdapter(env.cache, decoder=env.decoder)
    asr = AsrResult(
        language,
        (Segment(0.25, 2.75, "Hallo Welt", "UNKNOWN"),),
        "large-v3",
        env.media.info,
    )
    result = align_transcript(Path("meeting.wav"), asr, runtime)
    loaded_language, device, kwargs = next(
        v for event, v in env.events if event == "load_align_model"
    )
    assert (loaded_language, device) == (language, "cuda")
    assert kwargs["model_dir"] == str(env.cache / "align")
    assert kwargs["model_cache_only"] is (language in ("de", "en"))
    transcript, audio, device, kwargs = next(
        v for event, v in env.events if event == "align"
    )
    assert transcript == [{"start": 0.25, "end": 2.75, "text": "Hallo Welt"}]
    assert audio is env.media.waveform
    assert device == "cuda"
    assert kwargs["return_char_alignments"] is False
    assert kwargs["interpolate_method"] == "ignore"
    assert result.segments[0].words[0] == Word("Hallo", 0.3, 0.8, 0.9)
    assert result.model_id == model_id
    assert result.aligned and not result.warnings
    assert result.measurements[0].stage == "alignment"
    assert env.events[-1][0] == "release"
    assert all(ref() is None for ref in env.refs)
    json.dumps(asdict(result))


@pytest.mark.parametrize("missing", [{"word": "Welt"}, {"word": "Welt", "start": 1.0}])
def test_unalignable_words_warn_without_inventing_timing(
    concrete_environment: Any, missing: dict[str, object]
) -> None:
    env = concrete_environment
    env.aligned["segments"][0]["words"][1] = missing
    runtime = WhisperXAlignmentAdapter(env.cache, decoder=env.decoder)
    asr = AsrResult(
        "de",
        (Segment(0.25, 2.75, "Hallo Welt", "UNKNOWN"),),
        "large-v3",
        env.media.info,
    )
    result = align_transcript(Path("meeting.wav"), asr, runtime)
    assert result.segments[0].words[1] == Word("Welt")
    assert result.warnings == ("alignment_incomplete",)
    assert not result.aligned


def test_alignment_does_not_silently_drop_unalignable_text(
    concrete_environment: Any,
) -> None:
    env = concrete_environment
    env.aligned["segments"] = []
    runtime = WhisperXAlignmentAdapter(env.cache, decoder=env.decoder)
    asr = AsrResult(
        "de",
        (Segment(0.25, 2.75, "Hallo Welt", "UNKNOWN"),),
        "large-v3",
        env.media.info,
    )
    result = align_transcript(Path("meeting.wav"), asr, runtime)
    assert result.segments == asr.segments
    assert result.warnings == ("alignment_incomplete",)
    assert not result.aligned


@pytest.mark.parametrize("stage", ["asr", "alignment"])
def test_failed_inference_still_releases_cuda(
    concrete_environment: Any, stage: str
) -> None:
    env = concrete_environment
    path = Path("meeting.wav")
    if stage == "asr":
        env.output["failure"] = True
        runtime = WhisperXAsrAdapter(env.cache, decoder=env.decoder)
        with pytest.raises(RuntimeError, match="inference failed"):
            transcribe_audio(path, TranscribeOptions(path), runtime)
    else:
        env.aligned["failure"] = True
        aligner = WhisperXAlignmentAdapter(env.cache, decoder=env.decoder)
        asr = AsrResult(
            "de",
            (Segment(0.25, 2.75, "Hallo Welt", "UNKNOWN"),),
            "large-v3",
            env.media.info,
        )
        with pytest.raises(RuntimeError, match="alignment failed"):
            align_transcript(path, asr, aligner)
    assert env.events[-1][0] == "release"
    assert all(ref() is None for ref in env.refs)


def test_real_media_decoder_probes_once_and_reuses_cpu_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "meeting.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(48000)
        stream.writeframes(b"\x00\x00" * 2 * 48000)
    commands: list[str] = []
    run = subprocess.run

    def record_command(args: list[str], **kwargs: Any) -> Any:
        commands.append(args[0])
        if args[0] == "ffmpeg":
            assert "capture_output" not in kwargs
            assert kwargs["stdout"].fileno() >= 0
        return run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", record_command)
    decoder = MediaDecoder()
    first = decoder.decode_media(path)
    second = decoder.decode_media(path)
    assert first is second
    assert commands == ["ffprobe", "ffmpeg"]
    assert first.info == MediaInfo(1.0, "wav", 48000, 2)
    assert len(first.waveform) == 16000  # type: ignore[arg-type]


def test_stage_imports_do_not_load_ml_libraries() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import audio_transcriptions.stages.asr; "
                "import audio_transcriptions.stages.alignment; "
                "assert not ({'torch', 'whisperx', 'pyannote.audio', 'numpy'} & sys.modules.keys())"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_real_decoder_error_includes_ffprobe_cause(tmp_path: Path) -> None:
    path = tmp_path / "broken.wav"
    path.write_bytes(b"this is not media")
    with pytest.raises(MediaDecodeError, match="broken.wav.*Invalid data") as caught:
        MediaDecoder().decode_media(path)
    assert isinstance(caught.value.__cause__, subprocess.CalledProcessError)


def test_alignment_without_whisperx_default_keeps_asr_timing(concrete_environment: Any) -> None:
    env = concrete_environment
    runtime = WhisperXAlignmentAdapter(env.cache, decoder=env.decoder)
    asr = AsrResult("zz", (Segment(0.25, 2.75, "Hello", "UNKNOWN"),), "large-v3", env.media.info)
    result = align_transcript(Path("meeting.wav"), asr, runtime)
    assert result.warnings == ("alignment_unavailable",)
    assert result.segments is asr.segments
    assert not any(event == "load_align_model" for event, _ in env.events)


@pytest.mark.parametrize(
    "asset", ["vad/pytorch_model.bin", "align/wav2vec2_voxpopuli_base_10k_asr_de.pt"]
)
def test_missing_offline_assets_fail_before_model_loading(
    concrete_environment: Any, asset: str
) -> None:
    from audio_transcriptions.model_assets import ModelPreparationError

    env = concrete_environment
    (env.cache / asset).unlink()
    path = Path("meeting.wav")
    if asset.startswith("vad"):
        runtime = WhisperXAsrAdapter(env.cache, decoder=env.decoder)
        with pytest.raises(ModelPreparationError, match="prepare models"):
            transcribe_audio(path, TranscribeOptions(path), runtime)
    else:
        aligner = WhisperXAlignmentAdapter(env.cache, decoder=env.decoder)
        asr = AsrResult(
            "de",
            (Segment(0.25, 2.75, "Hallo Welt", "UNKNOWN"),),
            "large-v3",
            env.media.info,
        )
        with pytest.raises(ModelPreparationError, match="prepare models"):
            align_transcript(path, asr, aligner)
    assert not env.events


def test_explicit_decoding_options_and_language_override_detection(
    concrete_environment: Any,
) -> None:
    env = concrete_environment
    env.output["language"] = "fr"
    runtime = WhisperXAsrAdapter(env.cache, decoder=env.decoder)
    options = TranscribeOptions(
        Path("meeting.wav"), language="en", batch_size=2, beam_size=7
    )
    result = transcribe_audio(options.input_path, options, runtime)
    _, _, loaded = next(value for event, value in env.events if event == "load_model")
    _, transcribed = next(value for event, value in env.events if event == "transcribe")
    assert loaded["asr_options"] == {"beam_size": 7}
    assert transcribed["batch_size"] == 2
    assert result.language == "en"
    env.output["segments"][0]["text"] = "mutated external dictionary"
    assert result.segments[0].text == "Hallo Welt"


def test_asr_loader_keeps_resolved_revision_when_main_moves(
    concrete_environment,
    prepared_cache,
    monkeypatch,
):
    import shutil

    from audio_transcriptions.model_assets import _offline_asr_snapshot
    from audio_transcriptions.stages import asr as asr_module

    env = concrete_environment
    shutil.copytree(prepared_cache / "asr", env.cache / "asr")
    repository = env.cache / "asr/models--Systran--faster-whisper-large-v3"
    shutil.copytree(
        repository / "snapshots" / ("a" * 40), repository / "snapshots" / ("c" * 40)
    )
    runtime = WhisperXAsrAdapter(env.cache, decoder=env.decoder, revision="a" * 40)
    (repository / "refs/main").write_text("c" * 40)
    monkeypatch.setattr(asr_module, "_offline_asr_snapshot", _offline_asr_snapshot)
    transcribe_audio(
        Path("meeting.wav"), TranscribeOptions(Path("meeting.wav")), runtime
    )
    source, _, _ = next(value for event, value in env.events if event == "load_model")
    assert source == str(repository / "snapshots" / ("a" * 40))
