"""Local media decoding and the locked WhisperX transcription boundary."""

import json
import math
import subprocess
import tempfile
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

from audio_transcriptions.config import TranscribeOptions
from audio_transcriptions.domain import Segment, StageMeasurement, Word
from audio_transcriptions.measurements import measure_stage, release_cuda
from audio_transcriptions.model_assets import (
    ASR_MODEL,
    ModelPreparationError,
    _configure_environment,
    _offline_asr_snapshot,
)


class MediaDecodeError(RuntimeError):
    """The source could not be probed or decoded into an audio waveform."""


@dataclass(frozen=True)
class MediaInfo:
    duration_seconds: float
    format_name: str
    sample_rate: int
    channels: int


@dataclass(frozen=True)
class DecodedMedia:
    """CPU-only waveform at 16 kHz mono; excluded from checkpoint results."""

    waveform: object
    info: MediaInfo


@dataclass(frozen=True)
class AsrResult:
    language: str
    segments: tuple[Segment, ...]
    model_id: str
    media_info: MediaInfo
    warnings: tuple[str, ...] = ()
    measurements: tuple[StageMeasurement, ...] = ()


class MediaDecoderRuntime(Protocol):
    def decode_media(self, path: Path) -> DecodedMedia: ...


class WhisperXAsrRuntime(MediaDecoderRuntime, Protocol):
    """The stage consumes only typed data, never a WhisperX dictionary/model."""

    def transcribe(
        self, media: DecodedMedia, options: TranscribeOptions
    ) -> AsrResult: ...


def _decode_error(path: Path, cause: Exception) -> MediaDecodeError:
    detail = str(cause)
    if isinstance(cause, subprocess.CalledProcessError) and cause.stderr:
        detail = (
            cause.stderr.decode("utf-8", errors="replace")
            if isinstance(cause.stderr, bytes)
            else cause.stderr
        ).strip()
    return MediaDecodeError(f"Could not decode {path.name}: {detail}")


class MediaDecoder:
    """Probe once and decode once, retaining at most one source's CPU audio.

    Inject the same instance into ASR/alignment runtimes to reuse decoded media.
    Source identity includes stat information so changed files are decoded again.
    Nothing here initializes CUDA or imports WhisperX.
    """

    def __init__(self) -> None:
        self._identity: tuple[Path, int, int, int] | None = None
        self._media: DecodedMedia | None = None

    def decode_media(self, path: Path) -> DecodedMedia:
        try:
            source = path.expanduser().resolve()
            stat = source.stat()
            identity = (source, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if identity == self._identity and self._media is not None:
                return self._media
            # Evict the previous waveform before allocating another recording.
            self._identity = self._media = None
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=sample_rate,channels:format=format_name",
                    "-of",
                    "json",
                    str(source),
                ],
                capture_output=True,
                check=True,
            )
            metadata = json.loads(probe.stdout)
            stream = metadata["streams"][0]
            sample_rate, channels = int(stream["sample_rate"]), int(stream["channels"])
            if sample_rate <= 0 or channels <= 0:
                raise ValueError("audio sample rate and channel count must be positive")
            numpy: Any = import_module("numpy")
            # Keep ffmpeg's raw PCM on disk while it runs.  Capturing stdout and
            # then converting it would briefly hold both a full byte buffer and a
            # second float32 copy, which is needlessly expensive for long meetings.
            with tempfile.TemporaryFile() as decoded:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-threads",
                        "0",
                        "-i",
                        str(source),
                        "-map",
                        "0:a:0",
                        "-f",
                        "s16le",
                        "-ac",
                        "1",
                        "-acodec",
                        "pcm_s16le",
                        "-ar",
                        "16000",
                        "-",
                    ],
                    stdout=decoded,
                    stderr=subprocess.PIPE,
                    check=True,
                )
                samples = decoded.tell() // 2
                decoded.seek(0)
                waveform = numpy.empty(samples, dtype="float32")
                for offset in range(0, samples, 1024 * 1024):
                    chunk = numpy.fromfile(
                        decoded, dtype="<i2", count=min(1024 * 1024, samples - offset)
                    )
                    waveform[offset : offset + len(chunk)] = chunk
            waveform /= 32768.0
            if len(waveform) == 0:
                raise ValueError("audio stream contains no decodable samples")
            info = MediaInfo(
                len(waveform) / 16000,
                str(metadata["format"]["format_name"]),
                sample_rate,
                channels,
            )
            self._identity, self._media = identity, DecodedMedia(waveform, info)
            return self._media
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            KeyError,
            IndexError,
        ) as e:
            raise _decode_error(path, e) from e


def transcribe_audio(
    path: Path, options: TranscribeOptions, runtime: WhisperXAsrRuntime
) -> AsrResult:
    """Decode/probe once and preserve WhisperX's detected or selected language."""
    try:
        media = runtime.decode_media(path)
    except MediaDecodeError:
        raise
    except Exception as e:
        raise _decode_error(path, e) from e
    result = runtime.transcribe(media, options)
    language = options.language or result.language
    return replace(result, language=language)


def _number(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _segments_from_whisperx(raw: Any, duration_seconds: float) -> tuple[Segment, ...]:
    """Copy primitive values immediately; never expose dictionary references."""
    segments = []
    for item in raw:
        start, end = _number(item["start"]), _number(item["end"])
        if start is None or end is None or not 0 <= start <= end:
            raise ValueError("WhisperX returned invalid segment timing")
        if start > duration_seconds:
            raise ValueError("WhisperX returned invalid segment timing")
        # WhisperX copies the midpoint of pyannote's final padded VAD frame.
        # Intersect that external interval with the samples actually decoded.
        end = min(end, duration_seconds)
        words = []
        previous = start
        for word in item.get("words", ()):
            word_start, word_end = _number(word.get("start")), _number(word.get("end"))
            if (
                word_start is None
                or word_end is None
                or not previous <= word_start <= word_end <= end
            ):
                word_start = word_end = None
            else:
                previous = word_start
            confidence = _number(word.get("score"))
            if confidence is not None and not 0 <= confidence <= 1:
                confidence = None
            words.append(Word(str(word["word"]), word_start, word_end, confidence))
        segments.append(Segment(start, end, str(item["text"]), "UNKNOWN", tuple(words)))
    return tuple(segments)


class WhisperXAsrAdapter:
    """Offline CUDA ASR, dropping model/VAD references after every invocation."""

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
            raise ModelPreparationError("CUDA is required for transcription.")
        self._whisperx: Any = import_module("whisperx")
        self._decoder = decoder if decoder is not None else MediaDecoder()

    def decode_media(self, path: Path) -> DecodedMedia:
        return self._decoder.decode_media(path)

    def transcribe(self, media: DecodedMedia, options: TranscribeOptions) -> AsrResult:
        if options.model_name != ASR_MODEL:
            raise ValueError(f"Only the prepared ASR model {ASR_MODEL} is supported.")
        snapshot = _offline_asr_snapshot(self._cache_dir, self._revision)
        vad_file = self._cache_dir / "vad" / "pytorch_model.bin"
        if not vad_file.is_file():
            raise ModelPreparationError("Local VAD assets are missing; prepare models.")

        def infer() -> AsrResult:
            model = vad = None
            try:
                vad = import_module("whisperx.vads.pyannote").Pyannote(
                    self._torch.device("cuda"),
                    model_fp=str(vad_file),
                    vad_onset=0.5,
                    vad_offset=0.363,
                    chunk_size=30,
                )
                language = (
                    {} if options.language is None else {"language": options.language}
                )
                model = self._whisperx.load_model(
                    str(snapshot),
                    "cuda",
                    compute_type=options.compute_type,
                    asr_options={"beam_size": options.beam_size},
                    download_root=str(self._cache_dir / "asr"),
                    local_files_only=True,
                    use_auth_token=False,
                    vad_model=vad,
                    **language,
                )
                raw = model.transcribe(
                    media.waveform, batch_size=options.batch_size, **language
                )
                return AsrResult(
                    options.language or str(raw["language"]),
                    _segments_from_whisperx(
                        raw["segments"], media.info.duration_seconds
                    ),
                    ASR_MODEL,
                    media.info,
                )
            finally:
                del model, vad

        try:
            result, measurement = measure_stage("asr", infer, self._torch.cuda)
            return replace(result, measurements=(measurement,))
        finally:
            release_cuda()
