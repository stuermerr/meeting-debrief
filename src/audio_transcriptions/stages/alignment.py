"""Optional forced alignment using prepared German/English assets."""

from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

from audio_transcriptions.domain import Segment, StageMeasurement
from audio_transcriptions.measurements import measure_stage, release_cuda
from audio_transcriptions.model_assets import (
    _ALIGNMENT_CHECKPOINTS,
    _NLTK_LANGUAGES,
    ModelPreparationError,
    _configure_environment,
)
from audio_transcriptions.stages.asr import (
    AsrResult,
    MediaDecoder,
    MediaDecoderRuntime,
    MediaInfo,
    _segments_from_whisperx,
)


@dataclass(frozen=True)
class AlignmentResult:
    language: str
    segments: tuple[Segment, ...]
    model_id: str | None
    aligned: bool
    media_info: MediaInfo
    warnings: tuple[str, ...] = ()
    measurements: tuple[StageMeasurement, ...] = ()


class WhisperXAlignmentRuntime(Protocol):
    def align(self, path: Path, asr: AsrResult) -> AlignmentResult: ...


def align_transcript(
    path: Path, asr: AsrResult, runtime: WhisperXAlignmentRuntime, *, align: bool = True
) -> AlignmentResult:
    """Pass align=options.align; disabled alignment never touches the runtime.

    aligned=False also describes incomplete alignment; warnings distinguish it
    from disabled alignment while keeping valid word/segment timing available.
    """
    if not align:
        return AlignmentResult(
            asr.language,
            asr.segments,
            None,
            False,
            asr.media_info,
            warnings=("alignment_disabled",),
        )
    return runtime.align(path, asr)


def _text(segments: tuple[Segment, ...]) -> str:
    return " ".join(" ".join(segment.text for segment in segments).split())


class WhisperXAlignmentAdapter:
    """All version-sensitive alignment calls, with a stage-local CUDA model."""

    def __init__(
        self, cache_dir: Path, *, decoder: MediaDecoderRuntime | None = None
    ) -> None:
        self._cache_dir = cache_dir.expanduser().resolve()
        _configure_environment(self._cache_dir, offline=False)
        self._torch: Any = import_module("torch")
        if not self._torch.cuda.is_available():
            raise ModelPreparationError("CUDA is required for alignment.")
        self._whisperx: Any = import_module("whisperx")
        self._nltk: Any = import_module("nltk")
        self._decoder = decoder if decoder is not None else MediaDecoder()

    def align(self, path: Path, asr: AsrResult) -> AlignmentResult:
        language = asr.language
        align_module = import_module("whisperx.alignment")
        model_id = (
            align_module.DEFAULT_ALIGN_MODELS_TORCH.get(language)
            or align_module.DEFAULT_ALIGN_MODELS_HF.get(language)
        )
        if model_id is None:
            return AlignmentResult(
                language,
                asr.segments,
                None,
                False,
                asr.media_info,
                warnings=("alignment_unavailable",),
            )
        alignment_dir = self._cache_dir / "align"
        # The prepared German/English models remain offline. WhisperX downloads
        # its default aligner for another language on first use.
        prepared = language in _ALIGNMENT_CHECKPOINTS
        if prepared and not (alignment_dir / _ALIGNMENT_CHECKPOINTS[language]).is_file():
            raise ModelPreparationError(
                "Local alignment assets are missing; prepare models."
            )
        nltk_dir = str(self._cache_dir / "nltk")
        if nltk_dir not in self._nltk.data.path:
            self._nltk.data.path.insert(0, nltk_dir)
        if prepared:
            try:
                self._nltk.data.find(
                    f"tokenizers/punkt_tab/{_NLTK_LANGUAGES[language]}/", paths=[nltk_dir]
                )
            except LookupError:
                raise ModelPreparationError(
                    "Local alignment sentence data is missing; prepare models."
                ) from None
        media = self._decoder.decode_media(path)

        def infer() -> AlignmentResult:
            model = metadata = None
            try:
                try:
                    model, metadata = self._whisperx.load_align_model(
                        language,
                        "cuda",
                        model_dir=str(alignment_dir),
                        model_cache_only=prepared,
                    )
                except Exception:  # noqa: BLE001 - sanitize external loader errors
                    raise ModelPreparationError(
                        "Alignment model unavailable; check network access for a new language."
                    ) from None
                raw = self._whisperx.align(
                    [
                        {
                            "start": segment.start,
                            "end": segment.end,
                            "text": segment.text,
                        }
                        for segment in asr.segments
                    ],
                    model,
                    metadata,
                    media.waveform,
                    "cuda",
                    interpolate_method="ignore",
                    return_char_alignments=False,
                )
                try:
                    segments = _segments_from_whisperx(
                        raw["segments"], media.info.duration_seconds
                    )
                except ValueError:
                    segments = asr.segments
                # WhisperX can drop whole unalignable sentences during grouping.
                # Preserve all ASR text/timing if alignment lost any source text.
                if _text(segments) != _text(asr.segments):
                    segments = asr.segments
                incomplete = any(
                    segment.text.strip()
                    and (
                        not segment.words
                        or any(word.start is None for word in segment.words)
                    )
                    for segment in segments
                )
                return AlignmentResult(
                    language,
                    segments,
                    model_id,
                    not incomplete,
                    asr.media_info,
                    warnings=("alignment_incomplete",) if incomplete else (),
                )
            finally:
                del model, metadata

        try:
            result, measurement = measure_stage("alignment", infer, self._torch.cuda)
            return replace(result, measurements=(measurement,))
        finally:
            release_cuda()
