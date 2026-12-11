"""Sequential, resumable orchestration with independent inference checkpoints."""

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import TypeVar, cast

from audio_transcriptions.checkpoints import (
    CheckpointStore,
    StageName,
    fingerprint_file,
    make_stage_key,
)
from audio_transcriptions.config import (
    ProjectPaths,
    SpeakerConstraints,
    TranscribeOptions,
)
from audio_transcriptions.domain import (
    DiarizationTurn,
    ModelRevisions,
    OutputPaths,
    RunMetadata,
    Segment,
    SourceInfo,
    StageMeasurement,
    StageReuse,
    TranscriptDocument,
    Word,
    _validate_model_identifier,
    validate_transcript,
)
from audio_transcriptions.exporters import output_lock, publish_outputs
from audio_transcriptions.model_assets import (
    DIARIZATION_MODEL,
    resolve_model_revisions,
)
from audio_transcriptions.stages.alignment import (
    AlignmentResult,
    WhisperXAlignmentAdapter,
    WhisperXAlignmentRuntime,
    align_transcript,
)
from audio_transcriptions.stages.asr import (
    AsrResult,
    MediaDecoder,
    MediaInfo,
    WhisperXAsrAdapter,
    WhisperXAsrRuntime,
    transcribe_audio,
)
from audio_transcriptions.stages.assignment import assign_speakers
from audio_transcriptions.stages.diarization import (
    DiarizationResult,
    DiarizationRuntime,
    PyannoteDiarizationAdapter,
    diarize_audio,
)

Assignment = tuple[tuple[Segment, ...], tuple[str, ...], tuple[str, ...]]
T = TypeVar("T")
APPLICATION_VERSION = "0.1.0"
PAYLOAD_VERSION = "1"


def _versions() -> Mapping[str, str]:
    result = {}
    for package in ("whisperx", "torch", "ctranslate2", "pyannote-audio"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "unavailable"
    return result


@dataclass(frozen=True)
class PipelineDependencies:
    """Inject CPU-testable boundaries; omitted adapters are built only on a miss.

    Runtime adapters own model lifetime, synchronized measurement and CUDA cleanup
    in finally blocks. The default adapters share a single CPU MediaDecoder.
    """

    asr_runtime: WhisperXAsrRuntime | None = None
    alignment_runtime: WhisperXAlignmentRuntime | None = None
    diarization_runtime: DiarizationRuntime | None = None
    assign: Callable[[AlignmentResult, DiarizationResult], Assignment] = assign_speakers
    publish: Callable[[TranscriptDocument, Path, float], OutputPaths] = publish_outputs
    dependency_versions: Mapping[str, str] = field(default_factory=_versions)
    application_version: str = APPLICATION_VERSION
    payload_version: str = PAYLOAD_VERSION
    model_revisions: ModelRevisions | None = None
    clock: Callable[[], float] = perf_counter
    started_at: float | None = None
    now: Callable[[], datetime] = lambda: datetime.now(UTC)


@dataclass(frozen=True)
class RunResult:
    document: TranscriptDocument
    outputs: OutputPaths
    reuse: StageReuse


def resolve_output_directory(
    source: Path, fingerprint: str, outputs_root: Path
) -> Path:
    """Reserve a stable directory by full source identity, preserving collisions.

    A private ownership marker survives failed rendering and avoids treating an
    empty directory from a failed first run as belonging to another recording.
    The pipeline holds the output-root lock across reservation and publication.
    Unknown existing directories are never claimed or replaced.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("fingerprint must be a lowercase SHA-256 digest")
    for suffix in ("", *(f"-{fingerprint[:n]}" for n in range(12, 65, 4))):
        directory = outputs_root / f"{source.stem}{suffix}"
        marker = directory / ".source-sha256"
        if directory.exists():
            if marker.is_file() and marker.read_text(encoding="ascii") == fingerprint:
                return directory
            continue
        directory.mkdir(parents=True)
        marker.write_text(fingerprint, encoding="ascii")
        return directory
    raise FileExistsError("No unused output directory for this source fingerprint")


# Only explicit primitive fields are reconstructed. No imports, models, waveforms,
# Python type tags or pickle data are accepted from a private checkpoint.
def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError("expected JSON object")
    return cast(dict[str, object], value)


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise TypeError("expected JSON array")
    return cast(list[object], value)


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("expected string")
    return value


def _model(value: object) -> str:
    identifier = _text(value)
    _validate_model_identifier(identifier)
    return identifier


def _number(value: object) -> float:
    if type(value) not in (int, float):
        raise ValueError("expected finite nonnegative number")
    number = float(cast(float, value))
    if not math.isfinite(number) or number < 0:
        raise ValueError("expected finite nonnegative number")
    return number


def _optional_number(value: object) -> float | None:
    return None if value is None else _number(value)


def _texts(value: object) -> tuple[str, ...]:
    return tuple(_text(item) for item in _list(value))


def _media(value: object) -> MediaInfo:
    data = _object(value)
    rate, channels = data["sample_rate"], data["channels"]
    if type(rate) is not int or type(channels) is not int or rate <= 0 or channels <= 0:
        raise ValueError("invalid media metadata")
    return MediaInfo(
        _number(data["duration_seconds"]), _text(data["format_name"]), rate, channels
    )


def _measurements(value: object) -> tuple[StageMeasurement, ...]:
    result = []
    for item in _list(value):
        data = _object(item)
        stage = _text(data["stage"])
        if not stage.strip():
            raise ValueError("empty measurement stage")
        result.append(
            StageMeasurement(
                stage,
                _number(data["elapsed_seconds"]),
                _optional_number(data["peak_allocated_mb"]),
                _optional_number(data["peak_reserved_mb"]),
            )
        )
    return tuple(result)


def _segments(value: object) -> tuple[Segment, ...]:
    result = []
    previous = 0.0
    for item in _list(value):
        data = _object(item)
        start, end = _number(data["start"]), _number(data["end"])
        speaker = _text(data["speaker"])
        if not previous <= start <= end or not speaker.strip():
            raise ValueError("invalid segment")
        previous = start
        words = []
        previous_word = start
        for item_word in _list(data["words"]):
            word = _object(item_word)
            ws, we = _optional_number(word["start"]), _optional_number(word["end"])
            confidence = _optional_number(word["confidence"])
            label = None if word["speaker"] is None else _text(word["speaker"])
            if (
                (ws is None) != (we is None)
                or (confidence is not None and confidence > 1)
                or (label is not None and not label.strip())
            ):
                raise ValueError("invalid word")
            if ws is not None and we is not None:
                if not previous_word <= ws <= we <= end:
                    raise ValueError("invalid word interval")
                previous_word = ws
            words.append(Word(_text(word["text"]), ws, we, confidence, label))
        result.append(Segment(start, end, _text(data["text"]), speaker, tuple(words)))
    return tuple(result)


def _asr(data: dict[str, object]) -> AsrResult:
    result = AsrResult(
        _text(data["language"]),
        _segments(data["segments"]),
        _model(data["model_id"]),
        _media(data["media_info"]),
        _texts(data["warnings"]),
        _measurements(data["measurements"]),
    )
    if not re.fullmatch(r"[a-z]{2,3}", result.language) or any(
        s.end > result.media_info.duration_seconds for s in result.segments
    ):
        raise ValueError("invalid ASR result")
    return result


def _alignment(data: dict[str, object]) -> AlignmentResult:
    aligned, model = data["aligned"], data["model_id"]
    if type(aligned) is not bool or (aligned and model is None):
        raise ValueError("completed alignment requires a model identifier")
    result = AlignmentResult(
        _text(data["language"]),
        _segments(data["segments"]),
        None if model is None else _model(model),
        aligned,
        _media(data["media_info"]),
        _texts(data["warnings"]),
        _measurements(data["measurements"]),
    )
    if not re.fullmatch(r"[a-z]{2,3}", result.language) or any(
        s.end > result.media_info.duration_seconds for s in result.segments
    ):
        raise ValueError("invalid alignment result")
    return result


def _diarization(data: dict[str, object]) -> DiarizationResult:
    turns = []
    previous = 0.0
    speakers = _texts(data["speakers"])
    if len(set(speakers)) != len(speakers) or any(not s.strip() for s in speakers):
        raise ValueError("invalid speakers")
    for item in _list(data["turns"]):
        turn = _object(item)
        start, end, speaker = (
            _number(turn["start"]),
            _number(turn["end"]),
            _text(turn["speaker"]),
        )
        if not previous <= start <= end or speaker not in speakers:
            raise ValueError("invalid diarization turn")
        previous = start
        turns.append(DiarizationTurn(start, end, speaker))
    return DiarizationResult(
        tuple(turns),
        _model(data["model_id"]),
        speakers,
        _measurements(data["measurements"]),
    )


def _assignment(data: dict[str, object]) -> Assignment:
    segments, speakers, warnings = (
        _segments(data["segments"]),
        _texts(data["speakers"]),
        _texts(data["warnings"]),
    )
    if len(set(speakers)) != len(speakers) or any(not s.strip() for s in speakers):
        raise ValueError("invalid assigned speakers")
    if any(
        s.speaker not in speakers
        or any(w.speaker is not None and w.speaker not in speakers for w in s.words)
        for s in segments
    ):
        raise ValueError("unknown assigned speaker")
    return segments, speakers, warnings


def _payload(
    value: AsrResult | AlignmentResult | DiarizationResult | Assignment,
) -> dict[str, object]:
    raw: dict[str, object]
    if isinstance(value, tuple):
        raw = {
            "segments": [asdict(segment) for segment in value[0]],
            "speakers": value[1],
            "warnings": value[2],
        }
    else:
        raw = asdict(value)
    # dataclasses.asdict preserves tuples; the JSON round trip produces arrays.
    return _object(cast(object, json.loads(json.dumps(raw, allow_nan=False))))


def _checkpointed(
    store: CheckpointStore,
    stage: StageName,
    key: str,
    force: bool,
    decode: Callable[[dict[str, object]], T],
    operation: Callable[[], T],
    encode: Callable[[T], dict[str, object]],
) -> tuple[T, bool]:
    if not force:
        payload = store.load_json(stage, key)
        if payload is not None:
            try:
                return decode(payload), True
            except (ValueError, TypeError, KeyError, OverflowError):
                pass  # Structurally valid envelopes may contain unusable payloads.
    result = operation()
    payload = encode(result)
    decode(payload)  # Never save an incomplete or ill-typed stage result.
    store.save_json(stage, key, payload)
    return result, False


def _context(stage: str, operation: Callable[[], T]) -> T:
    try:
        return operation()
    except Exception as error:
        raise RuntimeError(f"Transcription stage '{stage}' failed") from error


def _verify_source_fingerprint(path: Path, expected: str) -> None:
    """Reject a recording that changed while its stages were running."""
    actual = fingerprint_file(path)
    if actual != expected:
        raise RuntimeError("Source recording changed during transcription")


def run_transcription(
    options: TranscribeOptions, paths: ProjectPaths, dependencies: PipelineDependencies
) -> RunResult:
    """Run ASR → optional alignment → diarization → assignment → paired export.

    Cache identities exclude presentation options and link downstream keys to
    their actual upstream inputs. Successful earlier checkpoints survive errors.
    GPU adapters measure and release each model before returning primitive data.
    """
    started_at = dependencies.started_at
    if started_at is None:
        started_at = dependencies.clock()
    options = options.validated()
    revisions = dependencies.model_revisions or resolve_model_revisions(paths.models)
    fingerprint = fingerprint_file(options.input_path)
    store = CheckpointStore(paths.cache)
    decoder = MediaDecoder()

    def checked_payload(
        value: AsrResult | AlignmentResult | DiarizationResult | Assignment,
    ) -> dict[str, object]:
        # Never cache results under a fingerprint taken before the file changed.
        _verify_source_fingerprint(options.input_path, fingerprint)
        return _payload(value)

    def key(
        stage: StageName, config: Mapping[str, object], models: Mapping[str, object]
    ) -> str:
        return make_stage_key(
            stage,
            fingerprint,
            config,
            models,
            dict(dependencies.dependency_versions),
            dependencies.application_version,
            dependencies.payload_version,
        )

    asr_key = key(
        StageName.ASR,
        {
            "language": options.language,
            "batch_size": options.batch_size,
            "beam_size": options.beam_size,
            "compute_type": options.compute_type,
        },
        {"asr": options.model_name, "revision": revisions.asr},
    )

    def infer_asr() -> AsrResult:
        runtime = dependencies.asr_runtime or WhisperXAsrAdapter(
            paths.models, decoder=decoder, revision=revisions.asr
        )
        return transcribe_audio(options.input_path, options, runtime)

    asr, reused_asr = _context(
        "asr",
        lambda: _checkpointed(
            store, StageName.ASR, asr_key, options.force, _asr, infer_asr, checked_payload
        ),
    )
    alignment_key = key(
        StageName.ALIGNMENT,
        {"asr": asr_key, "align": options.align},
        {"alignment_language": asr.language if options.align else None},
    )

    class LazyAlignmentRuntime:
        def align(self, path: Path, result: AsrResult) -> AlignmentResult:
            return WhisperXAlignmentAdapter(paths.models, decoder=decoder).align(
                path, result
            )

    def infer_alignment() -> AlignmentResult:
        runtime = dependencies.alignment_runtime or LazyAlignmentRuntime()
        return align_transcript(options.input_path, asr, runtime, align=options.align)

    def decode_alignment(data: dict[str, object]) -> AlignmentResult:
        result = _alignment(data)
        if result.language != asr.language or result.media_info != asr.media_info:
            raise ValueError("alignment metadata differs from ASR")
        if not options.align and (result.aligned or result.model_id is not None):
            raise ValueError("disabled alignment contains model output")
        return result

    alignment, reused_alignment = _context(
        "alignment",
        lambda: _checkpointed(
            store,
            StageName.ALIGNMENT,
            alignment_key,
            options.force,
            decode_alignment,
            infer_alignment,
            checked_payload,
        ),
    )
    constraints = SpeakerConstraints(
        options.num_speakers, options.min_speakers, options.max_speakers
    )
    diarization_key = key(
        StageName.DIARIZATION,
        asdict(constraints),
        {"diarization": DIARIZATION_MODEL, "revision": revisions.diarization},
    )

    def infer_diarization() -> DiarizationResult:
        runtime = dependencies.diarization_runtime or PyannoteDiarizationAdapter(
            paths.models, decoder=decoder, revision=revisions.diarization
        )
        return diarize_audio(options.input_path, constraints, runtime)

    def decode_diarization(data: dict[str, object]) -> DiarizationResult:
        result = _diarization(data)
        if any(turn.end > asr.media_info.duration_seconds for turn in result.turns):
            raise ValueError("diarization exceeds source duration")
        return result

    diarization, reused_diarization = _context(
        "diarization",
        lambda: _checkpointed(
            store,
            StageName.DIARIZATION,
            diarization_key,
            options.force,
            decode_diarization,
            infer_diarization,
            checked_payload,
        ),
    )
    assignment_key = key(
        StageName.ASSIGNMENT,
        {"alignment": alignment_key, "diarization": diarization_key},
        {},
    )

    def decode_assignment(data: dict[str, object]) -> Assignment:
        result = _assignment(data)
        if any(segment.end > asr.media_info.duration_seconds for segment in result[0]):
            raise ValueError("assignment exceeds source duration")
        if any(turn.speaker not in result[1] for turn in diarization.turns):
            raise ValueError("assignment omits diarization speakers")
        return result

    assignment, reused_assignment = _context(
        "assignment",
        lambda: _checkpointed(
            store,
            StageName.ASSIGNMENT,
            assignment_key,
            options.force,
            decode_assignment,
            lambda: dependencies.assign(alignment, diarization),
            checked_payload,
        ),
    )
    segments, speakers, warnings = assignment
    info = asr.media_info
    document = TranscriptDocument(
        source=SourceInfo(
            options.input_path.name,
            info.duration_seconds,
            info.format_name,
            info.sample_rate,
            info.channels,
            sha256=fingerprint,
        ),
        processed_at=dependencies.now(),
        options=options,
        alignment_status="disabled"
        if not options.align
        else "completed"
        if alignment.aligned
        else "degraded",
        segments=segments,
        diarization_turns=diarization.turns,
        speakers=speakers,
        language=asr.language,
        warnings=tuple(dict.fromkeys((*asr.warnings, *alignment.warnings, *warnings))),
        measurements=(
            *asr.measurements,
            *alignment.measurements,
            *diarization.measurements,
        ),
        model_revisions=revisions,
        alignment_model=alignment.model_id,
        diarization_model=diarization.model_id,
    )

    reuse = StageReuse(
        reused_asr, reused_alignment, reused_diarization, reused_assignment
    )

    def export() -> OutputPaths:
        nonlocal document
        validate_transcript(document)
        with output_lock(paths.outputs):
            # Recheck reused stages too, immediately before reserving output.
            _verify_source_fingerprint(options.input_path, fingerprint)
            directory = resolve_output_directory(
                options.input_path, fingerprint, paths.outputs
            )
            document = replace(
                document, run=RunMetadata(dependencies.clock() - started_at, reuse)
            )
            return dependencies.publish(
                document, directory, options.merge_pause_seconds
            )

    outputs = _context("export", export)
    return RunResult(
        document,
        outputs,
        reuse,
    )
