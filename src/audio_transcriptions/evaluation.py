"""Gold-reference evaluation of trusted project JSON, without inference models.

Gold JSON uses schema_version 1.0 and chronological segment primitives. Segment
speaker labels, diarization_turns, source and measurements may be omitted. This
is a scoring projection of the public transcript schema, not a generic importer.
Only consumed fields are validated; inference metadata is never interpreted.
"""

import json
import math
import os
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from audio_transcriptions.domain import (
    RUN_WALL_TIME_BASIS,
    DiarizationTurn,
    OutputPaths,
    RunMetadata,
    Segment,
    StageMeasurement,
    StageReuse,
)


class EvaluationError(ValueError):
    """An evaluation input has an unsupported or inconsistent structure."""


@dataclass(frozen=True)
class NormalizationPolicy:
    unicode_form: Literal["NFC", "NFD", "NFKC", "NFKD"] = "NFC"
    lowercase: bool = True
    remove_punctuation: bool = True


def normalize_text(text: str, language: str | None, policy: NormalizationPolicy) -> str:
    """Normalize language neutrally, preserving numeric characters.

    Punctuation is deleted (including inside numbers); no number expansion,
    accent folding, transliteration or language-dependent tokenization is done.
    Unicode whitespace is collapsed to single ASCII spaces.
    """
    if not isinstance(text, str):
        raise EvaluationError("text must be a string")
    if language is not None and not re.fullmatch(r"[a-z]{2,3}", language):
        raise EvaluationError("language must be a two- or three-letter code or null")
    if policy.unicode_form not in ("NFC", "NFD", "NFKC", "NFKD"):
        raise EvaluationError("unsupported Unicode normalization form")
    text = unicodedata.normalize(policy.unicode_form, text)
    if policy.lowercase:
        text = text.lower()
    if policy.remove_punctuation:
        text = "".join(c for c in text if not unicodedata.category(c).startswith("P"))
    return " ".join(text.split())


def calculate_wer(
    reference: str, hypothesis: str, policy: NormalizationPolicy
) -> float:
    """Word Levenshtein errors / reference words, following jiwer 4 silence rules.

    Both empty yields zero; an empty reference yields the insertion count.
    """
    from jiwer import wer

    return float(
        wer(
            normalize_text(reference, None, policy),
            normalize_text(hypothesis, None, policy),
        )
    )


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise EvaluationError(f"{name} must be a finite nonnegative number")
    try:
        number = float(cast(float, value))
    except OverflowError as error:
        raise EvaluationError(f"{name} must be a finite nonnegative number") from error
    if not math.isfinite(number) or number < 0:
        raise EvaluationError(f"{name} must be a finite nonnegative number")
    return number


def _interval(
    start: object, end: object, duration: float | None
) -> tuple[float, float]:
    first, last = _number(start, "start"), _number(end, "end")
    if first > last or (duration is not None and last > duration):
        raise EvaluationError("interval must satisfy 0 <= start <= end <= duration")
    return first, last


def calculate_der(
    reference_turns: Sequence[DiarizationTurn],
    hypothesis_turns: Sequence[DiarizationTurn],
    collar_seconds: float = 0.0,
) -> float | None:
    """Optimal-mapping DER, including overlap and false alarms over both extents.

    A collar is pyannote's full exclusion width around reference boundaries.
    Empty reference: 0 for no hypothesis activity, otherwise 1 (pyannote rules).
    Overlapping turns with the same label are unioned into one activity stream.
    """
    collar = _number(collar_seconds, "collar_seconds")
    extent = 0.0
    for turn in (*reference_turns, *hypothesis_turns):
        _, end = _interval(turn.start, turn.end, None)
        _speaker(turn.speaker, required=True)
        extent = max(extent, end)
    if extent == 0:
        return 0.0
    from pyannote.core import Annotation, Timeline
    from pyannote.core import Segment as TimeSegment
    from pyannote.metrics.diarization import DiarizationErrorRate

    reference, hypothesis = Annotation(), Annotation()
    for annotation, turns in (
        (reference, reference_turns),
        (hypothesis, hypothesis_turns),
    ):
        for index, turn in enumerate(turns):
            # Unique tracks preserve two distinct speakers with identical intervals.
            annotation[TimeSegment(turn.start, turn.end), index] = turn.speaker
    metric = DiarizationErrorRate(collar=collar, skip_overlap=False)
    # Explicit UEM also avoids inferred-extent warnings and scores leading silence.
    return float(
        metric(
            reference.support(),
            hypothesis.support(),
            uem=Timeline([TimeSegment(0, extent)]),
        )
    )


_MAX_CPWER_SPEAKERS = 12


def calculate_cpwer(
    reference_segments: Sequence[Segment],
    hypothesis_segments: Sequence[Segment],
    policy: NormalizationPolicy,
) -> float | None:
    """Minimum summed per-speaker edit counts / total reference words.

    Streams concatenate each speaker's chronological segments. Empty streams pad
    unequal speaker counts. Subset dynamic programming costs O(n*2**n) assignment
    states after n**2 edit distances; reject more than 12 speakers per source.
    Missing labels or no text on either side makes cpWER unavailable.
    """
    from jiwer import process_words

    def streams(segments: Sequence[Segment]) -> list[str] | None:
        grouped: dict[str, list[str]] = {}
        for segment in segments:
            if not isinstance(segment.speaker, str) or not segment.speaker.strip():
                return None
            grouped.setdefault(segment.speaker, []).append(segment.text)
        if len(grouped) > _MAX_CPWER_SPEAKERS:
            raise EvaluationError("cpWER supports at most 12 speakers per source")
        normalized = [
            normalize_text(" ".join(texts), None, policy) for texts in grouped.values()
        ]
        return normalized if any(normalized) else None

    reference, hypothesis = streams(reference_segments), streams(hypothesis_segments)
    if reference is None or hypothesis is None:
        return None
    count = max(len(reference), len(hypothesis))
    reference += [""] * (count - len(reference))
    hypothesis += [""] * (count - len(hypothesis))
    costs = []
    for ref in reference:
        row = []
        for hyp in hypothesis:
            output = process_words(ref, hyp)
            row.append(output.substitutions + output.deletions + output.insertions)
        costs.append(row)
    best = {0: 0}
    for mask in range(1 << count):
        row_index = mask.bit_count()
        if row_index == count:
            continue
        for column in range(count):
            if not mask & (1 << column):
                updated = mask | (1 << column)
                cost = best[mask] + costs[row_index][column]
                best[updated] = min(best.get(updated, cost), cost)
    words = sum(len(text.split()) for text in reference)
    return best[(1 << count) - 1] / words


@dataclass(frozen=True)
class EvaluationResult:
    wer: float
    der: float | None
    cpwer: float | None
    runtime_seconds: float | None
    real_time_factor: float | None
    measurements: tuple[StageMeasurement, ...]
    notes: tuple[str, ...]
    normalization: NormalizationPolicy = NormalizationPolicy()
    runtime_basis: str = (
        "sum of hypothesis stage elapsed_seconds (not end-to-end wall time)"
    )
    der_collar_seconds: float = 0.0
    der_skip_overlap: bool = False
    current_run_wall_seconds: float | None = None
    current_run_real_time_factor: float | None = None
    current_run_stage_reuse: StageReuse | None = None
    current_run_wall_time_basis: str = RUN_WALL_TIME_BASIS
    reference_source: dict[str, str | None] | None = None
    hypothesis_source: dict[str, str | None] | None = None

    def to_dict(self) -> dict[str, object]:
        return {"schema_version": "1.0", **asdict(self)}


@dataclass(frozen=True)
class _ScoringDocument:
    segments: tuple[Segment, ...]
    turns: tuple[DiarizationTurn, ...] | None
    duration: float | None
    measurements: tuple[StageMeasurement, ...] | None
    run: RunMetadata | None
    source: dict[str, str | None]


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise EvaluationError("expected a JSON object")
    return cast(dict[str, object], value)


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise EvaluationError("expected a JSON array")
    return value


def _speaker(value: object, *, required: bool = False) -> str:
    if value is None and not required:
        return ""
    if not isinstance(value, str) or not value.strip():
        raise EvaluationError("speaker must be a nonblank string")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in pairs:
        if name in result:
            raise EvaluationError("duplicate JSON object key")
        result[name] = value
    return result


def _load(path: Path) -> _ScoringDocument:
    try:
        data = _object(
            json.loads(
                path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
            )
        )
        if data.get("schema_version") != "1.0":
            raise EvaluationError("unsupported schema_version; expected 1.0")
        language = data.get("language")
        if language is not None and (
            not isinstance(language, str) or not re.fullmatch(r"[a-z]{2,3}", language)
        ):
            raise EvaluationError("language must be a two- or three-letter code or null")
        source = _object(data["source"]) if "source" in data else {}
        identity: dict[str, str | None] = {"document": path.name}
        for field in ("filename", "sha256"):
            value = source.get(field)
            if value is not None and not isinstance(value, str):
                raise EvaluationError("source identity must be text")
            identity[field] = value
        if identity["sha256"] is not None and not re.fullmatch(
            r"[0-9a-f]{64}", identity["sha256"] or ""
        ):
            raise EvaluationError("invalid source SHA-256")
        duration = (
            _number(source["duration_seconds"], "duration_seconds")
            if "duration_seconds" in source
            else None
        )
        declared: set[str] | None = None
        if "speakers" in data:
            labels = [
                _speaker(label, required=True) for label in _list(data["speakers"])
            ]
            declared = set(labels)
            if len(labels) != len(declared):
                raise EvaluationError("speaker labels must be unique")
        segments = []
        turns: list[DiarizationTurn] | None = None
        for key in ("segments", "diarization_turns"):
            if key == "diarization_turns":
                if key not in data:
                    continue
                turns = []
            previous = 0.0
            for item in _list(data[key]):
                entry = _object(item)
                start, end = _interval(entry["start"], entry["end"], duration)
                if start < previous:
                    raise EvaluationError("segments and turns must be chronological")
                previous = start
                label = _speaker(entry.get("speaker"), required=key != "segments")
                if declared is not None and label and label not in declared:
                    raise EvaluationError("unknown speaker label")
                if key == "segments":
                    text = entry["text"]
                    if not isinstance(text, str):
                        raise EvaluationError("segment text must be a string")
                    segments.append(Segment(start, end, text, label))
                else:
                    assert turns is not None
                    turns.append(DiarizationTurn(start, end, label))
        measurements = None
        if "measurements" in data:
            measured = []
            stages: set[str] = set()
            for item in _list(data["measurements"]):
                entry = _object(item)
                stage = _speaker(entry["stage"], required=True)
                if stage in stages:
                    raise EvaluationError("measurement stages must be unique")
                stages.add(stage)
                memory = [
                    None if entry.get(name) is None else _number(entry[name], name)
                    for name in ("peak_allocated_mb", "peak_reserved_mb")
                ]
                measured.append(
                    StageMeasurement(
                        stage,
                        _number(entry["elapsed_seconds"], "elapsed_seconds"),
                        *memory,
                    )
                )
            measurements = tuple(measured)
        run = None
        if data.get("run") is not None:
            entry = _object(data["run"])
            wall = _number(entry["wall_seconds"], "wall_seconds")
            if entry.get("wall_time_basis") != RUN_WALL_TIME_BASIS:
                raise EvaluationError("unknown run wall time basis")
            reuse = _object(entry["stage_reuse"])
            names = ("asr", "alignment", "diarization", "assignment")
            if set(reuse) != set(names) or any(
                type(reuse[name]) is not bool for name in names
            ):
                raise EvaluationError("stage reuse must contain four booleans")
            run = RunMetadata(
                wall, StageReuse(*(cast(bool, reuse[name]) for name in names))
            )
        return _ScoringDocument(
            tuple(segments),
            None if turns is None else tuple(turns),
            duration,
            measurements,
            run,
            identity,
        )
    except EvaluationError:
        raise
    except (KeyError, TypeError, UnicodeError, ValueError) as error:
        raise EvaluationError("malformed evaluation JSON structure") from error


def evaluate(reference_path: Path, hypothesis_path: Path) -> EvaluationResult:
    """Score a single gold/hypothesis pair; carry metrics only from the hypothesis."""
    reference, hypothesis = _load(Path(reference_path)), _load(Path(hypothesis_path))
    reference_hash = reference.source["sha256"]
    hypothesis_hash = hypothesis.source["sha256"]
    if reference_hash and hypothesis_hash and reference_hash != hypothesis_hash:
        raise EvaluationError("reference and hypothesis describe different recordings")
    policy = NormalizationPolicy()
    wer = calculate_wer(
        " ".join(s.text for s in reference.segments),
        " ".join(s.text for s in hypothesis.segments),
        policy,
    )
    der = (
        None
        if reference.turns is None or hypothesis.turns is None
        else calculate_der(reference.turns, hypothesis.turns)
    )
    cpwer = calculate_cpwer(reference.segments, hypothesis.segments, policy)
    notes = [
        "WER uses jiwer 4: an empty reference scores its insertion count.",
        "DER includes overlap; empty reference DER is 0 for silence, else 1.",
    ]
    if der is None:
        notes.append(
            "DER unavailable: diarization_turns absent from one or both sources."
        )
    if cpwer is None:
        notes.append(
            "cpWER unavailable: speaker-attributed text is required on both sides."
        )
    measurements = hypothesis.measurements or ()
    if not measurements:
        notes.append(
            "VRAM unavailable for all stages: peak_allocated_mb and peak_reserved_mb "
            "are unavailable because no hypothesis stage measurements were provided."
        )
    for measurement in measurements:
        for field in ("peak_allocated_mb", "peak_reserved_mb"):
            if getattr(measurement, field) is None:
                notes.append(
                    f"VRAM unavailable for stage '{measurement.stage}': "
                    f"{field} was not provided."
                )
    runtime = sum(m.elapsed_seconds for m in measurements) if measurements else None
    if runtime is not None and not math.isfinite(runtime):
        raise EvaluationError("summed stage runtime must be finite")
    rtf = (
        runtime / hypothesis.duration
        if runtime is not None and hypothesis.duration
        else None
    )
    if rtf is not None and not math.isfinite(rtf):
        raise EvaluationError("real-time factor must be finite")
    notes.append(
        "Stage timings may come from cached inference; runtime excludes "
        "unmeasured loading, assignment and export work."
    )
    if runtime is None:
        notes.append("runtime unavailable: no hypothesis stage measurements.")
    if rtf is None:
        notes.append(
            "real-time factor unavailable: runtime or positive duration missing."
        )
    wall = hypothesis.run.wall_seconds if hypothesis.run else None
    wall_rtf = (
        wall / hypothesis.duration if wall is not None and hypothesis.duration else None
    )
    if wall_rtf is not None and not math.isfinite(wall_rtf):
        raise EvaluationError("current run real-time factor must be finite")
    if wall is None:
        notes.append(
            "Current invocation wall runtime unavailable: older hypothesis has no run metadata."
        )
    return EvaluationResult(
        wer,
        der,
        cpwer,
        runtime,
        rtf,
        measurements,
        tuple(notes),
        policy,
        current_run_wall_seconds=wall,
        current_run_real_time_factor=wall_rtf,
        current_run_stage_reuse=hypothesis.run.stage_reuse if hypothesis.run else None,
        reference_source=reference.source,
        hypothesis_source=hypothesis.source,
    )


def render_evaluation_reports(
    result: EvaluationResult, output_dir: Path
) -> OutputPaths:
    """Publish a complete pair in a new comparison directory, preserving old runs."""
    rendered_json = (
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    )
    lines = [
        "# Transcript evaluation",
        "",
        f"Reference source: {json.dumps(result.reference_source, ensure_ascii=False)}",
        f"Hypothesis source: {json.dumps(result.hypothesis_source, ensure_ascii=False)}",
        f"WER: {result.wer:g}",
        f"DER: {result.der if result.der is not None else 'unavailable'}",
        f"cpWER: {result.cpwer if result.cpwer is not None else 'unavailable'}",
        f"Historical stage runtime (seconds): {result.runtime_seconds}",
        f"Current invocation wall runtime (seconds): {result.current_run_wall_seconds}",
        f"Current invocation real-time factor: {result.current_run_real_time_factor}",
        f"Current invocation wall time basis: {result.current_run_wall_time_basis}",
        f"Stage reuse: {json.dumps(asdict(result.current_run_stage_reuse)) if result.current_run_stage_reuse else 'unavailable'}",
        f"real-time factor: {result.real_time_factor}",
        f"Runtime basis: {result.runtime_basis}",
        f"Normalization: {json.dumps(asdict(result.normalization))}",
        (
            f"DER: collar={result.der_collar_seconds:g} seconds; "
            f"skip_overlap={result.der_skip_overlap}."
        ),
        "",
        (
            "| Stage | Elapsed seconds | Peak allocated VRAM (MiB) | "
            "Peak reserved VRAM (MiB) |"
        ),
        "| --- | ---: | ---: | ---: |",
    ]
    for measurement in result.measurements:
        stage = (
            measurement.stage.replace("|", "\\|").replace("\n", " ").replace("\r", " ")
        )
        allocated = (
            measurement.peak_allocated_mb
            if measurement.peak_allocated_mb is not None
            else "unavailable"
        )
        reserved = (
            measurement.peak_reserved_mb
            if measurement.peak_reserved_mb is not None
            else "unavailable"
        )
        lines.append(
            f"| {stage} | {measurement.elapsed_seconds} | {allocated} | {reserved} |"
        )
    lines += ["", *[f"- {note}" for note in result.notes]]
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".evaluation-", dir=directory))
    destination = directory / f"comparison-{uuid4().hex}"
    try:
        (staging / "evaluation.json").write_text(rendered_json, encoding="utf-8")
        (staging / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.rename(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return OutputPaths(destination / "evaluation.json", destination / "evaluation.md")
