"""Deterministic assignment from original, potentially overlapping speech turns."""

from collections import defaultdict
from dataclasses import replace

from audio_transcriptions.domain import DiarizationTurn, Segment
from audio_transcriptions.stages.alignment import AlignmentResult
from audio_transcriptions.stages.diarization import DiarizationResult


def _speaker(
    start: float | None, end: float | None, turns: tuple[DiarizationTurn, ...]
) -> str:
    if start is None or end is None:
        return "UNKNOWN"
    totals: dict[str, float] = defaultdict(float)
    for turn in turns:
        # Strictly positive intersection of half-open intervals only. Touching
        # endpoints and zero-length intervals provide no speaker evidence.
        overlap = min(end, turn.end) - max(start, turn.start)
        if overlap > 0:
            totals[turn.speaker] += overlap
    return (
        min(totals, key=lambda label: (-totals[label], label)) if totals else "UNKNOWN"
    )


def assign_speakers(
    alignment: AlignmentResult, diarization: DiarizationResult
) -> tuple[tuple[Segment, ...], tuple[str, ...], tuple[str, ...]]:
    """Assign segments and words independently, retaining all source timing/text.

    Untimed words and intervals without positive overlap are UNKNOWN, even when
    a nearby turn or the enclosing segment has a known speaker. Warnings are
    stage-local; orchestration accumulates alignment/other stage warnings.
    """
    # Sorting also fixes floating-point summation order for permuted input turns.
    turns = tuple(
        sorted(diarization.turns, key=lambda turn: (turn.start, turn.end, turn.speaker))
    )
    segments = tuple(
        replace(
            segment,
            speaker=_speaker(segment.start, segment.end, turns),
            words=tuple(
                replace(word, speaker=_speaker(word.start, word.end, turns))
                for word in segment.words
            ),
        )
        for segment in sorted(
            alignment.segments,
            key=lambda segment: (segment.start, segment.end, segment.text),
        )
    )
    speakers = {turn.speaker for turn in turns}
    for segment in segments:
        speakers.add(segment.speaker)
        speakers.update(
            word.speaker for word in segment.words if word.speaker is not None
        )
    warnings = ("unassigned speaker",) if "UNKNOWN" in speakers else ()
    return segments, tuple(sorted(speakers)), warnings
