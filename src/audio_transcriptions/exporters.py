"""Deterministic Markdown/JSON rendering and recoverable paired publication."""

import fcntl
import json
import math
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from audio_transcriptions.domain import (
    DiarizationTurn,
    OutputPaths,
    Segment,
    TranscriptDocument,
    validate_transcript,
)


def render_json(document: TranscriptDocument) -> str:
    return (
        json.dumps(document.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    )


def render_markdown(
    document: TranscriptDocument, merge_pause_seconds: float = 1.5
) -> str:
    data = document.to_dict()
    if not math.isfinite(merge_pause_seconds) or merge_pause_seconds < 0:
        raise ValueError("merge_pause_seconds must be finite and nonnegative")
    source = document.source
    lines = [
        f"# Transcript: {source.filename}",
        "",
        f"Processed (UTC): {data['processed_at']}",
        f"SHA-256: {source.sha256}",
        f"Duration: {source.duration_seconds:g} seconds",
        f"Alignment: {document.alignment_status}",
        (
            f"Media: {source.media_format or 'unknown'}; "
            f"sample rate: {source.sample_rate}; channels: {source.channels}"
        ),
        f"Language: {document.language or 'unknown'}",
        f"Speakers: {', '.join(sorted(document.speakers))}",
        f"Models: {json.dumps(data['models'], ensure_ascii=False, sort_keys=True)}",
        f"Configuration: {json.dumps(data['config'], ensure_ascii=False, sort_keys=True)}",
        f"Measurements: {json.dumps(data['measurements'], ensure_ascii=False, sort_keys=True)}",
        f"Current invocation: {json.dumps(data['run'], ensure_ascii=False, sort_keys=True)}",
    ]
    warnings = cast(list[str], data["warnings"])
    if warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in warnings]
    lines += ["", "## Transcript", ""]
    # Include raw diarization to avoid concealing another speaker whose ASR failed.
    activity: tuple[Segment | DiarizationTurn, ...] = (
        *document.segments,
        *document.diarization_turns,
    )
    turns: list[tuple[float, float, str, str]] = []
    for segment in document.segments:
        if turns:
            start, end, speaker, text = turns[-1]
            other_activity = any(
                item.speaker != speaker
                and item.start < max(end, segment.end)
                and item.end > start
                for item in activity
            )
            if (
                speaker == segment.speaker
                and segment.start - end <= merge_pause_seconds
                and not other_activity
            ):
                turns[-1] = (
                    start,
                    max(end, segment.end),
                    speaker,
                    f"{text} {segment.text}",
                )
                continue
        turns.append((segment.start, segment.end, segment.speaker, segment.text))
    lines += [f"{speaker}: {text}" for _, _, speaker, text in turns]
    return "\n".join(lines) + "\n"


def _temporary_sibling(directory: Path, content: bytes) -> Path:
    descriptor, name = tempfile.mkstemp(
        prefix=".transcript-", suffix=".tmp", dir=directory
    )
    path = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


@contextmanager
def output_lock(directory: Path) -> Iterator[None]:
    """Serialize local processes on a directory inode; kernel releases on exit.

    No lockfile is unlinked or left stale. Callers lock root before a child
    directory, never the reverse, and never reacquire the same directory.
    """
    directory.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def publish_outputs(
    document: TranscriptDocument, directory: Path, merge_pause_seconds: float = 1.5
) -> OutputPaths:
    """Serialize paired publication, including rollback, across local processes."""
    with output_lock(directory):
        return _publish_outputs(document, directory, merge_pause_seconds)


def _publish_outputs(
    document: TranscriptDocument, directory: Path, merge_pause_seconds: float = 1.5
) -> OutputPaths:
    """Render first, replace each file atomically, roll back operational failures.

    Two POSIX replacements are not a crash-atomic transaction. The wrapper
    serializes concurrent writers. Rollback is best effort if the filesystem
    also fails during recovery.
    """
    validate_transcript(document)
    rendered = (
        render_json(document).encode("utf-8"),
        render_markdown(document, merge_pause_seconds).encode("utf-8"),
    )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = Path(document.source.filename).stem
    paths = OutputPaths(directory / f"{stem}.json", directory / f"{stem}.md")
    finals = (paths.json_path, paths.markdown_path)
    temporary: list[Path] = []
    backups: list[Path | None] = []
    replaced: list[int] = []
    try:
        for content in rendered:
            temporary.append(_temporary_sibling(directory, content))
        for final in finals:
            backup = (
                _temporary_sibling(directory, final.read_bytes())
                if final.exists()
                else None
            )
            backups.append(backup)
        for index, final in enumerate(finals):
            os.replace(temporary[index], final)
            replaced.append(index)
    except BaseException as error:
        for index in reversed(replaced):
            try:
                backup = backups[index]
                if backup is None:
                    finals[index].unlink(missing_ok=True)
                else:
                    os.replace(backup, finals[index])
            except OSError as rollback_error:
                error.add_note(
                    f"Could not restore {finals[index].name}: {rollback_error}"
                )
        raise
    finally:
        for path in (*temporary, *backups):
            if path is not None:
                path.unlink(missing_ok=True)
    return paths
