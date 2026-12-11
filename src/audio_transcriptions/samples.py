"""Pinned evaluation sources, deterministic clips, and human gold normalization."""

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import urllib.request
import wave
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict


@dataclass(frozen=True)
class SampleArtifact:
    url: str
    filename: str
    sha256: str
    access: str = "download"
    member: str | None = None
    checksum_origin: str = "locally measured from public download"


@dataclass(frozen=True)
class SampleEntry:
    sample_id: str
    corpus: str
    item_id: str
    language: str
    speaker_count: int
    start_seconds: float
    end_seconds: float
    provenance_url: str
    license: str
    license_url: str
    attribution: str
    reference_origin: str
    speaker_timing_available: bool
    media: SampleArtifact
    annotation: SampleArtifact
    annotation_format: str
    clip_sha256: str
    reference_path: str
    reference_sha256: str
    manual_instructions: str = ""


@dataclass(frozen=True)
class SampleManifest:
    samples: tuple[SampleEntry, ...]


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify(path: Path, expected: str) -> None:
    if _digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def load_sample_manifest(path: Path) -> SampleManifest:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "1.0":
        raise ValueError("Unsupported sample manifest schema")
    entries = []
    for raw in data["samples"]:
        raw = dict(raw)
        raw["media"] = SampleArtifact(**raw["media"])
        raw["annotation"] = SampleArtifact(**raw["annotation"])
        entry = SampleEntry(**raw)
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", entry.sample_id):
            raise ValueError("Invalid sample ID")
        if (
            not math.isfinite(entry.start_seconds)
            or entry.start_seconds < 0
            or not 300 <= entry.end_seconds - entry.start_seconds <= 900
        ):
            raise ValueError("Sample duration must be 300–900 seconds")
        if entry.language not in ("de", "en") or entry.speaker_count < 2:
            raise ValueError("Expected multi-speaker German/English samples")
        if entry.reference_origin != "human" or not entry.speaker_timing_available:
            raise ValueError("Expected human speaker-timed annotations")
        for value in (
            entry.corpus,
            entry.item_id,
            entry.provenance_url,
            entry.license,
            entry.license_url,
            entry.attribution,
        ):
            if not value:
                raise ValueError("Missing provenance/license")
        for digest in (
            entry.clip_sha256,
            entry.reference_sha256,
            entry.media.sha256,
            entry.annotation.sha256,
        ):
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Invalid SHA-256")
        for artifact in (entry.media, entry.annotation):
            if (
                not artifact.url.startswith("https://")
                or artifact.access not in ("download", "manual")
                or Path(artifact.filename).name != artifact.filename
                or artifact.filename in ("", ".", "..")
            ):
                raise ValueError("Invalid artifact URL/access/filename")
            if artifact.access == "manual" and not entry.manual_instructions:
                raise ValueError("Manual sources need instructions")
        if entry.annotation_format not in ("ami-words", "exmaralda-dipl"):
            raise ValueError("Unsupported annotation format")
        entries.append(entry)
    if not 2 <= len(entries) <= 3 or {e.language for e in entries} != {"de", "en"}:
        raise ValueError("Expected 2–3 bilingual samples")
    if len({e.sample_id for e in entries}) != len(entries):
        raise ValueError("Duplicate sample IDs")
    return SampleManifest(tuple(entries))


def clip_audio(source: Path, output: Path, start: float, end: float) -> None:
    """Decode accurately, strip metadata, and write bitexact mono 16 kHz PCM."""
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-ss",
            str(start),
            "-t",
            str(end - start),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:a",
            "+bitexact",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    with wave.open(str(output), "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()
    if abs(duration - (end - start)) > 1 / 16000:
        raise ValueError("Clipped audio duration mismatch")


class _ReferenceSegment(TypedDict):
    start: float
    end: float
    text: str
    speaker: str


def normalize_reference(entry: SampleEntry, annotation: Path) -> dict[str, object]:
    """Keep timed human words, with cropped boundary intervals and opaque IDs."""
    segments: list[_ReferenceSegment] = []

    def add(start: float, end: float, text: str, speaker: str) -> None:
        if end <= entry.start_seconds or start >= entry.end_seconds or not text.strip():
            return
        segments.append(
            {
                "start": max(start, entry.start_seconds) - entry.start_seconds,
                "end": min(end, entry.end_seconds) - entry.start_seconds,
                "text": text.strip(),
                "speaker": speaker,
            }
        )

    with zipfile.ZipFile(annotation) as archive:
        if entry.annotation_format == "ami-words":
            for speaker in "ABCD":
                root = ET.fromstring(
                    archive.read(f"words/{entry.item_id}.{speaker}.words.xml")
                )
                for word in root.findall("w"):
                    if word.get("punc") != "true":
                        add(
                            float(word.attrib["starttime"]),
                            float(word.attrib["endtime"]),
                            word.text or "",
                            speaker,
                        )
        else:
            assert entry.annotation.member is not None
            root = ET.fromstring(archive.read(entry.annotation.member))
            times = {
                t.attrib["id"]: float(t.attrib["time"]) for t in root.findall(".//tli")
            }
            for tier in root.findall(".//tier"):
                if tier.get("category", "").endswith("_dipl"):
                    for event in tier.findall("event"):
                        add(
                            times[event.attrib["start"]],
                            times[event.attrib["end"]],
                            event.text or "",
                            tier.attrib["speaker"],
                        )
    segments.sort(key=lambda s: (s["start"], s["end"], s["speaker"]))
    speakers = sorted({s["speaker"] for s in segments})
    if len(speakers) != entry.speaker_count:
        raise ValueError("Reference speaker count mismatch")
    return {
        "schema_version": "1.0",
        "language": entry.language,
        "source": {
            "filename": f"{entry.sample_id}.wav",
            "sha256": entry.clip_sha256,
            "duration_seconds": entry.end_seconds - entry.start_seconds,
        },
        "speakers": speakers,
        "segments": segments,
        "diarization_turns": [
            {k: s[k] for k in ("start", "end", "speaker")} for s in segments
        ],
        "reference_origin": "human",
        "attribution": entry.attribution,
        "normalization": "Timed lexical transcription; punctuation tokens excluded; "
        "boundary-crossing words retained with cropped intervals. "
        "DER uses lexical activity intervals, excluding silent gaps.",
    }


class ManualSampleRequired(FileNotFoundError):
    """Safe acquisition guidance, with no filesystem destination or raw exception."""

    def __init__(self, filename: str) -> None:
        super().__init__(
            f"Manually obtain {Path(filename).name} through the acquisition page "
            "listed in the manifest; place it in sources/ beneath --recordings. "
            "See evaluation/README.md for access instructions and required members."
        )


def fetch_sample(entry: SampleEntry, recordings_dir: Path) -> Path:
    sources = recordings_dir / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    paths = []
    for artifact in (entry.media, entry.annotation):
        path = sources / artifact.filename
        if not path.is_file():
            if artifact.access == "manual":
                raise ManualSampleRequired(artifact.filename)
            temporary = path.with_suffix(path.suffix + ".part")
            try:
                with (
                    urllib.request.urlopen(artifact.url, timeout=60) as response,
                    temporary.open("wb") as download,
                ):
                    shutil.copyfileobj(response, download)
                _verify(temporary, artifact.sha256)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        _verify(path, artifact.sha256)
        paths.append(path)
    output = recordings_dir / f"{entry.sample_id}.wav"
    with tempfile.TemporaryDirectory(dir=recordings_dir) as staging:
        temporary = Path(staging) / "clip.wav"
        source = paths[0]
        if entry.media.member is not None:
            source = Path(staging) / "source.wav"
            with (
                zipfile.ZipFile(paths[0]) as archive,
                archive.open(entry.media.member) as audio,
                source.open("wb") as dest,
            ):
                shutil.copyfileobj(audio, dest)
        clip_audio(source, temporary, entry.start_seconds, entry.end_seconds)
        _verify(temporary, entry.clip_sha256)
        reference = Path(staging) / "reference.json"
        reference.write_text(
            json.dumps(
                normalize_reference(entry, paths[1]), ensure_ascii=False, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
        _verify(reference, entry.reference_sha256)
        temporary.replace(output)
        reference.replace(output.with_suffix(".reference.json"))
    return output
