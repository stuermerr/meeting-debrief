import hashlib
import json
import re
from pathlib import Path

from audio_transcriptions.samples import load_sample_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_contains_bilingual_human_multispeaker_clips() -> None:
    manifest = load_sample_manifest(ROOT / "evaluation/samples.json")
    assert 2 <= len(manifest.samples) <= 3
    assert {entry.language for entry in manifest.samples} >= {"en", "de"}
    for entry in manifest.samples:
        assert 300 <= entry.end_seconds - entry.start_seconds <= 900
        assert entry.speaker_count >= 2
        assert entry.reference_origin == "human"
        assert entry.corpus and entry.item_id and entry.provenance_url
        assert entry.license and entry.license_url and entry.attribution
        for artifact in (entry.media, entry.annotation):
            assert artifact.url.startswith("https://")
            assert re.fullmatch(r"[0-9a-f]{64}", artifact.sha256)
        assert re.fullmatch(r"[0-9a-f]{64}", entry.clip_sha256)
        reference = ROOT / entry.reference_path
        data = json.loads(reference.read_text())
        assert data["schema_version"] == "1.0"
        assert len(data["speakers"]) == entry.speaker_count
        assert (
            hashlib.sha256(reference.read_bytes()).hexdigest() == entry.reference_sha256
        )
        assert (
            len(
                {
                    segment["speaker"]
                    for segment in data["segments"]
                    if segment["start"] < 150 and segment["end"] > 90
                }
            )
            >= 2
        )


def test_rejects_invalid_manifest_boundaries_and_digest(tmp_path):
    import pytest

    data = json.loads((ROOT / "evaluation/samples.json").read_text())
    data["samples"][0]["end_seconds"] = -1
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_sample_manifest(path)
    data["samples"][0]["end_seconds"] = 600
    data["samples"][0]["media"]["sha256"] = "unknown"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_sample_manifest(path)


def test_manual_source_missing_and_corrupt_files_fail_before_clipping(tmp_path):
    from dataclasses import replace

    import pytest

    from audio_transcriptions.samples import fetch_sample

    entry = load_sample_manifest(ROOT / "evaluation/samples.json").samples[1]
    entry = replace(entry, media=replace(entry.media, access="manual"))
    with pytest.raises(FileNotFoundError, match="Manually obtain"):
        fetch_sample(entry, tmp_path)
    source = tmp_path / "sources" / entry.media.filename
    source.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_sample(entry, tmp_path)


def test_real_clipping_and_annotation_normalization_are_reproducible(tmp_path):
    import wave
    import zipfile
    from dataclasses import replace

    from audio_transcriptions.samples import (
        clip_audio,
        fetch_sample,
        normalize_reference,
    )

    entry = load_sample_manifest(ROOT / "evaluation/samples.json").samples[1]
    sources = tmp_path / "sources"
    sources.mkdir()
    media = sources / "test.wav"
    with wave.open(str(media), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(b"\0\0" * (16000 * 600))
    annotation = sources / "test.zip"
    xml = """<basic-transcription><basic-body><common-timeline>
    <tli id="a" time="0"/><tli id="b" time="10"/>
    <tli id="c" time="310"/><tli id="d" time="330"/>
    </common-timeline><tier speaker="SPK0" category="instructor_dipl">
    <event start="a" end="b">hallo</event></tier>
    <tier speaker="SPK1" category="instructee_dipl">
    <event start="c" end="d">ja</event></tier></basic-body></basic-transcription>"""
    with zipfile.ZipFile(annotation, "w") as archive:
        archive.writestr("test.exb", xml)
    expected = tmp_path / "expected.wav"
    clip_audio(media, expected, 5, 320)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    entry = replace(
        entry,
        start_seconds=5,
        end_seconds=320,
        media=replace(
            entry.media, filename="test.wav", sha256=digest(media), member=None
        ),
        annotation=replace(
            entry.annotation,
            filename="test.zip",
            sha256=digest(annotation),
            member="test.exb",
        ),
        clip_sha256=digest(expected),
    )
    reference = tmp_path / "expected.reference.json"
    reference.write_text(
        json.dumps(normalize_reference(entry, annotation), ensure_ascii=False, indent=2)
        + "\n"
    )
    entry = replace(entry, reference_sha256=digest(reference))
    output = fetch_sample(entry, tmp_path)
    assert digest(output) == digest(expected)
    gold = json.loads(output.with_suffix(".reference.json").read_text())
    assert gold["speakers"] == ["SPK0", "SPK1"]
    assert [(s["start"], s["end"], s["text"]) for s in gold["segments"]] == [
        (0, 5, "hallo"),
        (305, 315, "ja"),
    ]
    assert fetch_sample(entry, tmp_path) == output
    output.write_bytes(b"corrupt")
    assert digest(fetch_sample(entry, tmp_path)) == digest(expected)
    import pytest

    for bad_entry in (
        replace(entry, clip_sha256="0" * 64),
        replace(entry, reference_sha256="0" * 64),
    ):
        with pytest.raises(ValueError, match="SHA-256"):
            fetch_sample(bad_entry, tmp_path)
        assert digest(output) == digest(expected)


def test_fetch_cli_success_never_logs_absolute_recordings_path(
    tmp_path, monkeypatch, capsys
):
    import sys

    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import fetch_evaluation_samples

    manifest = load_sample_manifest(ROOT / "evaluation/samples.json")
    monkeypatch.setattr(
        fetch_evaluation_samples, "load_sample_manifest", lambda _: manifest
    )
    monkeypatch.setattr(
        fetch_evaluation_samples,
        "fetch_sample",
        lambda entry, recordings: recordings / f"{entry.sample_id}.wav",
    )
    monkeypatch.setattr(sys, "argv", ["fetch", "--recordings", str(tmp_path.resolve())])
    assert fetch_evaluation_samples.main() == 0
    captured = capsys.readouterr()
    assert str(tmp_path.resolve()) not in captured.out + captured.err
    for entry in manifest.samples:
        assert f"Verified {entry.sample_id}" in captured.out
        assert f"{entry.sample_id}.wav" in captured.out
        assert f"{entry.sample_id}.reference.json" in captured.out


def test_fetch_cli_manual_missing_never_logs_absolute_destination(
    tmp_path, monkeypatch, capsys
):
    import sys
    from dataclasses import replace

    import pytest

    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import fetch_evaluation_samples

    manifest = load_sample_manifest(ROOT / "evaluation/samples.json")
    german = manifest.samples[1]
    monkeypatch.setattr(
        fetch_evaluation_samples,
        "load_sample_manifest",
        lambda _: replace(manifest, samples=(german,)),
    )
    monkeypatch.setattr(sys, "argv", ["fetch", "--recordings", str(tmp_path.resolve())])
    with pytest.raises(SystemExit) as result:
        fetch_evaluation_samples.main()
    assert result.value.code == 1
    captured = capsys.readouterr()
    assert str(tmp_path.resolve()) not in captured.out + captured.err
    assert "Manually obtain" in captured.err
    assert german.media.filename in captured.err
    assert "sources/" in captured.err


def test_fetch_cli_sanitizes_filesystem_errors(tmp_path, monkeypatch, capsys):
    import sys

    import pytest

    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import fetch_evaluation_samples

    manifest_path = tmp_path / "missing-manifest.json"
    monkeypatch.setattr(sys, "argv", ["fetch", "--manifest", str(manifest_path)])
    with pytest.raises(SystemExit) as result:
        fetch_evaluation_samples.main()
    assert result.value.code == 1
    captured = capsys.readouterr()
    assert str(tmp_path) not in captured.out + captured.err
    assert "Traceback" not in captured.err
    assert "error:" in captured.err


def test_fetch_cli_sanitizes_source_and_decoder_errors(tmp_path, monkeypatch, capsys):
    import subprocess
    import sys
    import zipfile

    import pytest

    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import fetch_evaluation_samples

    manifest = load_sample_manifest(ROOT / "evaluation/samples.json")
    monkeypatch.setattr(
        fetch_evaluation_samples, "load_sample_manifest", lambda _: manifest
    )
    monkeypatch.setattr(sys, "argv", ["fetch", "--recordings", str(tmp_path)])
    for error in (
        ValueError(str(tmp_path)),
        zipfile.BadZipFile(str(tmp_path)),
        subprocess.CalledProcessError(1, ["ffmpeg", str(tmp_path)]),
    ):

        def fail_fetch(*args, _error=error):
            raise _error

        monkeypatch.setattr(fetch_evaluation_samples, "fetch_sample", fail_fetch)
        with pytest.raises(SystemExit) as result:
            fetch_evaluation_samples.main()
        assert result.value.code == 1
        captured = capsys.readouterr()
        assert str(tmp_path) not in captured.out + captured.err
        assert "Traceback" not in captured.err
        assert "error:" in captured.err
