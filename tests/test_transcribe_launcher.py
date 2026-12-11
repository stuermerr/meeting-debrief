"""The repository launcher makes safe offline transcription concise."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_launcher_defaults_uv_to_offline_without_sync(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
    fake_uv.chmod(0o755)

    result = subprocess.run(
        [str(ROOT / "transcribe"), "recordings/meeting.m4a", "--language", "de"],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"},
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.splitlines() == [
        "run",
        "--offline",
        "--no-sync",
        "audio-transcriptions",
        "transcribe",
        "recordings/meeting.m4a",
        "--language",
        "de",
    ]
