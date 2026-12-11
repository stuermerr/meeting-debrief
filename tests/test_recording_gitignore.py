import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _is_ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", path],
        cwd=ROOT,
        check=False,
    )
    return result.returncode == 0


def test_recording_media_is_ignored_recursively_and_gitkeep_is_retained() -> None:
    assert _is_ignored("recordings/private/session.wav")
    assert _is_ignored("recordings/call.WAV")
    assert _is_ignored("recordings/call.aiff")
    assert not _is_ignored("recordings/.gitkeep")


def test_model_cache_directory_or_symlink_is_ignored() -> None:
    assert _is_ignored(".models")
