"""The opt-in gate must not turn prepared-model regressions into skips."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
from integration import test_gpu_pipeline as gate


@pytest.mark.parametrize("returncode", [77, 1])
def test_prepared_model_load_failure_fails_gpu_gate(monkeypatch, tmp_path, returncode):
    media = tmp_path / "fixture.wav"
    media.touch()
    (tmp_path / ".models").mkdir()
    monkeypatch.setenv("TRANSCRIBER_TEST_RECORDING", str(media))
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True),
        ),
    )
    monkeypatch.setattr("audio_transcriptions.samples.clip_audio", lambda *args: None)
    monkeypatch.setattr(
        gate.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            [], returncode, "", "load failed"
        ),
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # A pytest skip is a BaseException, so pytest.raises(AssertionError) catches
    # only a real gate failure and cannot accidentally accept the old skip.
    try:
        with pytest.raises(AssertionError):
            gate.test_real_gpu_pipeline_offline(run_dir)
    except pytest.skip.Exception:
        pytest.fail("Prepared model load failure was incorrectly skipped")


def test_visible_gpu_with_broken_cuda_fails_instead_of_skipping(monkeypatch, tmp_path):
    media = tmp_path / "fixture.wav"
    media.touch()
    (tmp_path / ".models").mkdir()
    monkeypatch.setenv("TRANSCRIBER_TEST_RECORDING", str(media))
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(
        gate.Path, "glob", lambda self, pattern: iter((self / "nvidia0",))
    )
    try:
        with pytest.raises(pytest.fail.Exception, match="CUDA"):
            gate.test_real_gpu_pipeline_offline(tmp_path)
    except pytest.skip.Exception:
        pytest.fail("Visible GPU with broken CUDA was incorrectly skipped")
