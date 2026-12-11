"""Explicit opt-in test: real models, real CUDA, and blocked outbound sockets."""

import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_real_gpu_pipeline_offline(tmp_path):
    recording = os.environ.get("TRANSCRIBER_TEST_RECORDING")
    if not recording:
        pytest.skip("Set TRANSCRIBER_TEST_RECORDING to a known multi-speaker clip")
    media = Path(recording).expanduser().resolve()
    if not media.is_file():
        pytest.skip("TRANSCRIBER_TEST_RECORDING is unavailable")
    models = ROOT / ".models"
    if not models.is_dir():
        pytest.skip("Prepared .models assets are unavailable; run prepare-models first")
    try:
        torch = import_module("torch")
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        pytest.skip("PyTorch is not installed")
    if not torch.cuda.is_available():
        if any(Path("/dev").glob("nvidia[0-9]*")):
            pytest.fail("NVIDIA device is present but CUDA runtime is unavailable")
        pytest.skip("No NVIDIA CUDA device is visible")

    from audio_transcriptions.samples import clip_audio

    excerpt = tmp_path / "multispeaker-excerpt.wav"
    # Both checked-in selections have two or more human speakers in this window.
    clip_audio(media, excerpt, 90, 150)
    (tmp_path / ".models").symlink_to(models, target_is_directory=True)
    guard = tmp_path / "network-guard"
    guard.mkdir()
    network_attempt = tmp_path / "network-attempt"
    (guard / "sitecustomize.py").write_text(
        "import socket\nfrom pathlib import Path\n"
        "def blocked(*args, **kwargs):\n"
        f"    Path({str(network_attempt)!r}).touch()\n"
        "    raise RuntimeError('Outbound sockets forbidden in offline integration')\n"
        "socket.socket.connect = blocked\n"
        "socket.socket.connect_ex = blocked\n"
        "socket.create_connection = blocked\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env.pop("HF_TOKEN", None)
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        PYTHONPATH=os.pathsep.join((str(guard), str(ROOT / "src"))),
    )
    preflight = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; "
                "from audio_transcriptions.model_assets import verify_models_offline, "
                "WhisperXModelRuntime; "
                "verify_models_offline(Path('.models'), WhisperXModelRuntime())"
            ),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
    )
    assert not network_attempt.exists(), (
        "Offline model preflight attempted network access"
    )
    assert preflight.returncode == 0, preflight.stderr
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            ("from audio_transcriptions.cli import main; raise SystemExit(main())"),
            "transcribe",
            str(excerpt),
            "--force",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
    )
    assert not network_attempt.exists(), "Offline pipeline attempted network access"
    assert completed.returncode == 0, completed.stderr
    outputs = tmp_path / "outputs"
    documents = list(outputs.rglob("*.json"))
    markdown = list(outputs.rglob("*.md"))
    assert len(documents) == len(markdown) == 1
    assert markdown[0].read_text(encoding="utf-8").strip()
    data = json.loads(documents[0].read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert 30 <= data["source"]["duration_seconds"] <= 60
    assert data["segments"] and len(data["speakers"]) >= 2
    assert len({segment["speaker"] for segment in data["segments"]}) >= 2
    measurements = data["measurements"]
    assert measurements
    assert all(m["elapsed_seconds"] >= 0 for m in measurements)
    assert any(
        m["peak_allocated_mb"] is not None
        and m["peak_allocated_mb"] > 0
        and m["peak_reserved_mb"] is not None
        for m in measurements
    )
    assert len(data["models"]["asr_revision"]) == 40
    assert len(data["models"]["diarization_revision"]) == 40
    assert data["run"]["wall_seconds"] > 0
    assert not any(data["run"]["stage_reuse"].values())
    reused = subprocess.run(
        completed.args[:-1],  # Same real recording/options, without --force.
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
    )
    assert reused.returncode == 0, reused.stderr
    assert not network_attempt.exists(), "Reused pipeline attempted network access"
    reused_data = json.loads(documents[0].read_text(encoding="utf-8"))
    assert all(reused_data["run"]["stage_reuse"].values())
    assert reused_data["run"]["wall_seconds"] > 0
    assert reused_data["measurements"] == data["measurements"]
    assert reused_data["models"] == data["models"]
    assert reused_data["run"] != data["run"]
    for forbidden in (str(ROOT), str(tmp_path), "HF_TOKEN", "hf_private"):
        assert forbidden not in documents[0].read_text(encoding="utf-8")
        assert forbidden not in markdown[0].read_text(encoding="utf-8")
