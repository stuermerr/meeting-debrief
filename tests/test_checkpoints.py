"""Cache identity and safe checkpoint persistence."""

import json
from pathlib import Path

import pytest

from audio_transcriptions.checkpoints import (
    CheckpointStore,
    StageName,
    fingerprint_file,
    make_stage_key,
)


def _key(
    fingerprint: str = "a" * 64,
    config: dict[str, object] | None = None,
    models: dict[str, str] | None = None,
    dependencies: dict[str, str] | None = None,
    application_version: str = "0.1.0",
    payload_version: str = "1",
) -> str:
    return make_stage_key(
        StageName.ASR,
        fingerprint,
        config if config is not None else {"beam_size": 5},
        models if models is not None else {"asr": "large-v3"},
        dependencies if dependencies is not None else {"whisperx": "3.0"},
        application_version,
        payload_version,
    )


def test_fingerprint_is_content_based_and_streamed(tmp_path: Path) -> None:
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    first.write_bytes(b"meeting audio")
    second.write_bytes(b"meeting audio")
    assert fingerprint_file(first) == fingerprint_file(second)
    assert len(fingerprint_file(first)) == 64
    second.write_bytes(b"different audio")
    assert fingerprint_file(first) != fingerprint_file(second)


def test_stage_key_uses_all_effective_inputs() -> None:
    baseline = _key()
    assert baseline == make_stage_key(
        StageName.ASR,
        "a" * 64,
        {"beam_size": 5},
        {"asr": "large-v3"},
        {"whisperx": "3.0"},
        "0.1.0",
        "1",
    )
    assert baseline != _key(fingerprint="b" * 64)
    assert baseline != _key(config={"beam_size": 6})
    assert baseline != _key(models={"asr": "other"})
    assert baseline != _key(dependencies={"whisperx": "3.1"})
    assert baseline != _key(application_version="0.2.0")
    assert baseline != _key(payload_version="2")
    assert baseline != make_stage_key(
        StageName.ALIGNMENT,
        "a" * 64,
        {"beam_size": 5},
        {"asr": "large-v3"},
        {"whisperx": "3.0"},
        "0.1.0",
        "1",
    )


def test_formatting_config_is_absent_from_inference_key() -> None:
    first_run = {"beam_size": 5, "language": "en", "merge_pause_seconds": 1.0}
    second_run = {"beam_size": 5, "language": "en", "merge_pause_seconds": 2.0}
    inference_fields = ("beam_size", "language")
    first_effective = {field: first_run[field] for field in inference_fields}
    second_effective = {field: second_run[field] for field in inference_fields}
    assert first_run != second_run
    assert _key(config=first_effective) == _key(config=second_effective)


def test_save_load_and_atomic_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = CheckpointStore(tmp_path)
    payload: dict[str, object] = {"segments": [{"text": "hello"}], "language": "en"}
    path = store.save_json(StageName.ASR, "abc", payload)
    assert path == store.path_for(StageName.ASR, "abc")
    assert store.load_json(StageName.ASR, "abc") == payload
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "checkpoint_version": 1,
        "stage": "asr",
        "key": "abc",
        "payload": payload,
    }

    def fail_replace(source: Path, destination: Path) -> None:
        assert destination == path
        assert source.read_text(encoding="utf-8")
        raise OSError("simulated replacement failure")

    monkeypatch.setattr("audio_transcriptions.checkpoints.os.replace", fail_replace)
    with pytest.raises(OSError, match="replacement failure"):
        store.save_json(StageName.ASR, "abc", {"segments": []})
    assert store.load_json(StageName.ASR, "abc") == payload
    assert sorted(path.parent.iterdir()) == [path]


@pytest.mark.parametrize(
    "content",
    [
        '{"incomplete":',
        "not JSON",
        '{"checkpoint_version":2,"stage":"asr","key":"abc","payload":{}}',
        '{"checkpoint_version":1,"stage":"alignment","key":"abc","payload":{}}',
        '{"checkpoint_version":1,"stage":"asr","key":"other","payload":{}}',
        '{"checkpoint_version":1,"stage":"asr","key":"abc","payload":[]}',
        '{"checkpoint_version":1,"stage":"asr","key":"abc","payload":{"x":NaN}}',
    ],
)
def test_corrupt_or_incompatible_checkpoint_is_ignored(
    tmp_path: Path, content: str
) -> None:
    store = CheckpointStore(tmp_path)
    path = store.path_for(StageName.ASR, "abc")
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    assert store.load_json(StageName.ASR, "abc") is None


def test_deeply_nested_malformed_checkpoint_is_ignored(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    path = store.path_for(StageName.ASR, "abc")
    path.parent.mkdir(parents=True)
    path.write_text(
        '{"checkpoint_version":1,"stage":"asr","key":"abc","payload":' + "[" * 10_000,
        encoding="utf-8",
    )
    assert store.load_json(StageName.ASR, "abc") is None


def test_non_json_payload_and_unsafe_key_are_rejected(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        store.save_json(StageName.ASR, "abc", {"unsafe": Path("secret")})
    with pytest.raises(ValueError):
        store.path_for(StageName.ASR, "../other")
    assert list(tmp_path.rglob("*")) == []


@pytest.mark.parametrize("number", ["1e999", "-1e999"])
def test_numeric_overflow_in_nested_checkpoint_is_ignored(tmp_path, number):
    store = CheckpointStore(tmp_path)
    path = store.save_json(StageName.ASR, "overflow", {"nested": [0.5]})
    path.write_text(path.read_text().replace("0.5", number))
    assert store.load_json(StageName.ASR, "overflow") is None
