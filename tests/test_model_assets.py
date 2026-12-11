"""Model preparation is injectable, credential-safe, and verified offline."""

import logging
import os
import subprocess
import sys
import traceback
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from audio_transcriptions.model_assets import (
    DIARIZATION_MODEL,
    ModelPreparationError,
    WhisperXModelRuntime,
    prepare_models,
    verify_models_offline,
)


class FakeRuntime:
    def resolved_revisions(self):
        from audio_transcriptions.domain import ModelRevisions

        return ModelRevisions("a" * 40, "b" * 40)

    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def check_environment(self, offline: bool) -> None:
        assert os.environ["HF_HUB_OFFLINE"] == str(int(offline))
        assert os.environ["TRANSFORMERS_OFFLINE"] == str(int(offline))
        assert os.environ["HF_DATASETS_OFFLINE"] == str(int(offline))
        assert os.environ["PYANNOTE_METRICS_ENABLED"] == "0"
        assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"

    def load_asr_vad(self, cache_dir: Path, *, local_files_only: bool) -> None:
        self.check_environment(local_files_only)
        self.calls.append(("asr_vad", cache_dir, local_files_only))

    def load_aligner(
        self, language: str, cache_dir: Path, *, local_files_only: bool
    ) -> None:
        self.check_environment(local_files_only)
        self.calls.append(("align", language, cache_dir, local_files_only))

    def load_diarization(
        self,
        model_name: str,
        cache_dir: Path,
        *,
        token: str | None,
        local_files_only: bool,
    ) -> None:
        self.check_environment(local_files_only)
        self.calls.append(("diarize", model_name, cache_dir, token, local_files_only))


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch) -> None:
    for name in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "PYANNOTE_METRICS_ENABLED",
        "HF_HUB_DISABLE_TELEMETRY",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "TORCH_HOME",
        "NLTK_DATA",
    ):
        monkeypatch.delenv(name, raising=False)


def test_preparation_loads_required_models_then_verifies_without_token(
    tmp_path: Path,
) -> None:
    runtime = FakeRuntime()
    prepared = prepare_models(tmp_path, "hf_private_secret", runtime)
    expected_online = [
        ("asr_vad", tmp_path, False),
        ("align", "de", tmp_path, False),
        ("align", "en", tmp_path, False),
        ("diarize", DIARIZATION_MODEL, tmp_path, "hf_private_secret", False),
    ]
    assert runtime.calls[:4] == expected_online
    assert runtime.calls[4:] == [
        ("asr_vad", tmp_path, True),
        ("align", "de", tmp_path, True),
        ("align", "en", tmp_path, True),
        ("diarize", DIARIZATION_MODEL, tmp_path, None, True),
    ]
    assert prepared.offline_verified
    assert prepared.asr_model == "large-v3"
    assert prepared.diarization_model == "pyannote/speaker-diarization-community-1"
    assert "hf_private_secret" not in repr(prepared)


def test_offline_verification_sets_flags_before_any_load(tmp_path: Path) -> None:
    runtime = FakeRuntime()
    result = verify_models_offline(tmp_path, runtime)
    assert result.offline_verified
    assert len(runtime.calls) == 4
    assert all(call[-1] is True for call in runtime.calls)
    assert runtime.calls[-1][-2] is None


def test_loader_output_and_exception_cannot_expose_token(
    tmp_path: Path, capsys, caplog
) -> None:
    secret = "hf_private_secret"

    class FailingRuntime(FakeRuntime):
        def load_diarization(self, model_name, cache_dir, *, token, local_files_only):
            print(secret)
            logging.getLogger(__name__).error("failed with %s", secret)
            raise RuntimeError(secret)

    with pytest.raises(ModelPreparationError) as error:
        prepare_models(tmp_path, secret, FailingRuntime())
    assert secret not in "".join(traceback.format_exception(error.value))
    assert error.value.__context__ is None
    assert error.value.__cause__ is None
    assert secret not in repr(error.value)
    output = capsys.readouterr()
    assert secret not in output.out + output.err + caplog.text
    assert "HF_TOKEN" in str(error.value)


def test_offline_load_failure_does_not_claim_success(tmp_path: Path) -> None:
    class FailingRuntime(FakeRuntime):
        def load_asr_vad(self, cache_dir, *, local_files_only):
            if local_files_only:
                raise FileNotFoundError("missing assets")

    with pytest.raises(ModelPreparationError, match="offline"):
        prepare_models(tmp_path, "hf_secret", FailingRuntime())


def test_imports_do_not_load_inference_libraries() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import audio_transcriptions.measurements; import audio_transcriptions.model_assets; assert 'torch' not in sys.modules; assert 'whisperx' not in sys.modules; assert 'pyannote.audio' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def fake_libraries(monkeypatch, tmp_path: Path):
    modules = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True), device=lambda name: name
        ),
        "whisperx": SimpleNamespace(
            __file__=str(tmp_path / "whisperx" / "__init__.py")
        ),
        "torchaudio": SimpleNamespace(),
        "nltk": SimpleNamespace(),
        "huggingface_hub": SimpleNamespace(),
        "pyannote.audio": SimpleNamespace(),
        "whisperx.vads.pyannote": SimpleNamespace(),
    }
    monkeypatch.setattr(
        "audio_transcriptions.model_assets.import_module", lambda name: modules[name]
    )
    return modules


def cached_asr_snapshot(cache_dir: Path) -> Path:
    repository = (
        cache_dir / "asr" / "models--Systran--faster-whisper-large-v3"
    )
    revision = "a" * 40
    (repository / "refs").mkdir(parents=True)
    (repository / "refs" / "main").write_text(revision)
    snapshot = repository / "snapshots" / revision
    snapshot.mkdir(parents=True)
    for filename in (
        "config.json",
        "model.bin",
        "preprocessor_config.json",
        "tokenizer.json",
        "vocabulary.json",
    ):
        (snapshot / filename).write_bytes(b"test fixture")
    return snapshot


@pytest.mark.parametrize(
    "missing",
    [
        "config.json",
        "model.bin",
        "preprocessor_config.json",
        "tokenizer.json",
        "vocabulary.json",
    ],
)
def test_incomplete_asr_cache_never_calls_loader_with_hub_already_imported(
    monkeypatch, tmp_path: Path, missing: str
) -> None:
    cache_dir = tmp_path / "hf_private_path_marker"
    modules = fake_libraries(monkeypatch, tmp_path)
    snapshot = cached_asr_snapshot(cache_dir)
    (snapshot / missing).unlink()
    vad_file = cache_dir / "vad" / "pytorch_model.bin"
    vad_file.parent.mkdir()
    vad_file.write_bytes(b"test fixture")
    calls = []

    # Model construction imported HF before offline verification changed the
    # environment. Its cached constant remains false, as in the reported probe.
    constants = SimpleNamespace(HF_HUB_OFFLINE=False)
    hub = modules["huggingface_hub"]
    hub.constants = constants
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", constants)

    def network(*args, **kwargs):
        calls.append("network")
        raise AssertionError("Network must not be attempted")

    def vad(*args, **kwargs):
        calls.append("vad")
        return object()

    def asr_loader(*args, **kwargs):
        calls.append("asr_loader")
        # Reproduce faster-whisper's tokenizer fallback for an incomplete cache.
        hub.hf_hub_download("openai/whisper-tiny", "tokenizer.json")

    hub.hf_hub_download = network
    hub.snapshot_download = network
    modules["whisperx.vads.pyannote"].Pyannote = vad
    modules["whisperx"].load_model = asr_loader
    monkeypatch.setattr("audio_transcriptions.model_assets.release_cuda", lambda: None)
    runtime = WhisperXModelRuntime()
    assert constants.HF_HUB_OFFLINE is False
    with pytest.raises(ModelPreparationError, match="offline") as error:
        verify_models_offline(cache_dir, runtime)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert constants.HF_HUB_OFFLINE is False
    assert calls == []
    assert error.value.__context__ is None
    assert "hf_private_path_marker" not in "".join(
        traceback.format_exception(error.value)
    )
    assert str(cache_dir) not in str(error.value)
    assert "preparation online" in str(error.value)


@pytest.mark.parametrize(
    "problem", ["empty_tokenizer", "broken_tokenizer", "invalid_ref", "missing_ref"]
)
def test_offline_asr_preflight_rejects_invalid_local_files_safely(
    monkeypatch, tmp_path: Path, problem: str
) -> None:
    cache_dir = tmp_path / "hf_private_path_marker"
    fake_libraries(monkeypatch, tmp_path)
    snapshot = cached_asr_snapshot(cache_dir)
    if problem == "empty_tokenizer":
        (snapshot / "tokenizer.json").write_bytes(b"")
    elif problem == "broken_tokenizer":
        (snapshot / "tokenizer.json").unlink()
        (snapshot / "tokenizer.json").symlink_to(snapshot / "missing")
    elif problem == "invalid_ref":
        (snapshot.parent.parent / "refs" / "main").write_text(
            "../../hf_private_path_marker"
        )
    else:
        (snapshot.parent.parent / "refs" / "main").unlink()
    vad_file = cache_dir / "vad" / "pytorch_model.bin"
    vad_file.parent.mkdir()
    vad_file.write_bytes(b"test fixture")
    with pytest.raises(
        ModelPreparationError, match="ASR cache.*preparation online"
    ) as error:
        WhisperXModelRuntime().load_asr_vad(cache_dir, local_files_only=True)
    assert error.value.__context__ is None
    assert "hf_private_path_marker" not in "".join(
        traceback.format_exception(error.value)
    )


@pytest.mark.parametrize("fail", [False, True])
def test_real_asr_adapter_drops_all_models_before_release(
    monkeypatch, tmp_path: Path, fail: bool
) -> None:
    modules = fake_libraries(monkeypatch, tmp_path)
    snapshot = cached_asr_snapshot(tmp_path)
    model_refs = []
    calls = []

    class Model:
        pass

    def make_model(*args, **kwargs):
        model = Model()
        model_refs.append(weakref.ref(model))
        return model

    def load_model(*args, **kwargs):
        calls.append(
            (args, {key: value for key, value in kwargs.items() if key != "vad_model"})
        )
        if fail:
            raise ValueError("load failed")
        return make_model()

    modules["whisperx.vads.pyannote"].Pyannote = make_model
    modules["whisperx"].load_model = load_model
    vad_file = tmp_path / "vad" / "pytorch_model.bin"
    vad_file.parent.mkdir()
    vad_file.write_bytes(b"test fixture")
    released = []

    def release():
        assert all(ref() is None for ref in model_refs)
        released.append(True)

    monkeypatch.setattr("audio_transcriptions.model_assets.release_cuda", release)
    runtime = WhisperXModelRuntime()
    if fail:
        with pytest.raises(ModelPreparationError):
            runtime.load_asr_vad(tmp_path, local_files_only=True)
    else:
        runtime.load_asr_vad(tmp_path, local_files_only=True)
    assert released == [True]
    assert calls[0][0] == (str(snapshot), "cuda")
    assert calls[0][1]["local_files_only"] is True
    assert calls[0][1]["compute_type"] == "float16"
    assert calls[0][1]["use_auth_token"] is False


def test_real_runtime_rejects_missing_cuda(monkeypatch, tmp_path: Path) -> None:
    modules = fake_libraries(monkeypatch, tmp_path)
    modules["torch"].cuda.is_available = lambda: False
    with pytest.raises(ModelPreparationError, match="CUDA"):
        WhisperXModelRuntime()


def test_missing_offline_vad_is_rejected_before_any_download(
    monkeypatch, tmp_path: Path
) -> None:
    fake_libraries(monkeypatch, tmp_path)
    monkeypatch.setattr("audio_transcriptions.model_assets.release_cuda", lambda: None)
    with pytest.raises(FileNotFoundError):
        WhisperXModelRuntime().load_asr_vad(tmp_path, local_files_only=True)


def test_offline_aligner_requires_local_checkpoint_and_sentence_data(
    monkeypatch, tmp_path: Path
) -> None:
    modules = fake_libraries(monkeypatch, tmp_path)
    modules["nltk"].data = SimpleNamespace(path=[], find=lambda *args, **kwargs: None)
    monkeypatch.setattr("audio_transcriptions.model_assets.release_cuda", lambda: None)
    with pytest.raises(FileNotFoundError):
        WhisperXModelRuntime().load_aligner("de", tmp_path, local_files_only=True)


@pytest.mark.parametrize(
    ("offline", "token", "expected_auth"),
    [(False, "hf_secret", "hf_secret"), (False, None, False), (True, None, False)],
)
def test_real_diarization_uses_snapshot_local_path_and_explicit_auth(
    monkeypatch, tmp_path: Path, offline: bool, token: str | None, expected_auth
) -> None:
    modules = fake_libraries(monkeypatch, tmp_path)
    snapshot_calls = []
    pipeline_calls = []
    refs = []

    class Pipeline:
        def to(self, device):
            assert device == "cuda"
            return self

    def snapshot_download(*args, **kwargs):
        snapshot_calls.append((args, kwargs))
        return str(tmp_path / "snapshot")

    def from_pretrained(*args, **kwargs):
        pipeline_calls.append((args, kwargs))
        model = Pipeline()
        refs.append(weakref.ref(model))
        return model

    modules["huggingface_hub"].snapshot_download = snapshot_download
    modules["pyannote.audio"].Pipeline = SimpleNamespace(
        from_pretrained=from_pretrained
    )
    released = []

    def release():
        assert all(ref() is None for ref in refs)
        released.append(True)

    monkeypatch.setattr("audio_transcriptions.model_assets.release_cuda", release)
    WhisperXModelRuntime().load_diarization(
        DIARIZATION_MODEL,
        tmp_path,
        token=token,
        local_files_only=offline,
    )
    assert snapshot_calls[0][1]["local_files_only"] is offline
    assert snapshot_calls[0][1]["token"] == expected_auth
    assert pipeline_calls[0][0] == (str(tmp_path / "snapshot"),)
    assert pipeline_calls[0][1]["token"] is False
    assert released == [True]


def test_offline_aligner_does_not_download_missing_sentence_data(
    monkeypatch, tmp_path: Path
) -> None:
    modules = fake_libraries(monkeypatch, tmp_path)
    alignment_dir = tmp_path / "align"
    alignment_dir.mkdir()
    (alignment_dir / "wav2vec2_fairseq_base_ls960_asr_ls960.pth").touch()

    def missing(*args, **kwargs):
        raise LookupError("sentence data missing")

    modules["nltk"].data = SimpleNamespace(path=[], find=missing)
    with pytest.raises(FileNotFoundError, match="sentence"):
        WhisperXModelRuntime().load_aligner("en", tmp_path, local_files_only=True)


def test_real_aligner_uses_local_files_and_releases_model(
    monkeypatch, tmp_path: Path
) -> None:
    modules = fake_libraries(monkeypatch, tmp_path)
    alignment_dir = tmp_path / "align"
    alignment_dir.mkdir()
    (alignment_dir / "wav2vec2_fairseq_base_ls960_asr_ls960.pth").touch()
    modules["nltk"].data = SimpleNamespace(path=[], find=lambda *args, **kwargs: None)
    calls = []
    refs = []

    class Model:
        pass

    def load_model(*args, **kwargs):
        calls.append((args, kwargs))
        model = Model()
        refs.append(weakref.ref(model))
        return model, {"language": "en"}

    def release():
        assert len(refs) == 1
        assert refs[0]() is None

    modules["whisperx"].load_align_model = load_model
    monkeypatch.setattr("audio_transcriptions.model_assets.release_cuda", release)
    WhisperXModelRuntime().load_aligner("en", tmp_path, local_files_only=True)
    assert calls == [
        (("en", "cuda"), {"model_dir": str(alignment_dir), "model_cache_only": True})
    ]


def test_preparation_persists_only_verified_immutable_identities(tmp_path):
    import json

    prepared = prepare_models(tmp_path, "hf_private_secret", FakeRuntime())
    assert prepared.revisions is not None
    receipt = json.loads((tmp_path / "model-revisions.json").read_text())
    assert receipt == {"asr": "a" * 40, "diarization": "b" * 40}
    assert "hf_private_secret" not in json.dumps(receipt)
    assert str(tmp_path) not in json.dumps(receipt)


def test_runtime_reports_loaded_snapshots_even_if_main_moves(
    monkeypatch,
    tmp_path,
    prepared_cache,
):
    modules = fake_libraries(monkeypatch, tmp_path)
    (prepared_cache / "vad").mkdir()
    (prepared_cache / "vad/pytorch_model.bin").write_bytes(b"vad")
    modules["whisperx.vads.pyannote"].Pyannote = lambda *args, **kwargs: object()
    modules["whisperx"].load_model = lambda *args, **kwargs: object()
    snapshot = (
        prepared_cache
        / "huggingface/models--pyannote--speaker-diarization-community-1/snapshots"
        / ("b" * 40)
    )
    modules["huggingface_hub"].snapshot_download = lambda *args, **kwargs: str(snapshot)
    modules["pyannote.audio"].Pipeline = SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: SimpleNamespace(to=lambda device: None)
    )
    monkeypatch.setattr("audio_transcriptions.model_assets.release_cuda", lambda: None)
    runtime = WhisperXModelRuntime()
    runtime.load_asr_vad(prepared_cache, local_files_only=True)
    runtime.load_diarization(
        DIARIZATION_MODEL, prepared_cache, token=None, local_files_only=True
    )
    for ref in prepared_cache.rglob("refs/main"):
        ref.write_text("c" * 40)
    assert runtime.resolved_revisions().asr == "a" * 40
    assert runtime.resolved_revisions().diarization == "b" * 40
