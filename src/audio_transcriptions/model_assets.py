"""Prepare the complete local model set and prove that it reloads offline.

The runtime is injected so configuration, orchestration, and unit tests never
import inference libraries. Preparation is a sequential, process-wide operation:
offline flags, NLTK paths, and loader-output suppression affect the process.
"""

import io
import json
import logging
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

from audio_transcriptions.domain import ModelRevisions
from audio_transcriptions.measurements import release_cuda

ASR_MODEL = "large-v3"
# The locked faster-whisper 1.2.1 mapping for large-v3. Resolve its cached
# main ref ourselves so preflight never enters a Hub/network-capable loader.
_ASR_CACHE_REPOSITORY = "models--Systran--faster-whisper-large-v3"
_ASR_REQUIRED_FILES = (
    "config.json",
    "model.bin",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
)
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
ALIGNMENT_MODELS = (
    ("de", "VOXPOPULI_ASR_BASE_10K_DE"),
    ("en", "WAV2VEC2_ASR_BASE_960H"),
)
# TorchAudio 2.8's defaults bypass HF offline mode. Refuse missing local files
# before invoking these bundles, which otherwise initiate an HTTPS download.
_ALIGNMENT_CHECKPOINTS = {
    "de": "wav2vec2_voxpopuli_base_10k_asr_de.pt",
    "en": "wav2vec2_fairseq_base_ls960_asr_ls960.pth",
}
_NLTK_LANGUAGES = {"de": "german", "en": "english"}


class ModelPreparationError(RuntimeError):
    """A public, credential-free model-loading failure."""


def _offline_asr_snapshot(cache_dir: Path, revision: str | None = None) -> Path:
    """Resolve and validate one immutable cached revision without Hub calls.

    faster-whisper's local_files_only does not apply to its tokenizer fallback.
    Requiring the complete converted model, especially tokenizer.json, prevents
    that fallback even when HF's import-time offline constant remains false.
    """
    repository = cache_dir / "asr" / _ASR_CACHE_REPOSITORY
    snapshot = None
    complete = False
    try:
        revision = (
            revision
            or (repository / "refs" / "main").read_text(encoding="ascii").strip()
        )
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            snapshot = repository / "snapshots" / revision
            complete = all(
                (snapshot / name).is_file() and (snapshot / name).stat().st_size > 0
                for name in _ASR_REQUIRED_FILES
            )
    except (OSError, UnicodeError):
        pass
    # Do not retain a filesystem exception's path or context in public errors.
    if snapshot is None or not complete:
        raise ModelPreparationError(
            "Offline ASR cache is incomplete; run model preparation online "
            "to restore required model and tokenizer files."
        )
    return snapshot


def _offline_diarization_snapshot(cache_dir: Path, revision: str | None = None) -> Path:
    repository = (
        cache_dir / "huggingface" / "models--pyannote--speaker-diarization-community-1"
    )
    try:
        revision = (
            revision or (repository / "refs/main").read_text(encoding="ascii").strip()
        )
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            snapshot = repository / "snapshots" / revision
            if (snapshot / "config.yaml").is_file():
                return snapshot
    except (OSError, UnicodeError):
        pass
    raise ModelPreparationError(
        "Offline diarization assets are missing; prepare models."
    )


def resolve_model_revisions(cache_dir: Path) -> ModelRevisions:
    """Resolve mutable refs once, before keys or loaders, without Hub/network IO."""
    return ModelRevisions(
        _offline_asr_snapshot(cache_dir).name,
        _offline_diarization_snapshot(cache_dir).name,
    )


def _persist_revisions(cache_dir: Path, revisions: ModelRevisions) -> None:
    # Informational preparation receipt, never trusted in place of actual refs.
    descriptor, name = tempfile.mkstemp(prefix=".revisions-", dir=cache_dir)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(asdict(revisions), stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, cache_dir / "model-revisions.json")
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class PreparedModels:
    """Public model identities, returned only after a complete offline reload."""

    cache_dir: Path
    offline_verified: bool
    revisions: ModelRevisions | None = None
    asr_model: str = ASR_MODEL
    alignment_models: tuple[tuple[str, str], ...] = ALIGNMENT_MODELS
    diarization_model: str = DIARIZATION_MODEL


class ModelRuntime(Protocol):
    """Load each asset group, then release all of its model references."""

    def resolved_revisions(self) -> ModelRevisions: ...

    def load_asr_vad(self, cache_dir: Path, *, local_files_only: bool) -> None: ...

    def load_aligner(
        self, language: str, cache_dir: Path, *, local_files_only: bool
    ) -> None: ...

    def load_diarization(
        self,
        model_name: str,
        cache_dir: Path,
        *,
        token: str | None,
        local_files_only: bool,
    ) -> None: ...


def _configure_environment(cache_dir: Path, *, offline: bool) -> None:
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = str(int(offline))
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["TORCH_HOME"] = str(cache_dir / "torch")
    os.environ["NLTK_DATA"] = str(cache_dir / "nltk")


def _load_safely(operation: Callable[[], None], *, offline: bool) -> None:
    # Libraries may print HTTP errors or attach request headers to exceptions.
    # Suppress loader diagnostics; never interpolate or chain a raw exception.
    failed = False
    previous_logging_level = logging.root.manager.disable
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        try:
            logging.disable(logging.CRITICAL)
            operation()
        except Exception:  # noqa: BLE001 - every external loader error must be sanitized
            failed = True
        finally:
            logging.disable(previous_logging_level)
    # Raising outside the except suite also avoids retaining a secret-bearing
    # __context__, which `raise ... from None` alone would merely hide.
    if failed:
        if offline:
            raise ModelPreparationError(
                "Required offline model assets are missing or incompatible; "
                "run model preparation online."
            )
        raise ModelPreparationError(
            "Model preparation failed. Check HF_TOKEN, model access conditions "
            "for pyannote/speaker-diarization-community-1, network access, "
            "and the compatible CUDA dependencies."
        )


def _load_models(
    cache_dir: Path, token: str | None, runtime: ModelRuntime, *, offline: bool
) -> PreparedModels:
    _configure_environment(cache_dir, offline=offline)
    _load_safely(
        lambda: runtime.load_asr_vad(cache_dir, local_files_only=offline),
        offline=offline,
    )
    for language, _ in ALIGNMENT_MODELS:
        _load_safely(
            partial(
                runtime.load_aligner, language, cache_dir, local_files_only=offline
            ),
            offline=offline,
        )
    _load_safely(
        lambda: runtime.load_diarization(
            DIARIZATION_MODEL,
            cache_dir,
            token=token,
            local_files_only=offline,
        ),
        offline=offline,
    )
    revisions = runtime.resolved_revisions() if offline else None
    if revisions is not None:
        _persist_revisions(cache_dir, revisions)
    return PreparedModels(
        cache_dir=cache_dir, offline_verified=offline, revisions=revisions
    )


def prepare_models(
    cache_dir: Path, token: str | None, runtime: ModelRuntime
) -> PreparedModels:
    """Download/load all assets, then repeat every load without credentials.

    Pass ProjectPaths.models as cache_dir. The token is used only for the online
    diarization loader, never stored in an environment variable or result.
    """
    cache_dir = cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    _load_models(cache_dir, token, runtime, offline=False)
    return verify_models_offline(cache_dir, runtime)


def verify_models_offline(cache_dir: Path, runtime: ModelRuntime) -> PreparedModels:
    """Load every required asset locally; leave the process in offline mode."""
    return _load_models(cache_dir.expanduser().resolve(), None, runtime, offline=True)


def _warm_and_release(operation: Callable[[], None]) -> None:
    """Discard loader tracebacks too, before collecting and emptying CUDA."""
    failed = False
    try:
        operation()
    except Exception:  # noqa: BLE001 - discard model-bearing loader tracebacks
        failed = True
    finally:
        release_cuda()
    if failed:
        raise ModelPreparationError("Model assets could not be loaded on CUDA.")


class WhisperXModelRuntime:
    """CUDA-only adapters for the dependency versions recorded in uv.lock.

    Libraries are imported only when constructing this runtime. Each loader
    holds models only in its local scope and releases them before CUDA cleanup.
    Explicit local-file flags and local pyannote snapshots enforce offline loads
    even when HF/Transformers modules were imported before offline flags changed.
    """

    def __init__(self) -> None:
        self._asr_revision: str | None = None
        self._diarization_revision: str | None = None
        os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        self._torch: Any = import_module("torch")
        if not self._torch.cuda.is_available():
            raise ModelPreparationError(
                "CUDA is required; check GPU visibility and the NVIDIA driver."
            )
        self._whisperx: Any = import_module("whisperx")
        self._torchaudio: Any = import_module("torchaudio")
        self._nltk: Any = import_module("nltk")
        self._hub: Any = import_module("huggingface_hub")
        self._pyannote: Any = import_module("pyannote.audio")

    def resolved_revisions(self) -> ModelRevisions:
        if self._asr_revision is None or self._diarization_revision is None:
            raise ModelPreparationError(
                "Offline model revisions have not been verified."
            )
        return ModelRevisions(self._asr_revision, self._diarization_revision)

    def load_asr_vad(self, cache_dir: Path, *, local_files_only: bool) -> None:
        vad_file = cache_dir / "vad" / "pytorch_model.bin"
        if not local_files_only:
            vad_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(
                Path(self._whisperx.__file__).parent / "assets" / "pytorch_model.bin",
                vad_file,
            )
        if not vad_file.is_file():
            raise FileNotFoundError("The local WhisperX VAD checkpoint is missing.")
        model_source = (
            str(_offline_asr_snapshot(cache_dir)) if local_files_only else ASR_MODEL
        )

        def load() -> None:
            vad = model = None
            try:
                vad_class = import_module("whisperx.vads.pyannote").Pyannote
                vad = vad_class(
                    self._torch.device("cuda"),
                    model_fp=str(vad_file),
                    vad_onset=0.5,
                    vad_offset=0.363,
                    chunk_size=30,
                )
                model = self._whisperx.load_model(
                    model_source,
                    "cuda",
                    compute_type="float16",
                    download_root=str(cache_dir / "asr"),
                    local_files_only=local_files_only,
                    use_auth_token=False,
                    vad_model=vad,
                )
            finally:
                del model, vad

        _warm_and_release(load)
        if local_files_only:
            self._asr_revision = Path(model_source).name

    def load_aligner(
        self, language: str, cache_dir: Path, *, local_files_only: bool
    ) -> None:
        if language not in _ALIGNMENT_CHECKPOINTS:
            raise ValueError("Only German and English alignment are supported.")
        alignment_dir = cache_dir / "align"
        if (
            local_files_only
            and not (alignment_dir / _ALIGNMENT_CHECKPOINTS[language]).is_file()
        ):
            raise FileNotFoundError("The local alignment checkpoint is missing.")
        alignment_dir.mkdir(parents=True, exist_ok=True)
        nltk_dir = str(cache_dir / "nltk")
        if nltk_dir not in self._nltk.data.path:
            self._nltk.data.path.insert(0, nltk_dir)
        resource = f"tokenizers/punkt_tab/{_NLTK_LANGUAGES[language]}/"
        try:
            self._nltk.data.find(resource, paths=[nltk_dir])
        except LookupError:
            if local_files_only:
                raise FileNotFoundError(
                    "Local NLTK sentence data is missing."
                ) from None
            if not self._nltk.download(
                "punkt_tab", download_dir=nltk_dir, quiet=True, raise_on_error=True
            ):
                raise ModelPreparationError("NLTK sentence data could not be prepared.")

        def load() -> None:
            model = None
            try:
                model = self._whisperx.load_align_model(
                    language,
                    "cuda",
                    model_dir=str(alignment_dir),
                    model_cache_only=local_files_only,
                )
            finally:
                del model

        _warm_and_release(load)

    def load_diarization(
        self,
        model_name: str,
        cache_dir: Path,
        *,
        token: str | None,
        local_files_only: bool,
    ) -> None:
        def load() -> None:
            model = None
            try:
                # community-1 stores its segmentation/embedding/calibration
                # subfolders in this snapshot. Loading the local directory
                # avoids pyannote's missing local_files_only argument.
                snapshot = self._hub.snapshot_download(
                    model_name,
                    cache_dir=str(cache_dir / "huggingface"),
                    token=False if local_files_only or token is None else token,
                    local_files_only=local_files_only,
                )
                model = self._pyannote.Pipeline.from_pretrained(
                    snapshot, token=False, cache_dir=str(cache_dir / "huggingface")
                )
                if model is None:
                    raise ModelPreparationError(
                        "The local diarization pipeline is missing."
                    )
                model.to(self._torch.device("cuda"))
                if local_files_only:
                    self._diarization_revision = Path(snapshot).name
            finally:
                model = None

        _warm_and_release(load)
