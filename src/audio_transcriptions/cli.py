"""One-file transcription and explicit online model preparation commands."""

import argparse
import logging
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from audio_transcriptions.config import (
    ConfigurationError,
    ProjectPaths,
    TranscribeOptions,
)

if TYPE_CHECKING:
    from audio_transcriptions.pipeline import RunResult


class _Once(argparse.Action):
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(
                self, f"{option_string} may only be supplied once"
            )
        setattr(namespace, self.dest, values)


def build_parser() -> argparse.ArgumentParser:
    """Build the small public command surface without importing ML libraries."""
    parser = argparse.ArgumentParser(
        description="Transcribe one recording locally on CUDA.",
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "prepare-models",
        help="prepare all models online using HF_TOKEN, then verify offline loads",
        description=(
            "Prepare models in .models/ using HF_TOKEN from the environment or .env. "
            "This is the online command; every model is then verified offline."
        ),
        allow_abbrev=False,
    )
    transcribe = commands.add_parser(
        "transcribe",
        help="transcribe one file; a new language may download an alignment model",
        description=(
            "Transcribe exactly one existing file. Run prepare-models first. "
            "A new language may download its WhisperX alignment model. "
            "Outputs go to outputs/; checkpoints go to .cache/audio-transcriptions/."
        ),
        allow_abbrev=False,
    )
    transcribe.add_argument("input_path", type=Path, help="one recording file")
    transcribe.add_argument(
        "--language",
        default=None,
        help="language code override, e.g. de or fr (default: WhisperX detects it)",
    )
    transcribe.add_argument("--batch-size", type=int, default=4, help="default: 4")
    transcribe.add_argument("--beam-size", type=int, default=5, help="default: 5")
    transcribe.add_argument(
        "--no-align", action="store_true", help="disable forced word alignment"
    )
    transcribe.add_argument(
        "--num-speakers",
        type=int,
        help="exact speaker count (default: 3 unless a range is supplied)",
    )
    transcribe.add_argument(
        "--auto-speakers",
        action="store_true",
        help="let diarization detect the speaker count instead of defaulting to 3",
    )
    transcribe.add_argument("--min-speakers", type=int, help="minimum speaker count")
    transcribe.add_argument("--max-speakers", type=int, help="maximum speaker count")
    transcribe.add_argument(
        "--force", action="store_true", help="recompute all cached stages"
    )
    evaluation = commands.add_parser(
        "evaluate",
        help="compare one trusted gold JSON with one hypothesis JSON",
        description=(
            "Evaluate project schema 1.0 JSON without inference models. "
            "Reports go to a new comparison directory under outputs/evaluation/."
        ),
        allow_abbrev=False,
    )
    evaluation.add_argument("--reference", type=Path, required=True, action=_Once)
    evaluation.add_argument("--hypothesis", type=Path, required=True, action=_Once)
    return parser


def _project_paths() -> ProjectPaths:
    root = Path.cwd().resolve()
    return ProjectPaths(
        root=root,
        recordings=root / "recordings",
        outputs=root / "outputs",
        cache=root / ".cache" / "audio-transcriptions",
        models=root / ".models",
    )


def _configure_environment(paths: ProjectPaths, *, offline: bool) -> None:
    # Set these before importing or constructing concrete inference runtimes:
    # HF and Transformers also cache some environment options at import time.
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = str(int(offline))
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    os.environ["TORCH_HOME"] = str(paths.models / "torch")
    os.environ["NLTK_DATA"] = str(paths.models / "nltk")
    if offline:
        os.environ.pop("HF_TOKEN", None)


@contextmanager
def _quiet_runtime() -> Iterator[None]:
    """Keep library progress, detected text and loader diagnostics off the CLI."""
    previous_logging_level = logging.root.manager.disable
    with (
        open(os.devnull, "w", encoding="utf-8") as sink,
        redirect_stdout(sink),
        redirect_stderr(sink),
    ):
        try:
            logging.disable(logging.CRITICAL)
            yield
        finally:
            logging.disable(previous_logging_level)


def _transcribe(options: TranscribeOptions, paths: ProjectPaths) -> "RunResult":
    started_at = perf_counter()
    from audio_transcriptions.model_assets import (
        WhisperXModelRuntime,
        verify_models_offline,
    )

    prepared = verify_models_offline(paths.models, WhisperXModelRuntime())
    from audio_transcriptions.pipeline import PipelineDependencies, run_transcription

    return run_transcription(
        options,
        paths,
        PipelineDependencies(model_revisions=prepared.revisions, started_at=started_at),
    )


def _prepare(paths: ProjectPaths) -> None:
    from dotenv import dotenv_values

    from audio_transcriptions.model_assets import WhisperXModelRuntime, prepare_models

    # No token flag, configuration field, log, result, or module-level secret.
    # The process environment wins; dotenv_values avoids exporting file secrets.
    token = os.environ.get("HF_TOKEN") or dotenv_values(paths.root / ".env").get(
        "HF_TOKEN"
    )
    prepare_models(paths.models, token or None, WhisperXModelRuntime())


def _failure(error: Exception, *, preparing: bool) -> tuple[int, str] | None:
    """Classify explicit failures, including the pipeline's stage cause wrappers."""
    from audio_transcriptions.model_assets import ModelPreparationError
    from audio_transcriptions.stages.asr import MediaDecodeError
    from audio_transcriptions.stages.diarization import DiarizationError

    # Unwrap generic stage RuntimeErrors only. Explicit domain boundaries own
    # their lower-level failures (e.g. MediaDecodeError caused by invalid JSON).
    # Unrelated exception contexts must never change the failure category.
    seen: set[int] = set()
    cause: BaseException = error
    while type(cause) is RuntimeError and cause.__cause__ is not None:
        if id(cause) in seen:
            return None
        seen.add(id(cause))
        cause = cause.__cause__
    if isinstance(cause, ConfigurationError):
        return 2, str(cause)
    if isinstance(cause, ModelPreparationError):
        if preparing:
            return 1, (
                "Model preparation failed; check HF_TOKEN, pyannote model access, "
                "network access and CUDA dependencies."
            )
        return 3, (
            "Model assets are missing or unavailable; run prepare-models for core "
            "models, or check network access for a new language's alignment model."
        )
    if isinstance(cause, (MediaDecodeError, DiarizationError, OSError, RuntimeError)):
        return (
            1,
            "Processing failed; check the recording, disk access and CUDA runtime.",
        )
    return None


def _evaluate(reference: Path, hypothesis: Path) -> int:
    from audio_transcriptions.evaluation import (
        EvaluationError,
        evaluate,
        render_evaluation_reports,
    )

    try:
        with _quiet_runtime():
            result = evaluate(reference, hypothesis)
    except (EvaluationError, OSError):
        print(
            "error: Evaluation requires readable project schema 1.0 JSON with "
            "valid segments, turns and measurements; cpWER supports at most "
            "12 speakers per source.",
            file=sys.stderr,
        )
        return 2
    try:
        outputs = render_evaluation_reports(
            result, _project_paths().outputs / "evaluation"
        )
    except OSError:
        print(
            "error: Could not write evaluation reports; check disk access.",
            file=sys.stderr,
        )
        return 1
    print(outputs.markdown_path)
    print(outputs.json_path)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run a command and return its documented status without printing transcript text."""
    parser = build_parser()
    try:
        arguments = parser.parse_args(argv)
    except SystemExit as exit_status:
        return int(exit_status.code or 0)

    if arguments.command == "evaluate":
        return _evaluate(arguments.reference, arguments.hypothesis)

    preparing = arguments.command == "prepare-models"
    try:
        if not preparing and arguments.auto_speakers and any(
            count is not None
            for count in (
                arguments.num_speakers,
                arguments.min_speakers,
                arguments.max_speakers,
            )
        ):
            raise ConfigurationError(
                "auto_speakers cannot be combined with speaker count constraints"
            )
        # Configuration and file validation precede any pipeline construction.
        options = (
            None
            if preparing
            else TranscribeOptions(
                input_path=arguments.input_path,
                language=arguments.language,
                batch_size=arguments.batch_size,
                beam_size=arguments.beam_size,
                align=not arguments.no_align,
                num_speakers=(
                    3
                    if not arguments.auto_speakers
                    and arguments.num_speakers is None
                    and arguments.min_speakers is None
                    and arguments.max_speakers is None
                    else arguments.num_speakers
                ),
                min_speakers=arguments.min_speakers,
                max_speakers=arguments.max_speakers,
                force=arguments.force,
            ).validated()
        )
        paths = _project_paths()
        # Model preparation remains explicit. A newly detected language may
        # download its WhisperX alignment model on the first transcription.
        _configure_environment(paths, offline=False)
        if not preparing:
            os.environ.pop("HF_TOKEN", None)
        started = perf_counter()
        with _quiet_runtime():
            if preparing:
                _prepare(paths)
                result = None
            else:
                assert options is not None
                result = _transcribe(options, paths)
        elapsed = perf_counter() - started
    except (ValueError, RuntimeError, OSError) as error:
        failure = _failure(error, preparing=preparing)
        if failure is None:
            raise
        code, message = failure
        print(f"error: {message}", file=sys.stderr)
        return code

    if result is None:
        print(paths.models)
        print(f"Models prepared and verified offline; runtime={elapsed:.2f}s")
    else:
        print(result.outputs.markdown_path)
        print(result.outputs.json_path)
        reuse = result.reuse
        stages = " ".join(
            f"{name}={'reused' if reused else 'ran'}"
            for name, reused in (
                ("asr", reuse.asr),
                ("alignment", reuse.alignment),
                ("diarization", reuse.diarization),
                ("assignment", reuse.assignment),
            )
        )
        print(f"{stages}; runtime={elapsed:.2f}s")
    return 0
