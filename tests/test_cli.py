"""CLI wiring remains testable without importing any inference libraries."""

import os
import subprocess
import sys
from dataclasses import replace
from unittest.mock import Mock

import pytest

from audio_transcriptions import cli, model_assets, pipeline
from audio_transcriptions.config import ConfigurationError, ProjectPaths
from audio_transcriptions.domain import OutputPaths
from audio_transcriptions.model_assets import ModelPreparationError, PreparedModels
from audio_transcriptions.pipeline import RunResult, StageReuse
from audio_transcriptions.stages.asr import MediaDecodeError


@pytest.fixture
def wired_cli(tmp_path, monkeypatch, sample_document):
    monkeypatch.chdir(tmp_path)
    recording = tmp_path / "meeting.wav"
    recording.touch()
    runtime = Mock()
    constructor = Mock(return_value=runtime)
    monkeypatch.setattr(model_assets, "WhisperXModelRuntime", constructor)
    verify = Mock(return_value=PreparedModels(tmp_path / ".models", True))
    monkeypatch.setattr(model_assets, "verify_models_offline", verify)
    result = RunResult(
        replace(
            sample_document,
            options=replace(sample_document.options, input_path=recording),
        ),
        OutputPaths(
            tmp_path / "outputs/meeting/meeting.json",
            tmp_path / "outputs/meeting/meeting.md",
        ),
        StageReuse(True, False, True, False),
    )
    run = Mock(return_value=result)
    dependencies = Mock()
    monkeypatch.setattr(pipeline, "PipelineDependencies", dependencies)
    monkeypatch.setattr(pipeline, "run_transcription", run)
    return recording, constructor, verify, run, dependencies


def test_default_options_paths_and_offline_verification(wired_cli):
    recording, constructor, verify, run, dependencies = wired_cli
    assert cli.main(["transcribe", str(recording)]) == 0
    options, paths, injected = run.call_args.args
    assert options.language is None
    assert (options.batch_size, options.beam_size, options.align) == (4, 5, True)
    assert options.num_speakers == 3
    assert options.input_path == recording
    assert paths == ProjectPaths(
        recording.parent,
        recording.parent / "recordings",
        recording.parent / "outputs",
        recording.parent / ".cache/audio-transcriptions",
        recording.parent / ".models",
    )
    constructor.assert_called_once_with()
    verify.assert_called_once_with(paths.models, constructor.return_value)
    assert injected is dependencies.return_value


@pytest.mark.parametrize("language", ["de", "en", "fr"])
def test_explicit_transcription_options(wired_cli, language):
    recording, _, _, run, _ = wired_cli
    assert (
        cli.main(
            [
                "transcribe",
                str(recording),
                "--language",
                language,
                "--batch-size",
                "8",
                "--beam-size",
                "2",
                "--no-align",
                "--min-speakers",
                "2",
                "--max-speakers",
                "5",
                "--force",
            ]
        )
        == 0
    )
    options = run.call_args.args[0]
    assert (options.language, options.batch_size, options.beam_size) == (language, 8, 2)
    assert not options.align and options.force
    assert (options.num_speakers, options.min_speakers, options.max_speakers) == (
        None,
        2,
        5,
    )


def test_exact_speaker_option(wired_cli):
    recording, _, _, run, _ = wired_cli
    assert cli.main(["transcribe", str(recording), "--num-speakers", "3"]) == 0
    assert run.call_args.args[0].num_speakers == 3


def test_automatic_speaker_option_overrides_default(wired_cli):
    recording, _, _, run, _ = wired_cli
    assert cli.main(["transcribe", str(recording), "--auto-speakers"]) == 0
    options = run.call_args.args[0]
    assert (options.num_speakers, options.min_speakers, options.max_speakers) == (
        None,
        None,
        None,
    )


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["transcribe"],
        ["transcribe", "meeting.wav", "second.wav"],
        ["transcribe", "."],
        ["transcribe", "absent.wav"],
        ["transcribe", "meeting.wav", "--language", "auto"],
        ["transcribe", "meeting.wav", "--batch-size", "0"],
        ["transcribe", "meeting.wav", "--beam-size", "-1"],
        ["transcribe", "meeting.wav", "--num-speakers", "0"],
        ["transcribe", "meeting.wav", "--min-speakers", "4", "--max-speakers", "2"],
        ["transcribe", "meeting.wav", "--num-speakers", "2", "--min-speakers", "1"],
        ["transcribe", "meeting.wav", "--auto-speakers", "--num-speakers", "2"],
        ["transcribe", "meeting.wav", "--auto-speakers", "--min-speakers", "2"],
        ["transcribe", "meeting.wav", "--batch", "2"],
        ["prepare-models", "meeting.wav"],
    ],
)
def test_invalid_arguments_fail_before_runtime(wired_cli, arguments, capsys):
    _, constructor, verify, run, dependencies = wired_cli
    assert cli.main(arguments) == 2
    assert capsys.readouterr().err
    constructor.assert_not_called()
    verify.assert_not_called()
    dependencies.assert_not_called()
    run.assert_not_called()


def test_model_download_environment_precedes_runtime_and_preflight(wired_cli, monkeypatch):
    recording, constructor, verify, _, _ = wired_cli
    for name in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
    ):
        monkeypatch.setenv(name, "0")
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "1")
    monkeypatch.setenv("HF_TOKEN", "ignored-secret")

    def check_environment(*args):
        assert "HF_TOKEN" not in os.environ
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            assert os.environ[name] == "0"
        for name in ("HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
            assert os.environ[name] == "1"
        assert os.environ["PYANNOTE_METRICS_ENABLED"] == "0"
        assert os.environ["TORCH_HOME"] == str(recording.parent / ".models/torch")
        assert os.environ["NLTK_DATA"] == str(recording.parent / ".models/nltk")
        return constructor.return_value

    constructor.side_effect = check_environment
    verify.side_effect = check_environment
    assert cli.main(["transcribe", str(recording)]) == 0


def test_preparation_reads_only_environment_token(wired_cli, monkeypatch, capsys):
    recording, constructor, verify, run, _ = wired_cli
    monkeypatch.setenv("HF_TOKEN", "private-preparation-token")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    (recording.parent / ".env").write_text("HF_TOKEN=ignored-dotenv-token\n")

    def construct():
        assert os.environ["HF_HUB_OFFLINE"] == "0"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "0"
        assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
        assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
        return constructor.return_value

    constructor.side_effect = construct
    prepare = Mock(return_value=PreparedModels(recording.parent / ".models", True))
    monkeypatch.setattr(model_assets, "prepare_models", prepare)
    assert cli.main(["prepare-models"]) == 0
    prepare.assert_called_once_with(
        recording.parent / ".models",
        "private-preparation-token",
        constructor.return_value,
    )
    captured = capsys.readouterr()
    assert "private-preparation-token" not in captured.out + captured.err
    assert str(recording.parent / ".models") in captured.out
    assert "offline" in captured.out.lower()
    verify.assert_not_called()
    run.assert_not_called()


def test_preparation_reads_token_from_project_dotenv(wired_cli, monkeypatch):
    recording, constructor, _, _, _ = wired_cli
    monkeypatch.delenv("HF_TOKEN", raising=False)
    (recording.parent / ".env").write_text("HF_TOKEN=private-dotenv-token\n")
    prepare = Mock(return_value=PreparedModels(recording.parent / ".models", True))
    monkeypatch.setattr(model_assets, "prepare_models", prepare)

    assert cli.main(["prepare-models"]) == 0

    prepare.assert_called_once_with(
        recording.parent / ".models",
        "private-dotenv-token",
        constructor.return_value,
    )


@pytest.mark.parametrize("token", [None, ""])
def test_preparation_supports_no_environment_token(wired_cli, monkeypatch, token):
    recording, _, _, _, _ = wired_cli
    monkeypatch.delenv("HF_TOKEN", raising=False)
    if token is not None:
        monkeypatch.setenv("HF_TOKEN", token)
    prepare = Mock(return_value=PreparedModels(recording.parent / ".models", True))
    monkeypatch.setattr(model_assets, "prepare_models", prepare)
    assert cli.main(["prepare-models"]) == 0
    assert prepare.call_args.args[1] is None


@pytest.mark.parametrize(
    "failure,code",
    [
        (ConfigurationError("invalid option"), 2),
        (ModelPreparationError("missing local model"), 3),
        (MediaDecodeError("cannot decode"), 1),
        (OSError("disk full"), 1),
        (RuntimeError("inference failed"), 1),
    ],
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_exit_codes_for_known_failures(wired_cli, capsys, failure, code, wrapped):
    recording, _, _, run, _ = wired_cli
    if wrapped:
        stage_error = RuntimeError("Transcription stage 'asr' failed")
        stage_error.__cause__ = failure
        run.side_effect = stage_error
    else:
        run.side_effect = failure
    assert cli.main(["transcribe", str(recording)]) == code
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err
    if code == 3:
        assert "prepare-models" in captured.err


def test_missing_assets_stop_before_pipeline(wired_cli, capsys):
    recording, _, verify, run, dependencies = wired_cli
    verify.side_effect = ModelPreparationError("missing assets")
    assert cli.main(["transcribe", str(recording)]) == 3
    assert "prepare-models" in capsys.readouterr().err
    dependencies.assert_not_called()
    run.assert_not_called()


def test_preparation_failure_does_not_echo_loader_diagnostics(
    wired_cli, monkeypatch, capsys
):
    prepare = Mock(side_effect=ModelPreparationError("private-preparation-token"))
    monkeypatch.setattr(model_assets, "prepare_models", prepare)
    monkeypatch.setenv("HF_TOKEN", "private-preparation-token")
    assert cli.main(["prepare-models"]) == 1
    captured = capsys.readouterr()
    assert "private-preparation-token" not in captured.out + captured.err
    assert "HF_TOKEN" in captured.err


@pytest.mark.parametrize(
    "failure", [ValueError("bug"), TypeError("bug"), KeyError("bug")]
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_programming_errors_are_not_misclassified(wired_cli, failure, wrapped):
    recording, _, _, run, _ = wired_cli
    if wrapped:
        error = RuntimeError("Transcription stage 'asr' failed")
        error.__cause__ = failure
    else:
        error = failure
    run.side_effect = error
    with pytest.raises(type(error)):
        cli.main(["transcribe", str(recording)])


def test_success_prints_only_paths_and_reuse_runtime_summary(wired_cli, capsys):
    recording, _, _, run, _ = wired_cli
    result = run.return_value

    def noisy_run(*args):
        print("private transcript from a library")
        print("private diagnostic", file=sys.stderr)
        return result

    run.side_effect = noisy_run
    assert cli.main(["transcribe", str(recording)]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert str(result.outputs.json_path) in captured.out
    assert str(result.outputs.markdown_path) in captured.out
    assert "asr=reused" in captured.out
    assert "alignment=ran" in captured.out
    assert "diarization=reused" in captured.out
    assert "assignment=ran" in captured.out
    assert "runtime=" in captured.out
    for segment in result.document.segments:
        assert segment.text not in captured.out
    assert "private" not in captured.out


@pytest.mark.parametrize(
    "arguments", [["--help"], ["transcribe", "--help"], ["prepare-models", "--help"]]
)
def test_help_needs_no_runtime(wired_cli, arguments, capsys):
    _, constructor, _, run, _ = wired_cli
    assert cli.main(arguments) == 0
    assert "usage:" in capsys.readouterr().out
    constructor.assert_not_called()
    run.assert_not_called()


def test_import_and_parser_do_not_import_inference_libraries():
    script = """
import sys
from audio_transcriptions.cli import build_parser
build_parser()
for module in ('torch', 'whisperx', 'pyannote.audio', 'huggingface_hub', 'transformers'):
    assert module not in sys.modules, module
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    "underlying",
    [ValueError("empty audio"), subprocess.CalledProcessError(1, "ffprobe")],
)
def test_media_decode_boundary_classifies_its_underlying_errors(wired_cli, underlying):
    recording, _, _, run, _ = wired_cli
    decode_error = MediaDecodeError("cannot decode input")
    decode_error.__cause__ = underlying
    stage_error = RuntimeError("Transcription stage 'asr' failed")
    stage_error.__cause__ = decode_error
    run.side_effect = stage_error
    assert cli.main(["transcribe", str(recording)]) == 1


def test_evaluate_explicit_pair_outputs_and_no_inference(wired_cli, tmp_path, capsys):
    import json

    _, constructor, verify, run, dependencies = wired_cli
    document = run.return_value.document.to_dict()
    reference = tmp_path / "reference.json"
    hypothesis = tmp_path / "hypothesis.json"
    reference.write_text(json.dumps(document))
    hypothesis.write_text(json.dumps(document))
    assert (
        cli.main(
            ["evaluate", "--reference", str(reference), "--hypothesis", str(hypothesis)]
        )
        == 0
    )
    output_dir = tmp_path / "outputs/evaluation"
    output_dir = next(output_dir.glob("comparison-*"))
    assert (output_dir / "evaluation.json").exists()
    assert (output_dir / "evaluation.md").exists()
    captured = capsys.readouterr()
    assert str(output_dir / "evaluation.json") in captured.out
    assert str(output_dir / "evaluation.md") in captured.out
    assert captured.err == ""
    constructor.assert_not_called()
    verify.assert_not_called()
    run.assert_not_called()
    dependencies.assert_not_called()
    for segment in document["segments"]:
        assert segment["text"] not in captured.out


@pytest.mark.parametrize(
    "arguments",
    [
        ["evaluate"],
        ["evaluate", "--reference", "ref.json"],
        ["evaluate", "--hypothesis", "hyp.json"],
        ["evaluate", "--ref", "ref.json", "--hypothesis", "hyp.json"],
        ["evaluate", "--reference", "a", "--hypothesis", "b", "extra"],
    ],
)
def test_evaluate_requires_exactly_one_explicit_pair(wired_cli, arguments):
    assert cli.main(arguments) == 2
    _, constructor, _, run, _ = wired_cli
    constructor.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize("content", [None, "{}", "{", "[]"])
def test_evaluate_bad_inputs_fail_cleanly(wired_cli, tmp_path, capsys, content):
    reference = tmp_path / "reference.json"
    if content is not None:
        reference.write_text(content)
    assert (
        cli.main(
            ["evaluate", "--reference", str(reference), "--hypothesis", "missing.json"]
        )
        == 2
    )
    assert "error:" in capsys.readouterr().err
    assert not (tmp_path / "outputs").exists()
    _, constructor, _, run, _ = wired_cli
    constructor.assert_not_called()
    run.assert_not_called()


def test_evaluate_help_needs_no_runtime(wired_cli, capsys):
    assert cli.main(["evaluate", "--help"]) == 0
    assert "--reference" in capsys.readouterr().out
    _, constructor, _, run, _ = wired_cli
    constructor.assert_not_called()
    run.assert_not_called()


def test_evaluate_write_failure_is_classified(wired_cli, monkeypatch, capsys):
    from audio_transcriptions import evaluation

    result = evaluation.EvaluationResult(0, None, None, None, None, (), ())
    monkeypatch.setattr(evaluation, "evaluate", Mock(return_value=result))
    monkeypatch.setattr(
        evaluation,
        "render_evaluation_reports",
        Mock(side_effect=OSError("private filesystem diagnostic")),
    )
    assert cli.main(["evaluate", "--reference", "a", "--hypothesis", "b"]) == 1
    captured = capsys.readouterr()
    assert "disk access" in captured.err and "private" not in captured.err
    assert captured.out == ""


def test_evaluate_does_not_reconfigure_inference_environment(wired_cli, monkeypatch):
    from audio_transcriptions import evaluation

    result = evaluation.EvaluationResult(0, None, None, None, None, (), ())
    monkeypatch.setattr(evaluation, "evaluate", Mock(return_value=result))
    configure = Mock()
    monkeypatch.setattr(cli, "_configure_environment", configure)
    assert cli.main(["evaluate", "--reference", "a", "--hypothesis", "b"]) == 0
    configure.assert_not_called()


@pytest.mark.parametrize("option", ["--reference", "--hypothesis"])
def test_evaluate_rejects_repeated_input_option(option, capsys):
    code = cli.main(
        [
            "evaluate",
            "--reference",
            "gold.json",
            "--hypothesis",
            "guess.json",
            option,
            "second.json",
        ]
    )
    assert code == 2
    assert f"{option} may only be supplied once" in capsys.readouterr().err
