"""Hand-verifiable evaluation cases, including silence and overlapping speech."""

import json
from dataclasses import replace

import pytest

from audio_transcriptions.domain import DiarizationTurn, Segment
from audio_transcriptions.evaluation import (
    EvaluationError,
    NormalizationPolicy,
    calculate_cpwer,
    calculate_der,
    calculate_wer,
    evaluate,
    normalize_text,
    render_evaluation_reports,
)

POLICY = NormalizationPolicy()


def test_evaluation_rejects_mismatched_hashes(files):
    reference, hypothesis, data = files
    data["source"]["sha256"] = "0" * 64
    hypothesis.write_text(json.dumps(data))
    with pytest.raises(EvaluationError, match="different recordings"):
        evaluate(reference, hypothesis)


def test_evaluation_accepts_other_detected_language(files):
    reference, hypothesis, data = files
    reference_data = json.loads(reference.read_text(encoding="utf-8"))
    reference_data["language"] = "fr"
    data["language"] = "fr"
    reference.write_text(json.dumps(reference_data), encoding="utf-8")
    hypothesis.write_text(json.dumps(data), encoding="utf-8")
    assert evaluate(reference, hypothesis).wer == 0


def test_reports_keep_identity_and_preserve_previous_runs(files, tmp_path):
    reference, hypothesis, data = files
    result = evaluate(reference, hypothesis)
    first = render_evaluation_reports(result, tmp_path / "reports")
    second = render_evaluation_reports(result, tmp_path / "reports")
    assert first != second
    assert first.json_path.exists() and first.markdown_path.exists()
    report = json.loads(second.json_path.read_text())
    assert report["reference_source"]["sha256"] == data["source"]["sha256"]
    assert report["hypothesis_source"]["document"] == hypothesis.name


def test_failed_report_pair_is_not_published(files, tmp_path, monkeypatch):
    from pathlib import Path

    reference, hypothesis, _ = files
    result = evaluate(reference, hypothesis)
    root = tmp_path / "reports"
    first = render_evaluation_reports(result, root)
    original = first.json_path.read_bytes()
    write = Path.write_text

    def fail_markdown(path, *args, **kwargs):
        if path.name == "evaluation.md":
            raise OSError("disk write failed")
        return write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_markdown)
    with pytest.raises(OSError):
        render_evaluation_reports(result, root)
    assert first.json_path.read_bytes() == original
    assert list(root.iterdir()) == [first.json_path.parent]


def test_normalization_is_unicode_language_neutral_and_preserves_numbers():
    assert normalize_text("  A\u0308PFEL,\tStraße! １２ 1,234.50  ", "de", POLICY) == (
        "äpfel straße １２ 123450"
    )
    assert normalize_text("Äpfel 42", "en", POLICY) == "äpfel 42"
    assert normalize_text("A—B", None, POLICY) == "ab"
    assert normalize_text("Hi!", "en", replace(POLICY, lowercase=False)) == "Hi"
    assert (
        normalize_text("Hi!", "en", replace(POLICY, remove_punctuation=False)) == "hi!"
    )


@pytest.mark.parametrize(
    "reference,hypothesis,expected",
    [
        ("a b", "A, b!", 0),
        ("a b", "a c", 0.5),
        ("a b", "a", 0.5),
        ("a b", "a b c", 0.5),
        ("", "", 0),
        ("", "a b", 2),
        ("a b", "", 1),
    ],
)
def test_wer(reference, hypothesis, expected):
    assert calculate_wer(reference, hypothesis, POLICY) == expected


def test_der_optimizes_labels_and_counts_overlapping_speaker_time():
    reference = (DiarizationTurn(0, 2, "a"), DiarizationTurn(1, 3, "b"))
    hypothesis = (DiarizationTurn(0, 2, "y"), DiarizationTurn(1, 3, "x"))
    assert calculate_der(reference, hypothesis) == 0
    # One second missed out of four reference speaker-seconds, including overlap.
    assert calculate_der(reference, hypothesis[:1]) == 0.5
    assert (
        calculate_der(
            reference, (DiarizationTurn(0, 2, "y"), DiarizationTurn(2, 3, "x"))
        )
        == 0.25
    )
    assert calculate_der((), ()) == 0
    assert calculate_der((), hypothesis) == 1
    assert calculate_der(reference, ()) == 1


def test_der_preserves_identical_intervals_for_different_speakers():
    reference = (DiarizationTurn(0, 1, "a"), DiarizationTurn(0, 1, "b"))
    assert calculate_der(reference, (DiarizationTurn(0, 1, "x"),)) == 0.5
    # Multiple overlapping turns for the same speaker describe one activity stream.
    assert (
        calculate_der(
            (DiarizationTurn(0, 2, "a"), DiarizationTurn(1, 3, "a")),
            (DiarizationTurn(0, 3, "x"),),
        )
        == 0
    )


def test_cpwer_concatenates_per_speaker_and_pads_unequal_counts():
    reference = (
        Segment(0, 1, "a", "a"),
        Segment(1, 2, "b", "b"),
        Segment(2, 3, "c", "a"),
    )
    hypothesis = (Segment(0, 1, "a c", "y"), Segment(1, 2, "b", "x"))
    assert calculate_cpwer(reference, hypothesis, POLICY) == 0
    assert calculate_cpwer(reference, hypothesis[:1], POLICY) == pytest.approx(1 / 3)
    assert calculate_cpwer(reference[:1], hypothesis, POLICY) == 2
    assert calculate_cpwer((), (), POLICY) is None
    assert calculate_cpwer((Segment(0, 1, "a", ""),), hypothesis, POLICY) is None


def test_cpwer_bounds_exponential_assignment_work():
    segments = tuple(Segment(i, i + 1, "a", str(i)) for i in range(13))
    with pytest.raises(EvaluationError, match="12 speakers"):
        calculate_cpwer(segments, segments, POLICY)


@pytest.fixture
def files(tmp_path, sample_document):
    reference = tmp_path / "gold.json"
    hypothesis = tmp_path / "hypothesis.json"
    data = sample_document.to_dict()
    reference.write_text(json.dumps(data))
    hypothesis.write_text(json.dumps(data))
    return reference, hypothesis, data


def test_evaluation_reports_only_json_markdown_and_hypothesis_metrics(files, tmp_path):
    reference, hypothesis, data = files
    data["measurements"][0]["elapsed_seconds"] = 6.5
    hypothesis.write_text(json.dumps(data))
    result = evaluate(reference, hypothesis)
    assert (result.wer, result.der, result.cpwer) == (0, 0, 0)
    assert result.runtime_seconds == 6.5
    assert result.real_time_factor == 0.1
    outputs = render_evaluation_reports(result, tmp_path / "reports")
    assert {p.suffix for p in outputs.json_path.parent.iterdir()} == {".json", ".md"}
    report = json.loads(outputs.json_path.read_text())
    assert report["measurements"] == data["measurements"]
    assert report["runtime_seconds"] == 6.5
    markdown = outputs.markdown_path.read_text()
    for term in ("WER", "DER", "cpWER", "runtime", "real-time factor", "100", "200"):
        assert term in markdown
    assert "stage" in report["runtime_basis"]


def test_reference_without_attributed_text_keeps_wer_der_separate(files):
    reference, hypothesis, data = files
    for segment in data["segments"]:
        segment.pop("speaker")
    reference.write_text(json.dumps(data))
    result = evaluate(reference, hypothesis)
    assert result.wer == 0 and result.der == 0 and result.cpwer is None
    assert any("speaker-attributed" in note for note in result.notes)


def test_minimal_gold_and_absent_measurements_are_explicit(files):
    reference, hypothesis, data = files
    reference.write_text(json.dumps({"schema_version": "1.0", "segments": []}))
    data["segments"] = []
    data.pop("diarization_turns")
    data.pop("measurements")
    data["source"]["duration_seconds"] = 0
    hypothesis.write_text(json.dumps(data))
    result = evaluate(reference, hypothesis)
    assert result.wer == 0 and result.der is None and result.cpwer is None
    assert result.runtime_seconds is None and result.real_time_factor is None
    assert any("DER" in note for note in result.notes)
    assert any("runtime" in note for note in result.notes)


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", "2.0"),
        ("segments", {}),
        ("segments", [None]),
        ("segments", [{"start": True, "end": 1, "text": "a"}]),
        ("segments", [{"start": 2, "end": 1, "text": "a"}]),
        ("segments", [{"start": 0, "end": 100, "text": "a"}]),
        ("segments", [{"start": 0, "end": 1, "text": 4}]),
        ("segments", [{"start": 0, "end": 1, "text": "a", "speaker": []}]),
        ("segments", [{"start": 0, "end": 1, "text": "a", "speaker": ""}]),
        ("segments", [{"start": 0, "end": 1, "text": "a", "speaker": "unknown"}]),
        ("diarization_turns", [{"start": 0, "end": 1}]),
        ("measurements", [{"stage": "asr", "elapsed_seconds": float("nan")}]),
        ("measurements", [{"stage": "asr", "elapsed_seconds": True}]),
        ("source", {"duration_seconds": -1}),
        ("language", []),
    ],
)
def test_malformed_input_is_a_clear_validation_error(files, field, value):
    reference, hypothesis, data = files
    data[field] = value
    hypothesis.write_text(json.dumps(data))
    with pytest.raises(EvaluationError):
        evaluate(reference, hypothesis)


def test_invalid_json_and_non_object_input(files):
    reference, hypothesis, _ = files
    for content in ("{", "[]", '{"schema_version":"1.0","segments":[],"segments":[]}'):
        reference.write_text(content)
        with pytest.raises(EvaluationError):
            evaluate(reference, hypothesis)


@pytest.mark.parametrize("collar", [-1, float("nan"), True])
def test_invalid_collar(collar):
    with pytest.raises(EvaluationError):
        calculate_der((), (), collar)


def test_absent_hypothesis_speaker_also_disables_cpwer(files):
    reference, hypothesis, data = files
    data["segments"][0].pop("speaker")
    hypothesis.write_text(json.dumps(data))
    result = evaluate(reference, hypothesis)
    assert result.wer == 0 and result.der == 0 and result.cpwer is None


def test_empty_gold_is_scored_as_silence_with_insertions(files):
    reference, hypothesis, data = files
    data["segments"] = []
    data["diarization_turns"] = []
    reference.write_text(json.dumps(data))
    result = evaluate(reference, hypothesis)
    assert result.wer == 3 and result.der == 1 and result.cpwer is None


def test_cpwer_weights_edit_counts_by_all_reference_words():
    reference = (Segment(0, 1, "a b c", "a"), Segment(1, 2, "d", "b"))
    hypothesis = (Segment(0, 1, "A, B c X", "y"), Segment(1, 2, "D!", "x"))
    assert calculate_cpwer(reference, hypothesis, POLICY) == 0.25


def test_large_numeric_input_is_a_validation_error(files):
    reference, hypothesis, data = files
    data["source"]["duration_seconds"] = 10**1000
    hypothesis.write_text(json.dumps(data))
    with pytest.raises(EvaluationError, match="finite"):
        evaluate(reference, hypothesis)


def test_out_of_order_segments_rejected(files):
    reference, hypothesis, data = files
    data["segments"].reverse()
    reference.write_text(json.dumps(data))
    with pytest.raises(EvaluationError, match="chronological"):
        evaluate(reference, hypothesis)


def test_duplicate_stages_rejected_to_avoid_double_counted_runtime(files):
    reference, hypothesis, data = files
    data["measurements"] *= 2
    hypothesis.write_text(json.dumps(data))
    with pytest.raises(EvaluationError, match="unique"):
        evaluate(reference, hypothesis)


def test_positive_collar_excludes_reference_boundary_errors():
    reference = (DiarizationTurn(0, 2, "a"),)
    hypothesis = (DiarizationTurn(0.05, 2, "x"),)
    assert calculate_der(reference, hypothesis) == pytest.approx(0.025)
    assert calculate_der(reference, hypothesis, 0.2) == 0


@pytest.mark.parametrize("measurements", [None, []])
def test_absent_measurements_explain_vram_unavailability(files, tmp_path, measurements):
    reference, hypothesis, data = files
    if measurements is None:
        data.pop("measurements")
    else:
        data["measurements"] = measurements
    hypothesis.write_text(json.dumps(data))
    result = evaluate(reference, hypothesis)
    expected = (
        "VRAM unavailable for all stages: peak_allocated_mb and peak_reserved_mb "
        "are unavailable because no hypothesis stage measurements were provided."
    )
    assert expected in result.notes
    outputs = render_evaluation_reports(result, tmp_path / "reports")
    assert expected in outputs.markdown_path.read_text()
    assert expected in json.loads(outputs.json_path.read_text())["notes"]


@pytest.mark.parametrize("field", ["peak_allocated_mb", "peak_reserved_mb"])
@pytest.mark.parametrize("missing", [True, False])
def test_missing_stage_vram_field_is_named_and_rendered_unavailable(
    files, tmp_path, field, missing
):
    reference, hypothesis, data = files
    if missing:
        data["measurements"][0].pop(field)
    else:
        data["measurements"][0][field] = None
    hypothesis.write_text(json.dumps(data))
    result = evaluate(reference, hypothesis)
    expected = f"VRAM unavailable for stage 'asr': {field} was not provided."
    assert expected in result.notes
    outputs = render_evaluation_reports(result, tmp_path / "reports")
    report = json.loads(outputs.json_path.read_text())
    assert report["measurements"][0][field] is None
    assert expected in report["notes"]
    markdown = outputs.markdown_path.read_text()
    row = next(line for line in markdown.splitlines() if line.startswith("| asr |"))
    assert "unavailable" in row and "None" not in row
    assert expected in markdown


def test_evaluation_reports_current_invocation_and_historical_stage_bases(
    files, tmp_path
):
    from audio_transcriptions.domain import RUN_WALL_TIME_BASIS

    reference, hypothesis, data = files
    data["run"] = {
        "wall_seconds": 0.25,
        "wall_time_basis": RUN_WALL_TIME_BASIS,
        "stage_reuse": dict.fromkeys(
            ("asr", "alignment", "diarization", "assignment"), True
        ),
    }
    hypothesis.write_text(json.dumps(data))
    result = evaluate(reference, hypothesis)
    outputs = render_evaluation_reports(result, tmp_path / "reports")
    report = json.loads(outputs.json_path.read_text())
    assert report["runtime_seconds"] == data["measurements"][0]["elapsed_seconds"]
    assert report["current_run_wall_seconds"] == 0.25
    assert report["current_run_real_time_factor"] == pytest.approx(0.25 / 65)
    assert report["current_run_stage_reuse"] == data["run"]["stage_reuse"]
    assert report["current_run_wall_time_basis"] == RUN_WALL_TIME_BASIS
    markdown = outputs.markdown_path.read_text()
    assert "Current invocation wall runtime (seconds): 0.25" in markdown
    assert "Historical stage runtime" in markdown
    assert "Stage reuse" in markdown


@pytest.mark.parametrize(
    "run",
    [
        {"wall_seconds": -1},
        {"wall_seconds": float("inf")},
        {"wall_seconds": True},
        {"wall_seconds": 1, "wall_time_basis": "/private/path"},
        {"wall_seconds": 1, "stage_reuse": {"asr": "true"}},
    ],
)
def test_malformed_current_run_metadata_is_rejected(files, run):
    reference, hypothesis, data = files
    data["run"] = run
    hypothesis.write_text(json.dumps(data))
    with pytest.raises(EvaluationError):
        evaluate(reference, hypothesis)
