# Verified CUDA baseline — 17 November 2026

This is a single-run prototype comparison on two full human-referenced clips,
not a statistical performance study or an accuracy guarantee. No context-aware or
interleaved batching experiment was run; the supported baseline uses ordinary
WhisperX batching. Such experiments would need separate, explicitly experimental
evidence after this comparison.

## Inputs and fixed environment

| Sample | Language | Duration | Reference speakers | Provenance |
| --- | --- | ---: | ---: | --- |
| `ami-ES2002a-0000-0600` | en | 600 s | 4 | AMI ES2002a headset mix, [0,600) |
| `bematac-2012-01-19-A-0000-0540` | de | 540 s | 2 | BeMaTaC L1 map-task dialogue, [0,540) |

Both full clips are used for **every comparison**. Manifest hashes and human
reference details are in [evaluation/samples.json](../evaluation/samples.json)
and the [evaluation guide](../evaluation/README.md). The German fallback has
weaker meeting realism. Its manually supplied source archive hashes are accepted
local integrity anchors, not freshly verified upstream authenticity evidence.
DER follows human lexical activity intervals rather than independently annotated
continuous speech activity.

Hardware: NVIDIA GeForce RTX 4070 Laptop GPU, **8188 MiB**, driver **595.99.02**.
Linux, Python 3.11.14, uv 0.10.1, FFmpeg 6.1.1-3ubuntu5; locked packages:
WhisperX 3.8.6, Torch 2.8.0+cu128 (CUDA build 12.8), TorchAudio 2.8.0,
CTranslate2 4.9.0, pyannote-audio 4.0.7, pyannote-metrics 4.2.0 and jiwer 4.0.0.

Prepared cached model revisions:

- ASR `mobiuslabsgmbh/faster-whisper-large-v3-turbo`:
  `0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`.
- Diarization `pyannote/speaker-diarization-community-1`:
  `3533c8cf8e369892e6b79ff1bf80f7b0286a54ee`.
- Alignment: TorchAudio `WAV2VEC2_ASR_BASE_960H` (en) and
  `VOXPOPULI_ASR_BASE_10K_DE` (de); prepared local checkpoints.

The safe baseline is **batch 4, beam 5, FP16, alignment enabled, automatic language
and automatic speaker count**. Each alternative changes exactly one variable:
batch 8, beam 3, or alignment disabled. Every run uses `--force`; no inference
checkpoint is reused. The models, sources, references and other settings are
fixed. Samples/configurations run serially in separate Python processes.

## Measurement method

Wall time brackets the transcription CLI call, including offline model preflight,
inference and publication, excluding one-time preparation and subsequent scoring.
Stage runtime is the sum of recorded ASR/alignment/diarization measurements; it
excludes work outside those measured stages. Each RTF is that runtime divided by
clip duration; lower is faster. Disabling alignment removes its stage measurement.
WER, DER and cpWER are fractions shown below as percentages. Text normalization
uses NFC, lowercase, deletion of Unicode punctuation and collapsed whitespace;
there is no language-specific number expansion or accent folding. DER uses zero
collar and scores overlap; cpWER uses per-speaker segment text. Missing word alignment
can alter segment boundaries and attribution while retaining similar words.

Allocated/reserved CUDA figures are the maximum of the per-stage **PyTorch**
counters, expressed in MiB although JSON field names end in `_mb`. They exclude
CTranslate2 allocations. Whole-device used memory is separately sampled with
`nvidia-smi` every 0.5 seconds through model preflight and inference. It includes
other device allocations and may miss shorter peaks; it is not an exact process
peak. A conservative stop guard exits at a sampled **8000 MiB** (below the GPU's
8188 MiB capacity). An OOM, nonzero CLI/evaluation status, invalid artifact or
network attempt stops the series; no CPU, network, precision or hidden batch
fallback is allowed.

For every run, `HF_TOKEN` is removed before imports, HF Hub/Transformers/Datasets
offline flags are set, implicit-token use/telemetry are disabled, and Python
socket connect/connect_ex/create_connection are blocked and counted throughout
transcription and scoring. This is observed Python API evidence combined with
local-only model loaders, not a firewall or proof about arbitrary native code.

## Results

| Clip | Configuration | Wall s | Wall RTF | Stage s | Stage RTF | WER | DER | cpWER |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AMI | baseline | 55.668 | 0.092779 | 47.892 | 0.079821 | 27.17% | 17.00% | 31.05% |
| AMI | batch8 | 55.450 | 0.092417 | 47.580 | 0.079299 | 27.33% | 17.00% | 31.21% |
| AMI | beam3 | 56.567 | 0.094278 | 48.743 | 0.081238 | 26.42% | 17.00% | 30.31% |
| AMI | noalign | 51.385 | 0.085642 | 43.998 | 0.073329 | 27.17% | 17.00% | 54.75% |
| BeMaTaC | baseline | 55.089 | 0.102016 | 47.350 | 0.087686 | 30.91% | 31.25% | 47.73% |
| BeMaTaC | batch8 | 54.596 | 0.101103 | 46.793 | 0.086654 | 30.83% | 31.25% | 47.80% |
| BeMaTaC | beam3 | 54.851 | 0.101577 | 47.203 | 0.087413 | 29.77% | 31.25% | 47.95% |
| BeMaTaC | noalign | 48.373 | 0.089580 | 40.841 | 0.075632 | 30.91% | 31.25% | 55.76% |

| Clip | Configuration | Peak allocated MiB | Peak reserved MiB | Sampled device peak MiB | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| AMI | baseline | 1629.81 | 2008 | 3198 | passed |
| AMI | batch8 | 1629.81 | 2008 | 3742 | passed |
| AMI | beam3 | 1629.81 | 2008 | 3198 | passed |
| AMI | noalign | 1629.81 | 2008 | 3198 | passed |
| BeMaTaC | baseline | 1629.81 | 2174 | 3198 | passed |
| BeMaTaC | batch8 | 1629.81 | 2174 | 3742 | passed |
| BeMaTaC | beam3 | 1629.81 | 2174 | 3198 | passed |
| BeMaTaC | noalign | 1629.81 | 2008 | 3198 | passed |

All eight configurations completed: no OOM, memory-stop, instability, scoring or
artifact-validation failure. All reported zero observed Python network attempts,
no credential present and all stages recomputed (the noalign route explicitly
skips its alignment work). Both fresh baseline quality scores match Task 10's
retained hypotheses exactly; wall times differ slightly.

Batch 8 increased sampled device peak from 3198 to 3742 MiB; its timing changes
are small on these clips. Beam 3 changed recognition quality, improving English
WER in this run, without demonstrating a consistent wall-time gain. Alignment
off retained baseline WER and DER but substantially worsened cpWER, especially
for English: coarser ASR segments change segment-level speaker attribution. Raw
diarization is scored separately, so equal DER does not imply equal text
attribution. These results do not justify changing the conservative defaults.

English aligned runs had no warnings. German baseline/batch8/beam3 each had two
`UNKNOWN` words. All three aligned German runs warned `Speaker assignment incomplete (unassigned speaker).` Both noalign
runs explicitly warned `Alignment disabled.` Those are recorded output states,
not hidden processing failures.

## Reproduce and retain evidence

Install dependencies and prepare all local assets as described in the
[README](../README.md); obtain and verify the selected clips using the
[evaluation guide](../evaluation/README.md). From the repository root, run this
for each sample ID, first with the baseline arguments:

```bash
sample_id=ami-ES2002a-0000-0600
uv run --no-sync audio-transcriptions transcribe \
  "recordings/evaluation/${sample_id}.wav" --batch-size 4 --beam-size 5 \
  --auto-speakers --force
uv run --offline --no-sync audio-transcriptions evaluate \
  --reference "evaluation/references/${sample_id}.json" \
  --hypothesis "outputs/${sample_id}/${sample_id}.json"
```

Repeat with `sample_id=bematac-2012-01-19-A-0000-0540`. For each input, change only
`--batch-size 4` to `--batch-size 8`, only `--beam-size 5` to `--beam-size 3`, or
only add `--no-align` to the baseline. Copy the public pair and
`outputs/evaluation/evaluation.{json,md}` after each run, before the next run
replaces them. The CLI reports elapsed runtime rounded to 0.01 seconds; stage
measurements are in transcript/evaluation JSON. The commands above alone do not
add the socket guard or device-memory monitor used for these measurements.

Local full-precision summaries, Markdown/JSON hypotheses, copied evaluator
reports, guarded-run code and logs are retained under ignored `outputs/task11/`.
Task 10's earlier baselines are retained separately under
`outputs/task11/task10-retained/`; their English/German wall times were
56.702/54.107 seconds and their quality scores match the fresh baseline.
Generated benchmark artifacts, media, models, cache and `.env` are uncommitted.
`evaluation/results/.gitkeep` only reserves a tracked location; no generated
result is committed there.

## Artifact inspection and practical limits

Manually inspected beginning, middle and ending Markdown turns and matching
JSON segments for both fresh baseline samples, plus the noalign variants. Text
is readable and timestamps are chronological. English baseline has 117 segments
merged into 92 Markdown turns and four `SPEAKER_XX` speakers; German baseline has
141 segments, 111 Markdown turns and two diarized speakers, plus `UNKNOWN` for
two words. The same two-word warning occurs in German batch8 and beam3.
`UNKNOWN` is an attribution state, not a third person. Noalign has 23 English and
21 German segments/Markdown turns and no word entries; zero unknown-word counts
there do not establish complete word attribution.

All eight pairs were also parsed and checked: schema version `1.0`, exact
configuration, expected detected language/source SHA/duration, anonymous labels,
chronological segments/Markdown, and expected alignment state. Each actual
hypothesis was consumed successfully by the evaluator against its human gold;
the exporter validated the document before publication. JSON carries raw
speaker turns, source basename/hash, configuration and measurements. Public
Markdown and JSON scans found no absolute home/temp/workspace paths or HF/API
credential patterns. No public `.txt`, `.srt` or `.vtt` files were emitted; the
supported transcript formats are exactly `.md` and `.json`.

Inspection confirms usable formatting, not perfect wording or attribution.
Noalign's coarse turns can contain multiple people's words under one segment
speaker, consistent with its much worse cpWER. The observed recognition errors,
German `UNKNOWN` words, lexical-activity DER convention, manually anchored German
source authenticity and small sample set remain material prototype limitations.

Keep batch 4 / beam 5 / alignment on as the conservative default. A single
measurement cannot establish a reliable speedup across recordings or machines;
quality and attribution require human review. Long recordings, noisy rooms,
overlap, dialects and GPU contention are not characterized by these two clips.

## Timing metadata after final review

The table above retains its measured CLI wall times and historical stage sums;
these benchmark values have not been recomputed or relabeled. New transcripts
also persist current invocation wall time and reuse flags. This persisted clock
includes CLI offline preflight and waiting for output reservation, and stops
before final rendering/publication and console printing. It is a different,
explicitly documented boundary from the benchmark's outer CLI wall clock.
Evaluation preserves `runtime_seconds`/RTF as the historical stage sum and reports
current invocation wall time/RTF separately. Old benchmark hypotheses without
that new field report current invocation wall time as unavailable.
