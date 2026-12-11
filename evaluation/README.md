# Reproducible bilingual evaluation samples

The manifest selects two contiguous, human-transcribed multi-speaker clips. Media
and downloaded annotations stay under ignored `recordings/evaluation/`; only
provenance, integrity pins, and permitted normalized gold JSON are committed.

| Sample ID | Corpus item | Language / speakers | Exact source interval | Duration |
| --- | --- | --- | --- | --- |
| `ami-ES2002a-0000-0600` | AMI `ES2002a`, headset mix | English / 4 | [0, 600) seconds | 600 s |
| `bematac-2012-01-19-A-0000-0540` | BeMaTaC L1 `2012-01-19-A` | German / 2 | [0, 540) seconds | 540 s |

Both contain at least two human-annotated speakers in [90, 150), the 60-second
integration-test window. BeMaTaC is an elicited map-task dialogue rather than a
meeting. It is a deliberate German fallback: FOLK/DGD requires registered access,
which was unavailable. No unrelated single-speaker clips are concatenated.

## Sources, terms, and integrity

AMI's [official download page](https://groups.inf.ed.ac.uk/ami/download/) identifies
manual annotation release **1.6.2** (10 April 2017) and licenses the signals and
transcription under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The manifest pins the official `ES2002a.Mix-Headset.wav` and manual annotation ZIP
URLs and SHA-256 digests measured from their public downloads on 17 November 2026.
These are locally calculated integrity pins, not publisher-issued SHA-256s.
Attribution: AMI Consortium, AMI Meeting Corpus, ES2002a, manual annotations 1.6.2.

BeMaTaC's [authoritative project](https://hu.berlin/bematac) and
[download landing page](https://hu.berlin/bematac-download) describe its L1/L2
map-task dialogues. Sauer and Lüdeling's
[author manuscript](https://korpling.german.hu-berlin.de/bematac/publications/Sauer-Luedeling_2016_IJCL.pdf)
explains the human, time-aligned transcription and CC BY licensing. The
[DAKODA corpus metadata](https://sphi25030153749.vm.uni-leipzig.de/repository/bmat-l2/index.de.html)
records CC BY 3.0 for BeMaTaC; the source paper itself says CC BY without naming a
version. Attribution: Sauer, Simon & Anke Lüdeling (2016), *Flexible Multi-Layer
Spoken Dialogue Corpora*, International Journal of Corpus Linguistics 21(3),
419–438, BeMaTaC L1, document `2012-01-19-A`.

**BeMaTaC acquisition is manual.** The HU project page currently presents an
access challenge, and the legacy corpus host could not be reached from this
session. We do not automate login or challenge-solving. The two intact archives
were supplied locally by an earlier run. Their member IDs, two-speaker dialogue,
and EXMARaLDA diplomatic tiers agree with the published corpus description.
SHA-256 values in the manifest were measured from those local archives; they have
**not been compared with publisher-issued hashes or a fresh upstream copy**.
They are accepted-file verification anchors, not proof of upstream authenticity.
The names `bematac-l1-wav.zip` and `bematac-l1.zip` are local names, not claims about
the publisher's filenames. Their manifest URLs are acquisition landing pages,
**not direct file-download URLs**; `access: manual` prevents HTTP retrieval.
This limits independent acquisition reproducibility until permitted upstream
access can confirm the same bytes. Do not silently replace the pins when a newer
archive differs.

Open the official download landing page using your permitted access, obtain the
L1 WAV and EXMARaLDA archives, and place them at:

```text
recordings/evaluation/sources/bematac-l1-wav.zip
recordings/evaluation/sources/bematac-l1.zip
```

The required archive members are respectively `2012-01-19-A.wav` and
`2012-01-19-A.exb`. The fetcher gives exact placement instructions and rejects
missing or mismatched files before clipping. It never extracts archive paths to
arbitrary destinations. All media/annotation/clip/reference SHA-256s are recorded
verbatim in [samples.json](samples.json).

## Fetch and verify

From the repository root, with FFmpeg installed:

```bash
uv run python scripts/fetch_evaluation_samples.py --manifest evaluation/samples.json --recordings recordings/evaluation
```

This downloads only permitted public sources, verifies all source hashes, decodes
with FFmpeg using exact output `-ss` / `-t` boundaries, and writes mono 16 kHz
`pcm_s16le` WAV. Metadata is stripped and bitexact flags are enabled. The verified
baseline uses **FFmpeg 6.1.1-3ubuntu5**; an incompatible decoder/resampler version
will fail the final byte hash rather than accepting different media. Duration is
checked to within one 16 kHz sample. A temporary clip/reference pair is published
only after both hashes match. Running again also re-verifies and reconstructs the
clips, so existing corrupt output cannot be accepted as a cache hit.

For each `<sample-id>.wav`, the script writes `<sample-id>.reference.json` in the
same local directory. Those normalized references match the committed files in
`evaluation/references/` byte for byte. They are CC BY derivatives; attribution
and changes are recorded in each JSON. AMI reads only manual `words/*.words.xml`
lexical tokens, excluding punctuation-only annotation tokens. BeMaTaC reads only
human diplomatic `*_dipl` tiers from the selected `.exb`; no inferred or generated
transcripts are used. Personal speaker metadata is omitted, leaving opaque IDs.

Reference times are shifted to clip-relative seconds. Words crossing a clip
boundary retain their full transcription and receive cropped intervals; this
policy is explicit and may affect boundary WER. Diarization turns are the timed
lexical activity intervals, preserving overlaps and excluding silent gaps; DER
is consequently an evaluation of this reference activity convention, rather than
an independently annotated continuous speech-region benchmark. Diplomatic
fillers, truncations, and uncertainty markers are retained. Evaluation's text
normalization remains responsible for punctuation/case handling.

## Checks and real GPU integration

```bash
uv run pytest tests/test_sample_manifest.py -v
uv run pytest tests -m 'not integration'
```

The integration test is opt-in and uses actual CUDA and prepared models. Prepare
the complete `.models/` directory with the existing `prepare-models` command
using your own authorized pyannote access before running:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
TRANSCRIBER_TEST_RECORDING=recordings/evaluation/ami-ES2002a-0000-0600.wav \
uv run pytest tests/integration/test_gpu_pipeline.py -m integration -v -rs
```

Use either manifest sample, or another recording known to contain multiple
speakers in [90, 150). The test makes a 60-second excerpt, runs the public CLI in
an isolated temporary output/cache directory with `.models` linked to the prepared
assets, and validates Markdown/JSON, speaker count, duration, and CUDA allocation
measurements. It removes `HF_TOKEN`, sets offline flags, and blocks/records Python socket
connection attempts in the model-preflight and inference child processes. Any
attempt fails the test even if a loader catches the resulting error.

Missing opt-in recording, CUDA, or prepared offline assets produces an explicit
skip. A skip is **not** a successful inference run. After authorized model
preparation on 17 November 2026, the credential-free real GPU integration check
passed (`1 passed in 26.52s`), including its separate offline model reload and
60-second, two-speaker transcription.

## Task 10 full-sample GPU evaluation — 17 November 2026

Both complete selected clips were transcribed and scored against their committed
human references on an NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB; driver
595.99.02). Settings were batch size 4, beam size 5, FP16, alignment enabled,
automatic language detection and automatic speaker count. `--force` ensured
ASR, alignment, diarization and assignment all ran; no cached stage was reused.

| Clip | Wall seconds | Wall RTF | Stage seconds | Stage RTF | WER | DER | cpWER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AMI, 600 s | 56.702 | 0.094503 | 48.367 | 0.080612 | 27.17% | 17.00% | 31.05% |
| BeMaTaC, 540 s | 54.107 | 0.100198 | 46.196 | 0.085548 | 30.91% | 31.25% | 47.73% |

Wall time covers the CLI transcription call, including its offline preflight and
output publication; it excludes one-time preparation and subsequent evaluation.
Stage time is the evaluator's sum of recorded inference-stage timings, excluding
unmeasured work. RTF is the corresponding runtime divided by clip duration.
DER uses zero collar, includes overlap, and follows the lexical-activity reference
convention described above. These are observed prototype results, not accuracy
or performance guarantees.

| Clip | Peak allocated CUDA MiB | Peak reserved CUDA MiB | Sampled whole-device peak used MiB |
| --- | ---: | ---: | ---: |
| AMI | 1629.81 | 2008 | 3198 |
| BeMaTaC | 1629.81 | 2174 | 3198 |

Allocated/reserved peaks come from PyTorch per-stage counters; CTranslate2 owns
additional allocations outside those counters. Whole-device usage was sampled
with `nvidia-smi` every 0.5 seconds, includes other device allocations, and can
miss shorter peaks. It is not an exact per-process peak.

Both runs had `HF_TOKEN` absent, all HF/Transformers/Datasets offline flags set,
local-only model loading, and zero attempted connections observed by the blocking
Python socket guard throughout transcription and evaluation. This is Python API
network evidence, not an OS-level firewall or packet capture. Model preparation
was the only operation given the credential, loaded with python-dotenv in process.

AMI produced four anonymous speakers and 117 segments, completed alignment, and
reported no warnings. BeMaTaC produced two diarized speakers and 141 segments,
completed alignment, and explicitly reported incomplete speaker assignment for
two words labelled `UNKNOWN`. `UNKNOWN` is not a third diarized person. Beginning,
middle and ending turns in both Markdown files were inspected; timestamps were
chronological, speaker labels anonymous, and JSON/source/configuration/measurement
fields valid. Public files contain no absolute filesystem paths or credentials;
only Markdown and JSON were emitted. Recognition and attribution errors remain
visible in the measured scores.

Local artifacts are retained under `outputs/<sample-id>/<sample-id>.md` and
`.json`, with copied evaluator reports under that sample's `evaluation/`
subdirectory. They are ignored by Git. For an ordinary prepared offline rerun,
repeat for each sample ID with no credential loaded:

```bash
sample_id=ami-ES2002a-0000-0600
env -u HF_TOKEN HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
uv run --offline --no-sync audio-transcriptions transcribe "recordings/evaluation/${sample_id}.wav" \
  --batch-size 4 --beam-size 5 --force
uv run --offline --no-sync audio-transcriptions evaluate \
  --reference "evaluation/references/${sample_id}.json" \
  --hypothesis "outputs/${sample_id}/${sample_id}.json"
```

Repeat with `sample_id=bematac-2012-01-19-A-0000-0540`. Copy the evaluator reports
before evaluating another hypothesis, since `outputs/evaluation/` is shared.

The verified runs additionally blocked Python socket connections; offline flags
alone do not provide that guard. Exact guarded-run commands, stage measurements,
model revisions, validation evidence and the integration-test correction are
recorded in the local Task 10 implementation report. The BeMaTaC source archive
provenance limitation above remains unchanged.

## Task 11 controlled comparisons and usable prototype

The [verified baseline and one-variable comparisons](../docs/benchmark-baseline.md)
record fresh full-sample baseline, batch 4 versus 8, beam 5 versus 3, and alignment
on versus off for **both** manifest clips. FP16, automatic language/speaker count,
prepared local models and `--force` remain fixed; runtimes, RTF, WER/DER/cpWER,
PyTorch allocated/reserved peaks, sampled device memory, warnings and limitations
are documented there. Task 10's table above is retained as earlier evidence,
separate from those fresh timings. The [project README](../README.md) documents
the tested one-file CLI, preparation, offline proof check, output formats and
cache behavior.

Generated comparison hypotheses, evaluator reports and guarded-run evidence stay
under ignored `outputs/task11/`; `evaluation/results/.gitkeep` reserves an empty
tracked directory and contains no committed generated measurements. Public
transcripts support only Markdown and schema 1.0 JSON.
