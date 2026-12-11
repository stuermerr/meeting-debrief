# Local model compatibility

Validated on 2026-11-16 with CPython 3.11.14, Linux x86_64, NVIDIA driver
595.99.02, and an NVIDIA GeForce RTX 4070 Laptop GPU (8,189,181,952 bytes).
The driver supports CUDA 13.2; the installed PyTorch wheel uses CUDA 12.8.
This is a CUDA-enabled lock, with no CPU fallback.

## Exact locked versions

`uv.lock` is authoritative. Install it with:

```bash
UV_CACHE_DIR=/tmp/audio-transcriptions-uv-cache uv --no-config sync --locked
```

| Package | Locked version |
| --- | --- |
| whisperx | 3.8.6 |
| pyannote.audio | 4.0.7 |
| torch | 2.8.0 (runtime build: 2.8.0+cu128) |
| torchaudio | 2.8.0 |
| torchcodec | 0.7.0 |
| ctranslate2 | 4.9.0 |
| faster-whisper | 1.2.1 |
| transformers | 4.57.6 |
| huggingface-hub | 0.36.2 |
| jiwer | 4.0.0 |
| pyannote.metrics | 4.2.0 |
| nvidia-cublas-cu12 | 12.8.4.1 |
| nvidia-cudnn-cu12 | 9.10.2.21 |
| pytest | 9.2.0 |
| ruff | 0.17.5 |
| mypy | 2.4.1 |

## Dependency and CUDA smoke evidence

The smoke check imported the real implementation submodules, since importing
`whisperx` alone does not exercise its lazy dependencies. It also checked
CTranslate2's CUDA compute types and executed a CUDA matrix multiplication.
Equivalent repeatable check in the locked environment:

```bash
UV_CACHE_DIR=/tmp/audio-transcriptions-uv-cache uv run python - <<'PY'
import importlib
import os
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
for name in (
    "torch", "torchaudio", "torchcodec", "whisperx", "whisperx.asr",
    "whisperx.alignment", "whisperx.diarize", "pyannote.audio",
    "pyannote.metrics", "jiwer", "pytest", "ruff", "mypy",
):
    importlib.import_module(name)
    print("IMPORT OK", name)
import torch
import ctranslate2
print("TORCH BUILD", torch.__version__)
print("CUDA RUNTIME", torch.version.cuda)
print("CUDA AVAILABLE", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA required; CPU fallback forbidden"
print("CUDA DEVICE", torch.cuda.get_device_name(0))
print("CUDA MEMORY", torch.cuda.get_device_properties(0).total_memory)
print("CTRANSLATE2 CUDA COMPUTE TYPES",
      sorted(ctranslate2.get_supported_compute_types("cuda")))
x = torch.ones((1024, 1024), device="cuda")
assert (x @ x)[0, 0].item() == 1024
torch.cuda.synchronize()
print("CUDA MATMUL OK")
del x
torch.cuda.empty_cache()
PY
```

Observed output (exit 0):

```text
IMPORT OK torch
IMPORT OK torchaudio
IMPORT OK torchcodec
IMPORT OK whisperx
IMPORT OK whisperx.asr
IMPORT OK whisperx.alignment
IMPORT OK whisperx.diarize
IMPORT OK pyannote.audio
IMPORT OK pyannote.metrics
IMPORT OK jiwer
IMPORT OK pytest
IMPORT OK ruff
IMPORT OK mypy
TORCH BUILD 2.8.0+cu128
CUDA RUNTIME 12.8
CUDA AVAILABLE True
CUDA DEVICE NVIDIA GeForce RTX 4070 Laptop GPU
CUDA MEMORY 8189181952
CTRANSLATE2 CUDA COMPUTE TYPES ['bfloat16', 'float16', 'float32', 'int8', 'int8_bfloat16', 'int8_float16', 'int8_float32']
CUDA MATMUL OK
```

The Codex filesystem sandbox omits `/dev/nvidia*`: `nvidia-smi` inside it fails
with exit 9. Running the read-only GPU check and the smoke program outside that
sandbox exposes the GPU and produces the successful evidence above. Production
runs need equivalent device visibility; changing to CPU is not a remedy.

An additional offline check loaded WhisperX's bundled Pyannote VAD checkpoint
onto CUDA and released it successfully (`BUNDLED WHISPERX VAD CUDA LOAD OK`,
`VAD CLEANUP OK`). Lightning reported an in-memory checkpoint format upgrade
from 1.5.4 to 2.6.6; no checkpoint upgrade command was run.

## Preparation and offline verification

Construct `WhisperXModelRuntime` only at the application boundary, then pass
`ProjectPaths.models` to `prepare_models(cache_dir, token, runtime)`. The result
is returned only after all assets have been loaded again with offline flags
and without credentials. `verify_models_offline` performs the reload alone.
Unit tests inject a `ModelRuntime` fake and do not import inference libraries.

The prepared asset set is:

| Asset | Identity / cache location |
| --- | --- |
| ASR | `large-v3-turbo`, CUDA float16; `asr/` |
| VAD | WhisperX's packaged Pyannote checkpoint copied into `vad/pytorch_model.bin` |
| German alignment | `VOXPOPULI_ASR_BASE_10K_DE`; `align/wav2vec2_voxpopuli_base_10k_asr_de.pt` |
| English alignment | `WAV2VEC2_ASR_BASE_960H`; `align/wav2vec2_fairseq_base_ls960_asr_ls960.pth` |
| Sentence data | NLTK `punkt_tab`, including German and English; `nltk/` |
| Diarization | Complete `pyannote/speaker-diarization-community-1` snapshot; `huggingface/` |

WhisperX 3.8.6's default German/English alignment uses TorchAudio, whose direct
download is unaffected by Hugging Face offline flags. The runtime checks the
local checkpoint first. It also prepares NLTK sentence data, which WhisperX
would otherwise attempt to download while aligning. ASR preflight resolves the
local `refs/main` for faster-whisper's locked turbo repository, then requires
nonempty `config.json`, `model.bin`, `preprocessor_config.json`, `tokenizer.json`,
and `vocabulary.json` files in that exact snapshot before any ASR/VAD loader or
Hub call. WhisperX receives the validated snapshot directory plus explicit
`local_files_only`. This blocks faster-whisper's online tokenizer fallback when
`tokenizer.json` is missing, including when Hugging Face was already imported
with its cached offline constant false. Missing files, dangling links, empty
files, and invalid refs produce safe errors directing online preparation.
Alignment also receives `model_cache_only`. Pyannote 4.0.7
has no `Pipeline.from_pretrained(local_files_only=...)` argument, so the runtime
resolves a complete local snapshot with `snapshot_download(local_files_only=True)`
and loads that local directory with `token=False`.

Offline verification sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and
`HF_DATASETS_OFFLINE=1` before its loaders. Explicit local paths and flags enforce
cache-only access for the prepared core models. Transcription allows WhisperX to
download its default alignment model when it first encounters another language.
Telemetry is disabled with
`PYANNOTE_METRICS_ENABLED=0` and `HF_HUB_DISABLE_TELEMETRY=1`.
`HF_HUB_DISABLE_IMPLICIT_TOKEN=1` prevents ambient authentication. The supplied
token is sent only to the online diarization snapshot loader and is never
persisted in returned metadata or environment variables. Loader output is
suppressed and exceptions are replaced without retaining their secret-bearing
context. Preparation is sequential: these process-wide settings and output
suppression must not run concurrently with other work in the same process.

Each real adapter drops its model references and loader tracebacks before
`release_cuda()` calls `gc.collect()` and `torch.cuda.empty_cache()`. CUDA stage
metrics synchronize before reset and after work; the existing `_mb` fields
report bytes divided by 1024². PyTorch allocator peaks do not account for
allocations owned by CTranslate2, so these are not total-device VRAM peaks.

## External asset status and verified evidence

The initial Task 4 check on 2026-11-16 had no authenticated model access and
received HTTP 401; a later Task 10 preparation attempt received HTTP 403.
Those were historical preparation blockers, resolved during Task 10 fix round 3.
The prepared set subsequently passed a real credential-free offline reload,
the socket-blocked GPU integration, and full English/German sample evaluations.
Task 11 then completed eight fresh CUDA benchmark runs (both full samples across
four configurations); see [the benchmark evidence](benchmark-baseline.md).
No credentials or model files are checked in.

The 2026-11-17 final review fixes reverified all real models offline and the
60-second multi-speaker pipeline on CUDA, with `HF_TOKEN` removed and outbound
Python socket connections blocked. The same test also runs a second invocation
using all four checkpoints and verifies fresh wall-time/reuse metadata while
retaining the historical stage measurements. The gate fails model-load errors
and CUDA failures on a visible NVIDIA device; it skips only absent prerequisites.
The filesystem sandbox hides NVIDIA devices, so this check requires equivalent
GPU device visibility to the production process.

ASR and diarization metadata now include the resolved immutable Hub commit
hashes. Preparation records only those hashes in a private receipt after offline
loads succeed. Transcription uses the loaded identities for both checkpoint keys
and pinned local snapshot loaders. A changed cached `main` reference invalidates
only the corresponding inference stage and its dependents; earlier checkpoints
without revision-aware keys are recomputed. The receipt is informational and is
never trusted instead of resolving/loading the actual cached snapshots.

## Official interface references

- [WhisperX ASR loader](https://github.com/m-bain/whisperX/blob/v3.8.6/whisperx/asr.py)
- [WhisperX alignment and NLTK fallback](https://github.com/m-bain/whisperX/blob/v3.8.6/whisperx/alignment.py)
- [WhisperX packaged VAD loader](https://github.com/m-bain/whisperX/blob/v3.8.6/whisperx/vads/pyannote.py)
- [faster-whisper tokenizer fallback](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py)
- [faster-whisper turbo mapping and downloaded files](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/utils.py)
- [Pyannote pipeline loader](https://github.com/pyannote/pyannote-audio/blob/4.0.7/src/pyannote/audio/core/pipeline.py)
- [Community-1 model card, gating, and offline use](https://huggingface.co/pyannote/speaker-diarization-community-1)
- [Hugging Face offline environment flags](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables)
