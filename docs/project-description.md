🎙️ Project: Local AI Meeting Transcriber

🎯 Goal

Lightweight Python app for local meeting transcription

Fast, accurate, fully offline inference

Recordings: typically 30–60 minutes

Languages: German and English

Speaker diarization with speaker labels

Simple transcript export (Markdown, JSON)

⚙️ Tech Stack

WhisperX with large-v3-turbo

VAD for speech detection

pyannote.audio for speaker diarization

NVIDIA CUDA for GPU acceleration

Python + uv

Optional lightweight UI (Streamlit)

💻 Hardware

Linux Mint

NVIDIA RTX 4070 Laptop GPU

8 GB VRAM

NVIDIA Driver 595.99.02

🚀 Performance & Quality

Prioritize transcription accuracy, speaker attribution and processing speed

Explore batch size (default=4, evaluate 8) , FP16, beam size (default=5, evaluate 3) and GPU memory optimization

Evaluate whether forced alignment is necessary

Consider context-aware batching

Keep the processing pipeline fully local

🧩 Development

Start with a minimal working prototype

Test with 2-3 5min real meeting recordings which u shall find online and download into this project recordings/

Measure transcription quality (WER), speaker accuracy, runtime and VRAM usage

Extend to a simple UI if useful

Use Superpowers to brainstorm architecture if necessary, evaluate trade-offs and plan implementation before coding

Primary principle: Keep it simple, local, accurate and fast. challenge assumptions and propose better approaches where appropriate.
