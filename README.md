# 🎙️ Meeting transcription and structured notes

A small tool for meetings that somehow happen in-person and offline. Client lunch? Long coffee break? A room with actual people in it?

Transcription runs locally and can be used directly from the CLI (see “Usage without an agent” below). Postprocessing a transcript into structured meeting notes requires an agent. The agent reads the transcript and may send its content to its provider or connected tools.

## ✨ What it does

| Step | Result |
| --- | --- |
| 🎧 Transcribe | Audio in a WhisperX-supported language → local transcript with speaker labels |
| 📝 Make notes | [Codex skill](.agents/skills/meeting-debrief/SKILL.md) or [Claude skill](.claude/skills/meeting-debrief/SKILL.md) → German notes with decisions, tradeoffs, questions, and tasks |
| 📚 Keep context | Optional rolling overview across meetings |

- **Your task system, your choice:** Connect a to-do tool, calendar, Jira, or another system to your agent; ask it to file the tasks there.
- **Your files stay out of Git:** Recordings, transcripts, notes, models, and `.env` are ignored. See the [note format](.agents/skills/meeting-debrief/references/output-format.md).

## 🧰 Prerequisites

- **OS/GPU:** Linux with an NVIDIA CUDA GPU. Native Windows and macOS are not supported by the current pipeline; CPU inference is unavailable.
- **Tools:** Python **3.11**, [uv](https://docs.astral.sh/uv/getting-started/installation/), FFmpeg on `PATH`, compatible NVIDIA driver.
- **Models:** Internet for the first download and disk space for models/checkpoints.
- **Access:** Hugging Face read token for [pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1); accept its access conditions first.

## 🤖 Usage with an agent

1. Send your agent this prompt:

   ```text
   Clone https://github.com/stuermerr/local-meeting-debrief and follow its README to set up transcription for me.
   Guide me through the Hugging Face account, pyannote model access, and read-token setup with simple numbered steps and direct website links. For pyannote, tell me to scroll down to the "You need to agree to share your Hugging Face information" section. Explain one step at a time and wait when I need to sign in or accept conditions.
   Have me save HF_TOKEN locally in .env; never ask me to paste the token into chat. Preserve existing .env entries.
   Check the prerequisites, install dependencies, prepare the models, and tell me when setup is verified or what is blocking it.
   ```

   📋 Use GitHub's copy button at the top-right of the prompt block.

2. Start a new session in the repo root, so agent can discover the new skill.
3. Put your recording in `recordings/`, for example `recordings/meeting-with-my-buhh.m4a`.
4. Call the skill and name the recording:

   > $meeting-debrief meeting-with-my-buhh.

   WhisperX detects the recording's language and speakers by default. If you know the number of speakers or language, tell the agent:

   > $meeting-debrief meeting-with-my-buhh,  max 2 speakers, german language

   **Speaker count = everyone who speaks at any point**, including brief visitors. If unknown, the skill detects the count automatically.

   Meeting notes are in German by default. To make another language the default for future notes, tell your agent:

   > Transform the meeting notes output template into \<language\> instead of German.

## 💻 Usage without an agent

Run these commands from the repository root:

1. Install the locked Python environment:

   ```bash
   uv --no-config sync --locked --python 3.11
   ```

2. Set up Hugging Face access for speaker separation:

   - Create a [Hugging Face account](https://huggingface.co/join), or [sign in](https://huggingface.co/login).
   - Open [pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) while signed in. Complete the access form and accept the model's conditions.
   - Open [Access Tokens](https://huggingface.co/settings/tokens), create a **Read** token, and copy it. Use the same account that accepted the model conditions.
   - If `.env` does not already exist, copy the [sample file](.env.sample) in the repo root:

   ```bash
   cp .env.sample .env
   ```

   - Add your token to `HF_TOKEN` in the ignored `.env` file, keeping any existing entries. Save it locally; do not paste it into chat or commit it:

   ```dotenv
   HF_TOKEN=your-read-token
   ```

3. Prepare the core models once:

   ```bash
   uv run --no-sync audio-transcriptions prepare-models
   ```

4. Put a recording in `recordings/` and transcribe it locally:

   ```bash
   ./transcribe recordings/meeting-with-my-buhh.m4a --auto-speakers
   ```

   Add `--language fr` to override language detection, or replace `--auto-speakers` with `--num-speakers 2` when the speaker count is known. The CLI creates raw transcripts; the skill turns them into meeting notes.

## 📁 Outputs & privacy

- **Raw transcripts:** Markdown and JSON in `outputs/<recording-name>/`.
- **Meeting notes:** Separate file beside the transcript; optional rolling overview.
- **Model downloads:** Initial setup needs internet. When word alignment is first needed for a new language, WhisperX automatically downloads its language-specific alignment model; that first use also needs internet. Later uses of the cached model do not need another download. WhisperX has no default alignment model for some languages; those transcripts retain segment timing without word alignment.
- **Agent privacy:** When you use the skill, check your agent's provider and connected-tool settings before sharing sensitive meeting content.

## 🔎 Limits & help

- **Check the transcript:** Names, numbers, speaker labels, decisions, and tasks can be wrong.
- **Setup stuck?** Check Hugging Face access and CUDA. **Run stuck?** Check the recording, GPU, and free disk space. See `./transcribe --help`.
- **Evidence:** [Evaluation guide](evaluation/README.md) · [Prototype benchmark and limitations](docs/benchmark-baseline.md). Two reference clips do not establish production accuracy.

## 📄 License

The project code and meeting notes skill are [MIT licensed](LICENSE). Third-party evaluation material keeps its original terms; see the [evaluation guide](evaluation/README.md).
