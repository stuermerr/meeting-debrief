---
name: meeting-debrief
description: Use when the user asks for meeting notes from a recording or raw transcript, or wants new meeting evidence added to a rolling Markdown master. Transcribe audio when needed, write individual notes in German by default, and preserve decisions, tradeoffs, questions, tasks, and uncertainty. Follow an explicit request for another notes language.
---

# Meeting notes workflow

Create a useful record from an occasional offline meeting: recording or transcript → individual notes → optional rolling master. Read [references/output-format.md](references/output-format.md) before writing either document or the final chat response. Use its consistent, scannable structure; omit empty optional sections.

## Scope and input

- Do only the stages requested. An audio-to-master request includes transcription, individual notes, and master reconciliation. A notes-only request starts from the supplied transcript. Do not start a separate to-do tracker or create issues unless asked.
- Work from the user's project. Inspect its actual CLI, output paths, existing notes, and master before acting; do not assume any personal machine path. In this repository, `./transcribe` is the local transcription launcher and `outputs/` is ignored by Git.
- Default notes language is German. Follow an explicit language or format request. Keep audio and raw transcripts intact and private; generated meeting notes belong in the ignored output area, not the public source tree.
- Read each relevant source in full, in bounded chunks if needed. Determine meeting dates from explicit evidence or unambiguous filenames, not file modification time. If chronology affects a conflict and is unclear, mark it unresolved.

## Transcription when requested

- Reuse an existing complete raw transcript only when it matches the recording and requested configuration. Otherwise use the project's supported local workflow, wait for completion, and inspect warnings and output. Never call a failed or partial transcript complete.
- In this repository, prefer `./transcribe '<recording>' --auto-speakers` when the speaker count is unknown. Use an exact count only when established. Preserve checkpoint reuse unless recomputation is requested or needed for correctness.
- Let WhisperX detect the recording language unless the user supplies one. For a supplied language, pass its WhisperX code with `--language`, for example `--language fr`. The first alignment for a new language may download WhisperX's default model. An exact speaker count means all distinct people heard anywhere in the recording, including brief participants; pass it with `--num-speakers N` instead of `--auto-speakers`.
- Content accuracy matters more than speaker-label perfection. Treat `UNKNOWN` as missing attribution, not an extra person. Correct an obvious recognition error only with context or audio evidence; mark uncertain names, numbers, technical terms, and negations.

## Individual notes

- Put the notes beside the raw transcript using the project's established filename. In this repository, use `outputs/<actual-output-directory>/<recording-stem>-postprocessed.md`. For transcript-only input, derive the stem from that source. Preserve existing notes with a snapshot before a substantive rewrite.
- Start with bullets for **Worum ging es?** and **Was kam heraus?** Then organize substantive information by topic. Include constraints, figures, examples, dependencies, and qualifications when they affect the meaning. Remove small talk and repetition.
- For every material decision, record its **status**, the choice, options actually discussed, stated pros/cons or criteria, rationale, and consequences or conditions. Do not invent an alternative or promote a proposal into a decision.
- Record **open and resolved questions** separately, including the answer's basis when resolved. If a later meeting changes an answer or decision, retain enough dated context to explain the change.
- List all actual action items with owner and deadline only when stated. Include **Neue Aufgaben für mich** as a short filtered view of tasks assigned to the user when their identity is known, followed by **Unsicherheiten im Transkript** and **Quellen & Stand**. It is not a second task store. If the assignment is uncertain, say so instead of guessing. If no new tasks are assigned, say so briefly.
- Keep paragraphs short; prefer bullets and small tables. Use emoji in headings sparingly as navigation cues. Do not expose speaker IDs in polished notes. Keep consequential transcription uncertainty visible.

## Rolling master when requested

- Use the named master. Otherwise use the existing master for the same meeting series; in this repository that is normally `outputs/meeting-notizen-gesamt-updated.md`, with `meeting-notizen-gesamt.md` as its earlier baseline. Never merge unrelated series.
- Before changing an existing master, save a dated copy in its established history folder. Skip the snapshot and rewrite if the evidence adds no substantive change. Keep source identity checks internal; do not print hashes or revision IDs in reader-facing notes.
- Reconcile **by topic**, not by appending meeting chapters. Compare every substantive old and new point: add new facts, merge repeats, retain unmentioned old facts, and explicitly date decisions that were superseded. A newer suggestion does not override an older confirmed decision.
- Keep open questions open until evidence resolves them; move resolved questions to the resolved view with their answer and source. Mark unresolved contradictions rather than choosing an unsupported winner.
- Link each source meeting's individual note and raw transcript. Use ordinary Markdown links with readable labels. Keep the master focused on current state, with a compact superseded-decisions section.

## Verify and report

- Check the completed notes against all source material for decisions versus proposals, alternatives and tradeoffs, numbers, owners, deadlines, chronology, open/resolved questions, and important uncertainty.
- Confirm source links resolve and only intended private output files changed. Preserve the user's public Git tree unless explicitly asked to modify it.
- Reply with short bullets: **Worum ging es?**, **Was kam heraus?**, key decisions with status, open questions, **Neue Aufgaben für mich**, and links to the individual note and updated master. Report any failed or skipped stage.
