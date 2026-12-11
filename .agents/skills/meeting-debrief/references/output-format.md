# Output format

Use these layouts for German notes. Omit empty optional topic, decision, or uncertainty entries; keep the two opening bullets and the personal-task section even when there is no outcome or no task. Place details in the file, and keep the chat response short. Do not copy the full raw transcript into the polished note.

## Individual meeting note

```markdown
# 📋 [Meeting title] · [YYYY-MM-DD or date unclear]

- **Worum ging es?** [Purpose and main topics, briefly.]
- **Was kam heraus?** [Outcome, or: No decision yet; next clarification.]

| Feld | Wert |
| --- | --- |
| Datum | [Established date or unclear] |
| Beteiligte | [Only established names or roles; otherwise unknown] |
| Quelle | [Rohtranskript](meeting.md) |
| Stand | [For example: prepared from transcript; critical passage unchecked] |

## 🧭 Themen und Ergebnisse

### [Topic]

- **Stand:** [What is known or currently agreed?]
- **Details und Bedingungen:** [Material numbers, constraints, examples, dependencies.]
- **Einordnung:** [Reported claim, proposal, assumption, or confirmed fact.]

## ✅ Entscheidungen und Abwägungen

### [Decision or proposal]

- **Status:** Beschlossen | Vorläufig beschlossen | Vorschlag
- **Festlegung:** [Exact choice or proposed choice.]
- **Optionen und Abwägung:** [Only alternatives, advantages, disadvantages, and criteria actually discussed.]
- **Begründung:** [Stated reason, or: not stated.]
- **Folgen und Bedingungen:** [What changes; what still has to hold.]
- **Quelle:** [Transcript link or timestamp when useful.]

## ❓ Fragen

| Frage | Status | Antwort oder aktueller Stand | Nächster Klärungsschritt |
| --- | --- | --- | --- |
| [Question] | Offen | [Known facts and missing information] | [Only if stated] |
| [Question] | Geklärt | [Answer and its basis] | — |

## 📌 Aufgaben und nächste Schritte

- [ ] **[Task]** — **Zuständig:** [Stated person/role or not assigned]; **Termin:** [Stated date or not mentioned]

## 🙋 Neue Aufgaben für mich

- [ ] [Task assigned to the user; link or reference to the task above]

[If none: Keine neuen Aufgaben für dich genannt. If user identity or assignment is unclear: Zuordnung unklar; nicht als eigene Aufgabe übernommen.]

## ⚠️ Unsicherheiten im Transkript

- **[Passage/time]:** [What is uncertain and why it matters.]

## 🔗 Quellen & Stand

- Rohtranskript: [Rohtranskript](meeting.md)
- Aufnahme: [Aufnahme](../../recordings/meeting.m4a), falls vorhanden
- Aufbereitung: [Date]
```

## Rolling master

```markdown
# 📚 Meeting-Übersicht · Stand [YYYY-MM-DD]

- **Worum geht es?** [Scope of this meeting series.]
- **Aktueller Stand:** [Most important confirmed outcome or unresolved point.]

## 🧭 Aktueller Stand nach Themen

### [Topic]

- **Gültiger Stand:** [Last confirmed position.]
- **Abwägung und Grund:** [Relevant criteria and rationale.]
- **Bedingungen:** [Limits and dependencies.]
- **Offen:** [Unresolved matters.]
- **Quellen:** [Links to decisive individual meeting notes.]

## ✅ Aktuelle Entscheidungen

| Entscheidung | Status | Abwägung und Grund | Seit | Quelle |
| --- | --- | --- | --- | --- |
| [Decision] | Bestätigt / vorläufig | [Concise basis] | [Date] | [Link] |

## ❓ Offene und geklärte Fragen

| Frage | Status | Antwort oder fehlende Information | Quelle |
| --- | --- | --- | --- |
| [Question] | Offen | [What is missing] | [Link] |
| [Question] | Geklärt | [Answer and basis] | [Link] |

## 📌 Offene Aufgaben

- [ ] **[Task]** — **Zuständig:** [Established or not assigned]; **Termin:** [Established or not mentioned]; **Quelle:** [Link]

## 🙋 Neue Aufgaben für mich

- [ ] [New task assigned to the user by the latest meeting; no second task store]

[If none: Keine neuen Aufgaben für dich aus dem neuen Meeting.]

## 🔄 Ersetzte Entscheidungen

| Früherer Stand | Neuer Stand | Grund der Änderung | Datum und Quelle |
| --- | --- | --- | --- |
| [Old confirmed state] | [New confirmed state] | [Stated reason] | [Date, link] |

## 🔗 Quellen & Stand

- [Meeting date]: [Notiz](meeting/meeting-postprocessed.md) · [Rohtranskript](meeting/meeting.md)
- Ungeprüfte oder widersprüchliche Stellen: [Brief list, or none known]
```

`[Link to individual note]` and `[Link to raw transcript]` mean two distinct clickable Markdown links, not plain file names. Do not display content hashes, source revision IDs, or a duplicate source ledger. Use an internal comparison to avoid integrating an unchanged meeting twice.

## Chat response

```markdown
✅ **[Meeting title] aufbereitet**

- **Worum ging es?** [Short bullet-sized description.]
- **Was kam heraus?** [Outcome or current status.]
- **Entscheidungen:** [Up to three important choices, each with status.]
- **Abwägung:** [Most relevant stated reason or tradeoff, if any.]
- **Offen:** [Up to three unresolved questions.]
- **Neue Aufgaben für mich:** [Assigned tasks, or none; note uncertain assignment.]
- **Unsicher:** [Only consequential transcript uncertainties.]

[Individual note](relative-or-absolute-path) · [Rolling master](relative-or-absolute-path, if updated)
```

Use short bullets, not a long summary paragraph. Omit an empty optional line. Do not prompt to add tasks to a separate to-do list.
