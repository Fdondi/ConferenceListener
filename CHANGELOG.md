# Changelog

The crate version lives in `Cargo.toml` (`version = "MAJOR.MINOR.PATCH"`) and is shown by
`tl --version` and in the web UI header. It is a single source of truth: `src/lib.rs`
exposes it as `talk_listener::VERSION` and `src/server.rs` injects it into
`src/ui/index.html` (the `{{VERSION}}` placeholder).

## Versioning convention (mandatory for every agent)

Agents (Mistral Vibe, Claude, Cursor) must bump the version on every conversation and
every turn in which they change anything in this repository:

- **MINOR** (second component): +1 at the start of each agent conversation. When it
  increments, PATCH resets to 0.
- **PATCH** (third component): +1 on every turn of the conversation that makes changes.
- **MAJOR** (first component): reserved for breaking changes; leave it alone otherwise.

Example: version `0.2.0` is the first turn of the second conversation epoch; the next
turn in the same conversation is `0.2.1`; the first turn of the next conversation is
`0.3.0`.

Every version bump must be recorded below in the same change, one entry per version:

```
## [x.y.z] — YYYY-MM-DD
- Agent: <mistral | claude | cursor>
- Conversation/turn: <n>/<m> (as counted by the agent)
- Changed: <what changed in this version>
```

Entries are kept newest-first. If a turn makes no changes, do not bump the version.

## [0.5.0] — 2026-10-16
- Agent: mistral
- Conversation/turn: 1/1
- Changed: `tl live` (web UI mode) no longer exits when the session ends — Stop recording
  used to tear down the in-process server, so the After tab's finalize call had nothing
  to reach. The process now parks after the session is saved (like `tl serve`), keeping
  the UI reachable for finalize and for starting another session; Ctrl-C stops a running
  session, and quits once no session is running.

## [0.4.4] — 2026-10-16
- Agent: mistral
- Conversation/turn: 1/5
- Changed: `tl live --resume` with no argument continues the last lecture (the most
  recent live session in <sessions_dir>); the new `tl sessions` lists every session —
  id, date, length, segment count, live/file — and marks the one a bare `--resume`
  picks; resuming a file session with the mic is now rejected in the pipeline, not
  just in the web API.

## [0.4.3] — 2026-10-16
- Agent: mistral
- Conversation/turn: 1/4
- Changed: a Pause button on the During page stops listening (mic off at once, for power
  saving and not eavesdropping during a break) but stays on the page; paused, the same
  button reads Resume and continues the session via the new `POST /api/live/resume`,
  which appends to the existing database (only live sessions; audio retention continues
  if the session kept its WAV).

## [0.4.2] — 2026-10-16
- Agent: mistral
- Conversation/turn: 1/3
- Changed: each capture run is recorded (new `recording` table, schema v4: wall-clock
  start/end and the transcript range it covers); the report shows a "Recorded: N runs"
  header line and splits the transcript into per-run sections with those timestamps,
  including sections for runs that captured nothing (the gap is part of the record).
  Single-run reports are unchanged.

## [0.4.1] — 2026-10-16
- Agent: mistral
- Conversation/turn: 1/2
- Changed: `tl live --resume <id|path>` continues an interrupted lecture: it opens the
  session's database instead of creating one, reuses the stored title, language and
  priming, and shifts new audio past the end of the existing transcript timeline; the
  retained WAV is appended to when it exists.

## [0.4.0] — 2026-10-16
- Agent: mistral
- Conversation/turn: 1/1
- Changed: Ctrl-C in `tl live` and `tl serve` prints the session id and the command that
  resumes the lecture later (previously only the database path was printed after the
  drain, which a second Ctrl-C would never reach).

## [0.3.3] — 2026-10-16
- Agent: mistral
- Conversation/turn: 1/4
- Changed: AGENTS.md now forbids running the test suite or other heavy builds — the
  machine runs live sessions on the GPU and the single user will find bugs in use.

## [0.3.2] — 2026-10-16
- Agent: mistral
- Conversation/turn: 1/3
- Changed: a "Stop recording" button on the During page (stops the session and jumps to
  After); the live snapshot now reports `stopping` (stop requested, pipeline draining),
  and while the session is finishing up the After page shows in red next to Finalize
  "(finishing up, last MM:SS still missing)" — shrinking to "(finishing up…)" once the
  transcript is complete and only the tail digest remains, and clearing when done.

## [0.3.1] — 2026-10-16
- Agent: mistral
- Conversation/turn: 1/2
- Changed: `/api/finalize` no longer waits for the live pipeline to drain — the mic
  stops immediately and the reconciliation runs at once while the tail digest
  finishes in the background (the end-of-session render includes the final report);
  the web UI shows "Stopping…" when finalizing a live session, and the Finalize
  button turns red and reads "Finalize without your notes" while the notes field is
  empty.

## [0.3.0] — 2026-10-16
- Agent: mistral
- Conversation/turn: 1/1
- Changed: `/api/finalize` on the session that is still live now ends the lecture: it
  stops the recording and waits for the pipeline to digest the tail before reconciling,
  so the final report covers the whole talk; the web UI clears the on-air indicator
  immediately after finalizing.

## [0.2.0] — 2026-10-16
- Agent: mistral
- Conversation/turn: 1/1
- Changed: version is now shown by `tl --version` and in the web UI (page title and
  header badge), sourced from `Cargo.toml` via `talk_listener::VERSION`; established
  this changelog and the MINOR/PATCH conversation/turn convention (see `AGENTS.md`).

## [0.1.0] — 2026-10-01
- Agent: (initial development, pre-convention)
- Changed: initial codebase.
