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

## [0.8.0] — 2026-10-28
- Agent: claude
- Conversation/turn: 1/3 (turns 1–2 were analysis only, no changes)
- Changed: the local LLM server's context and KV cache type are configurable:
  `ctx_size`, `parallel` and `kv_cache` under `[llm]` (defaults 16384, 2, f16, as
  before). Two selectors next to "Local LLM" in the web UI header change context and KV
  cache at runtime, saved in `data/llm-server.json`. A llama-server that `tl` started is
  restarted with the new settings as soon as no request is running on it: right away
  when idle, otherwise before the next local LLM call, so a digest is never cut off. The
  header shows "restart pending" until then. A quantized cache (q8_0, q4_0, …) adds
  `-fa on -ctk <type> -ctv <type>`. Settings that leave a slot smaller than
  `[digest] compact_tokens` + 2500 tokens are refused. The flags each server was started
  with are recorded in `data/logs/<name>.args` and in `model-servers.log`.
  `scripts/start-servers.sh` takes `LLM_CTX`, `LLM_PARALLEL` and `LLM_KV`.

## [0.7.0] — 2026-10-21
- Agent: claude
- Conversation/turn: 1/1
- Changed: a model picker in the web UI header chooses Claude Haiku 5.5, Sonnet 5.5 or
  Opus 5.5 and the effort level, or the local model only. It is saved in
  `data/cloud-choice.json` and applies from the next call, also in a running session and
  the CLI. Haiku requests skip the server-side fallback (Haiku has none), and Haiku 5.5
  is priced at its own rates, including the higher rate above a 100K-token prompt. The
  header shows what Claude cost for the open talk and since `tl` started. Finalize calls
  are now logged in the session and count against its budget. When Claude is chosen but
  unreachable (offline, DNS, timeout) or has no credentials, finalize falls back on the
  local LLM and the UI or CLI shows a warning. New "Ask about this talk" panel under the
  final report (and `tl ask`): Claude answers from the whole transcript, with `[mm:ss]`
  links into it; the local LLM answers from the lines that match the question. Turns are
  stored in a new `qa` table and listed in the Markdown report. Once there are questions,
  "Finalize conversation" re-runs the final pass with the previous report and the
  conversation, which fixes what the conversation found and adds an "Explained" section
  for the background that needed explaining.

## [0.6.0] — 2026-10-20
- Agent: cursor
- Conversation/turn: 1/1
- Changed: `tl` starts the local llama-server and embedding server when a command needs them and they are not already up. Servers it started are stopped after a successful finalize (CLI or the UI button), and also after 30 minutes with no LLM or embedding request. A server already running (typically via `scripts/start-servers.sh`) is left alone.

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
