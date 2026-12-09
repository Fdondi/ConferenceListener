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

## [0.24.0] — 2026-12-09
- Agent: mistral
- Conversation/turn: 1/1
- Changed: During tab reordered — the curated summary (the cleaned-up talk, refreshed about
  every ten minutes) is now pinned at the very top and always visible (no longer hidden on
  the Claude route), with the exact live transcript directly under it; speakers, controls,
  ask/feed panels moved below. Summary panel capped at 26vh and the live transcript at 62vh
  so both stay on screen together.

## [0.23.0] — 2026-12-09
- Agent: mistral
- Conversation/turn: 1/1
- Changed: llama-server lookup is location-independent — `llama_bin()` now also checks the
  global llama root (`$TL_LLAMA_DIR`, else `<data root>/llama`) and a repo checkout under
  the `tl` binary, and resolves `llama-server` on `PATH` for real; `scripts/setup-llama.sh`
  installs into that global root, so a `cargo install`ed `tl` starts the servers (and
  finalizes) from any working directory.

## [0.22.0] — 2026-12-09
- Agent: mistral
- Conversation/turn: 1/1
- Changed: Q&A threads — a stored turn can now be answered with a reply (`reply_to` on the
  `qa` table, `/api/ask`, and `ask::ask`): each request/answer in the During and After tabs
  has a "Reply" composer underneath, and the model sees the thread being replied to. The
  During tab's heading says "Ask about the talk" when nothing is highlighted, "Ask about
  this moment" otherwise.

## [0.21.0] — 2026-12-09
- Agent: mistral
- Conversation/turn: 1/1
- Changed: fixed a compile error in `src/finalize.rs` — `unwrap_or_else(|| json!([]))`
  produced a `serde_json::Value` where a `Vec<Value>` was expected; replaced with
  `unwrap_or_default()`.

## [0.20.1] — 2026-11-25
- Agent: mistral
- Conversation/turn: 1/2
- Changed: split the local digest into two texts so the model's input stops growing. Each
  digest now stores an `account` (new column on `digest`, migrated in `store::migrate`) —
  the cumulative full content of the talk, appended to by the model's `appends` and shown
  to the user inline in the transcript ("Added at mm:ss" blocks) — and a `summary`, a
  compact abstract shown on top in the UI and the *only* text of earlier stretches fed
  back to the model (`src/llm/digest.rs`: prompt, schema, `apply`; `src/pipeline.rs`). The
  account is never fed back nor re-emitted by the local model, so digest prompts stay
  bounded no matter how long the lesson runs. Claude/Opus gets the full-length account
  instead: `finalize::cloud_input` and `ask::context` now send `latest_account()`. The
  local finalize pass sees only the abstract and returns just `appends`, which are applied
  to the stored account to form the report's full text. Exact find→replace edits are gone
  from the digest (the model never sees the account, so they had no target). Not compiled
  or run here (live session owns the GPU); `rustfmt` parse-checks pass on all edited files.

## [0.20.0] — 2026-11-25
- Agent: mistral
- Conversation/turn: 1/1
- Changed: summaries are now the full content of the lesson, not a gist. The local model's
  running account (`src/llm/digest.rs`) has no word cap and is never rewritten: each digest
  only appends the new stretch's content in full (filler removed, verbose or meandering
  exposition compacted, 100% of the concepts retained) plus exact find→replace edits, since
  the whole account may not fit in the model's output — the rewrite mode and the
  180/220-word caps are gone (`src/pipeline.rs` no longer forces a rewrite). The local
  finalize pass (`src/finalize.rs`) likewise returns `appends`/`edits` applied to the running
  account instead of re-emitting a 250-word summary, so a local report carries the full
  account too. Claude's `organized` prompt now states the same standard explicitly (nothing
  omitted other than filler, no length limit) and the web UI shows the organized talk in the
  final report (it previously only appeared in the Markdown). Not compiled or run here — the
  live session owns the GPU; `rustfmt` parse-checks pass on all edited files.

## [0.19.0] — 2026-11-25
- Agent: mistral
- Conversation/turn: 1/1
- Changed: data, models and config no longer resolve relative to the working directory, so a
  globally installed `tl` works from anywhere. New `src/paths.rs`: data root is
  `$TL_DATA_DIR` / `$XDG_DATA_HOME/talk-listener` / `~/.local/share/talk-listener` (sessions,
  courses, profile, primes, logs, cloud log, saved model choices all live under it), models
  root is `$TL_MODELS_DIR` / `<data root>/models`, config is read from `./config.toml` or
  `~/.config/talk-listener/config.toml` (plus `.env` from both places), and the llama-server
  binary is found via `$TL_LLAMA_BIN`, next to `tl`, `./tools/llama` or `PATH`. All defaults
  in `config.rs` point at these roots; `model_servers.rs` derives its log dir from the
  config instead of a hardcoded `data/logs`. `scripts/fetch-models.sh`, `fetch-eval-data.sh`
  and `start-servers.sh` use the same global locations. Existing `data/` and `models/` were
  moved to `~/.local/share/talk-listener/` with symlinks left in the repo, and `.env` copied
  to `~/.config/talk-listener/`.

## [0.18.3] — 2026-11-05
- Agent: claude
- Conversation/turn: 9/8
- Changed: added `finalize-speed-findings.md`, the findings on getting Finalize under 60 s
  (clean-up test with Haiku and Sonnet, costs, caching, transcriber confidence), to finish
  later. No code changes.

## [0.18.2] — 2026-11-05
- Agent: claude
- Conversation/turn: 9/2
- Changed: not compiled or run when written.
  - **Notes typed at the start of a lesson are kept.** `run_session` saved them only on a
    resume (`!fresh`), so a new lesson lost them and a resume overwrote its stored notes.
    It now saves them on a new lesson only, as its comment said.
  - **Each session's Claude call records how long it took**, retries included: new
    `cloud_call.duration_secs` (schema 9), shown by `tl cloud-log` and in the log line. No
    call was timed before, so the aim of under 60 s couldn't be checked.

## [0.18.1] — 2026-11-05
- Agent: mistral
- Conversation/turn: 8/5
- Changed: the Courses-tab calendar blocks and the per-course "Schedule:" line now
  include the day of the week (`Mon 14:00–16:00`), not just the time.

## [0.18.0] — 2026-11-05
- Agent: claude
- Conversation/turn: 9/1
- Changed: Opus on request, the local LLM only when Claude can't be used, and transcript
  removal. Not compiled or run when written: run `cargo test` when no session is live.
  - **No automatic Claude calls.** Removed `auto_escalate`, `max_auto_per_session`,
    `auto_window` and the live Analyzer's cloud client. Claude runs on Finalize, on a
    request (highlight and/or comment), and on explicit CLI commands. Default
    `session_budget_usd` goes from 1 to 2.
  - **Who may use Claude.** `cloud::policy` (evaluated at call time, enforced in
    `session_exchange`) combines the lesson's new `cloud_override` (schema 8), the course's
    new `offline` flag, `[cloud] enabled` and the header's "Local model", which now also
    stops Finalize. A missing or unreadable course file blocks too. New: `/api/course/offline`,
    `/api/session/cloud`, `tl course --offline/--online`, `--allow-cloud` on `tl live` and
    `tl process`. Priming an offline course stays local.
  - **The local LLM stays off when it isn't needed.** `cloud::reachable` really checks
    `GET /v1/models` (cached 30 s); `cloud::route` gives Claude or Local(why). Sessions start
    the servers only on Local; the worker asks at each tick, so a dropped network catches up
    and a returning one stops. "Out of credit" also falls back, since `/v1/models` still
    succeeds then.
  - **Local digests.** The prompt is the last summary plus the new stretch; the past-transcript
    prefix and `[digest] compact_tokens` are gone (each slot now needs 6100 tokens). No more
    questions from the local LLM. Summaries appear between stretches in the After tab and the
    report's transcript.
  - **Finalize.** Claude writes everything with no digest needed: `summary`, `questions`
    (`QUESTION_TARGET`, at most 4, none is valid), `quotes`, `key_points` with `at`, `speakers`,
    `corrections`, from the transcript, profile, marks, notes and conversation. Old reports
    still display. Finalize waits for the pipeline to drain. Long requests get a scaled
    timeout, so a billed reply isn't cut off.
  - **Requests.** `ask` takes an optional highlighted passage; `/api/ask` takes `comment`, `t0`,
    `t1`. Removed `/api/question`, `/api/escalate`, `prep_question`, `tl question` and the
    "Ask Claude" button on items. The composer is in the During and After tabs.
  - **Removal.** New `src/removal.rs` and `/api/session/remove` (dry run by default), plus
    "Go to mm:ss" and a removal panel in the After tab.

## [0.17.3] — 2026-11-04
- Agent: mistral
- Conversation/turn: 8/4
- Changed: courses can now have a weekly schedule and an active flag.
  `Course` gained `schedule: Vec<ScheduleSlot>` (day-of-week + HH:MM start/end,
  repeatable) and `active` (default true; old preset files read back as active).
  `tl course <slug> --schedule "Mon 14:00-16:00, Wed 14:00-16:00"` sets it,
  `--activate`/`--deactivate` toggle the flag; `tl courses` shows both. When `tl
  live` gets neither `--course` nor `--prime`, it auto-assigns the active course
  whose slot contains now or starts within 30 min (`course::course_for_now`) and
  primes the lesson from it. The web UI gets a weekly calendar in the Courses tab
  (inactive courses hidden), Schedule…/Activate buttons per course, a
  `/api/course/now` pre-selection in the Before tab with an "auto-assigned —
  confirm or change" note, and `/api/live/start` auto-assigns too, reporting
  `course_auto` in the response. New endpoints: `/api/course/schedule`,
  `/api/course/active`. Unit tests added for schedule parsing/matching and
  `course_for_now` (not run here — no heavy builds while a session may own the GPU).

## [0.17.2] — 2026-11-04
- Agent: mistral
- Conversation/turn: 8/3
- Changed: `--prime <slug>` is now a real alias of `--course <slug>`: when the loaded
  prime carries a course (a slug-resolved preset, or a `tl prime --course` file) and
  `--course` was not given, `tl process`/`tl live` also set the lesson's course, so
  the session is grouped under the course and the digest/correction loop runs —
  matching what the web UI already did. An explicit `--course` still wins.

## [0.17.1] — 2026-11-04
- Agent: mistral
- Conversation/turn: 8/2
- Changed: `--prime` now also accepts a course slug, not just a file path: when the
  value is not an existing file and is a valid slug, `tl process`/`tl live` load the
  course preset from `<courses_dir>/<slug>.json` (the file name `tl courses` shows)
  via `Course::prime_for_lesson`, so the lesson joins the course. An existing file
  always wins over a slug; `--help` text updated for both subcommands.

## [0.17.0] — 2026-11-04
- Agent: mistral
- Conversation/turn: 8/1
- Changed: `tl live --help` now explains `--prime` (previously undocumented there):
  the priming file from `tl prime` seeds speaker names, language, recording rules
  shown before capture, and topic vocabulary for ASR correction.

## [0.16.0] — 2026-10-30
- Agent: mistral
- Conversation/turn: 7/1
- Changed: web UI After tab — while the session is still recording, the Finalize
  button now reads "Stop & finalize" (or "Stop & finalize without your notes" when
  the notes field is empty) so it is clear it also stops recording; the label
  updates with the live status. The busy text on that button is now "Compiling
  report…" (or "Stopping & compiling report…" while live) instead of
  "Reconciling…"/"Stopping…".

## [0.15.0] — 2026-10-30
- Agent: mistral
- Conversation/turn: 6/1
- Changed: added `TESTING.md` documenting the two test tiers, the golden rule
  (never run tests while a live session owns the GPU), and the quirks of the
  ignored e2e test `process_first_minute_without_llm` (mandatory `TL_MODELS_DIR`,
  optional `TL_TEST_AUDIO`, only ASR + diar models needed since `no_llm: true`,
  one-time downloads, ~1–2 min warm runtime, what it asserts); referenced it
  from the README "Tests" section.

## [0.14.4] — 2026-10-30
- Agent: mistral
- Conversation/turn: 5/7
- Changed: test fix — in `server::tests::sessions_and_courses_can_be_renamed` the
  assertion read `d["event"]["course"]`, but `/api/session` nests the stored priming at
  `meta.event` (`d["meta"]["event"]`); the code was right, the assertion path was wrong.

## [0.14.3] — 2026-10-30
- Agent: mistral
- Conversation/turn: 5/6
- Changed: compile fix — the `SessionMeta` initializer in `pipeline.rs` (new live
  session) was missing the `kept_unassigned` field added in 0.14.2; a fresh session is
  never kept-unassigned, so it is `false`. All other initializers use
  `..Default::default()`.

## [0.14.2] — 2026-10-30
- Agent: mistral
- Conversation/turn: 5/5
- Changed: the bottom list on the Courses page no longer holds every unassigned session.
  Only sessions explicitly moved there with "Keep unassigned" appear under "Kept
  unassigned"; sessions that were never assigned a course stay in the top list of the
  assign panel, as before. The distinction is a new `session.kept_unassigned` flag
  (schema v7 + migration), set by `POST /api/sessions/course` when `course` is null and
  cleared when the lesson joins a course (`Store::set_kept_unassigned`), exposed on
  each lesson in `/api/courses` and used by the Courses tab to split the two lists.

## [0.14.1] — 2026-10-30
- Agent: mistral
- Conversation/turn: 5/4
- Changed: clicking a session's title in the Courses tab now opens its summary in a
  pop-up overlay instead of switching to the After tab. While a session is live,
  `/api/status` polling keeps re-selecting the running session, so the After tab cannot
  show another session; the pop-up fetches `/api/session` on its own and leaves the
  selected session, the tab and the live feed untouched. The pop-up shows the final
  report (or the curated summary so far), marked moments, session stats, an
  "Export Markdown" link, "Open in After tab" (for when nothing is recording), and
  closes via the button, the backdrop or Escape.

## [0.14.0] — 2026-10-30
- Agent: mistral
- Conversation/turn: 6/2
- Changed: raised the LLM `max_tokens` default (output budget for digest/structured JSON
  calls) from 700 to 3000 in `src/config.rs` and `config.example.toml`, so long digest
  stretches no longer fail with "output truncated at max_tokens".

## [0.13.2] — 2026-10-30
- Agent: mistral
- Conversation/turn: 5/3
- Changed: from the Courses tab you can now open a session's summary (clicking the
  session's title opens it in the After tab) and rename things: each session row has a
  "Rename" button, each course panel a "Rename…" button (title and/or slug). New
  endpoints `/api/session/title` (new `Store::set_title`) and `/api/course/rename` (new
  `Course::rename`: a slug change moves the preset file and re-points the course's
  lessons via `Store::set_course`, which now also records the course into an empty
  `event_meta`). The Courses tab's intro explains the new actions.

## [0.13.1] — 2026-10-30
- Agent: mistral
- Conversation/turn: 5/2
- Changed: the Courses page now shows the weekday of each session's date ("Thu
  2026-10-30 14:38", computed in the timestamp's own timezone) in the course lesson
  lists and in the unassigned list — which day of the week it was is the best hint at
  which course a session might have belonged to. The assign action gained a third
  target, "Keep unassigned", and every session row (in courses and unassigned) is now
  tickable, so sessions can be moved out of a course too; the sessions without a course
  are shown in their own "Not in a course" list at the bottom of the page instead of
  inside the assign panel. No backend change: `POST /api/sessions/course` already
  accepted `course: null`.

## [0.13.0] — 2026-10-30
- Agent: mistral
- Conversation/turn: 5/1
- Changed: new "Courses" page in the web UI (tab between After and Search). It reviews
  the existing courses — each with its lessons, preset size, recording-rules verdict and
  pages — and lists the sessions that have no course yet (a recording always belongs to
  its session; a session without a course happens when there was no time to prepare one
  before listening). One or more of those sessions can be assigned to an existing course
  or to a newly opened one, and a lesson can be removed from its course again. New
  endpoints: `/api/course/create` (opens an empty preset via `Course::create`, extendable
  later by "Prepare course") and `/api/sessions/course` (sets or clears the `course` of a
  batch of sessions via the new `Store::set_course`, which also keeps the stored priming's
  `course` field in sync).

## [0.12.0] — 2026-10-30
- Agent: mistral
- Conversation/turn: 4/1
- Changed: the During feed and the After "Moments" list now have sub-tabs by item kind
  (All / Claims / Questions / Quotes / Hooks & takeaways, with counts); window "asks"
  and digest "questions" share the Questions tab, "takeaway"/"hook" pairs share Hooks &
  takeaways. The selection persists in localStorage; Moments now also includes
  hook/takeaway items so that tab is reachable after escalations.

## [0.11.0] — 2026-10-30
- Agent: mistral
- Conversation/turn: 3/1
- Changed: the Before tab is now "Prepare course" instead of "prepare session". The
  event URLs, the recording rules (code of conduct) and the vocabulary are per-course,
  not per-session: they are stored in the course preset (`data/courses/<slug>.json`,
  which now also keeps the pages, rules, abstract and shortlist) and shown in the
  Before tab, vocabulary included. "Start listening" now selects a course — the picker
  lists every prepared course, where the saved preparations used to appear — and takes
  only session data: an optional title, notes, and the speakers present (chosen from
  the course's speaker list, plus temporary per-session additions); the date stays
  automatic. New endpoints `/api/course-list`, `/api/course` and `/api/course/prepare`
  replace `/api/primes` and `/api/prime`; `/api/live/start` builds the lesson's priming
  from the course (`Course::prime_for_lesson`) and stores session notes at creation.

## [0.10.0] — 2026-10-28
- Agent: mistral
- Conversation/turn: 2/1
- Changed: rewrote the closing pass (`finalize`). It now goes directly to the cloud
  (the local LLM is only a last resort when the cloud is not an option), receives the
  full transcript plus the last curated summary, and writes the **organized talk** —
  the complete account of what was said, cleaned of filler words (eemh, uhm, false
  starts), structured with section headings, with speaker attribution and timestamps
  kept. It is not a summary: minimal loss of information. The report renders it as
  "The talk, organized". The local fallback keeps the old summary shape (its context
  is too small for the full transcript).

## [0.9.1] — 2026-10-28
- Agent: mistral
- Conversation/turn: 1/2
- Changed: fixed the `course` unit tests. `course_json_roundtrip` recorded a
  correction in memory but never saved the preset before loading it back, so it
  compared against the pre-correction file. The course tests also shared one temp
  directory while running in parallel and could see each other's files; each test
  now gets its own, which also removes an unused-variable warning.

## [0.9.0] — 2026-10-28
- Agent: mistral
- Conversation/turn: 1/1
- Changed: the data model is now course → lesson → recording (see "Storage and search"
  in `talk-listener-plan.md`). A course (`data/courses/<slug>.json`, `[storage]
  courses_dir`) is a high-level topic whose lessons share one offline preset: `tl prime
  --course <slug>` opens or extends it from the event pages, and `tl live --course
  <slug>` or `tl process --course <slug>` starts a new lesson that reuses the preset
  without re-priming (a prime file that names a course also attaches the lesson to it;
  the preset feeds the post-ASR vocabulary bias, the digest prompt's expected speakers
  and the language hint). The digest model can now return `corrections` (heard →
  intended, with confidence); grounded ones at ≥ 0.8 confidence are saved into the
  course preset, so future lessons in the same course transcribe them right. Lessons
  record their course (schema v6, `session.course`; older databases are migrated on
  open). Past data is browsable by course: `tl sessions` groups lessons under their
  course, the new `tl courses` lists the presets (words primed vs confirmed online),
  `/api/courses` serves the same grouping, the web UI's session picker is grouped by
  course, and the Markdown report names the course.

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
