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

## [0.2.0] — 2026-10-16
- Agent: mistral
- Conversation/turn: 1/1
- Changed: version is now shown by `tl --version` and in the web UI (page title and
  header badge), sourced from `Cargo.toml` via `talk_listener::VERSION`; established
  this changelog and the MINOR/PATCH conversation/turn convention (see `AGENTS.md`).

## [0.1.0] — 2026-10-01
- Agent: (initial development, pre-convention)
- Changed: initial codebase.
