# Agent instructions

## Testing: do not run heavy tests

This machine is usually running the program itself (live transcription owns the GPU).
Never run `cargo test` or other heavy builds/verification — they compete with a real
session. There is a single user who runs the app daily and will hit any bug soon
enough. Read the code instead; if a change genuinely needs a test run, say so and let
the user decide when to run it.

## Versioning (mandatory)

Before finishing any conversation or turn that changes this repository, bump and record
the version. Full convention and per-version log: see `CHANGELOG.md`.

- The version string lives in `Cargo.toml` (`version = "MAJOR.MINOR.PATCH"`) and flows
  automatically to `tl --version` and the web UI header — do not hardcode it elsewhere.
- **MINOR** (second component): +1 at the start of each agent conversation (mistral,
  claude, cursor); PATCH resets to 0 at the same time.
- **PATCH** (third component): +1 on every turn of the conversation that changes
  anything. A turn with no changes does not bump.
- Record every bump in `CHANGELOG.md` (newest first) with agent name, date,
  conversation/turn, and what changed.
- Never change MAJOR unless intentionally making a breaking change.

# Allowed syntax

Please avoid if possible heredoc editing, piping, background exectution, environment assignments, variable expansion.
The user will have to manually confirm any command contianing such sintax.
