# Testing

## Golden rule: never run heavy tests while the app is live

This machine usually runs the app itself, and live transcription owns the GPU.
Do **not** run `cargo test` (or any build/test binary) while a real session is
recording — they compete for the GPU and can disturb the live run. Read the
code instead; if a change genuinely needs a test run, ask the user and let them
decide when to run it.

## The two tiers

```sh
cargo test                                               # unit tests, no models needed
TL_MODELS_DIR=models cargo test --release -- --ignored   # end-to-end on real models + audio
```

### Unit tests (`cargo test`)

Plain `cargo test` runs the unit tests in `src/` (including a mock Claude API
and the web API in `server.rs`). They need **no downloaded models and no audio**
and are safe to run any time (subject to the golden rule above).

### End-to-end test (`tests/e2e_file.rs`, ignored by default)

`process_first_minute_without_llm` is marked
`#[ignore = "needs downloaded models and audio"]`, so it only runs with
`--ignored`. It pushes the first 60 s of a real recording through
`process_file` with `no_llm: true` and checks the resulting store and report.

Run just this test (from the repo root, app not recording):

```sh
TL_MODELS_DIR=models cargo test --release -- --ignored process_first_minute_without_llm
```

Drop the trailing name to run every ignored test.

## Quirks of the e2e test

- **`TL_MODELS_DIR` is mandatory and has no default** — the test panics with
  `set TL_MODELS_DIR` if it is unset. Point it at the repo's `models/` dir.
- **It does not need the LLM.** Because it runs with `no_llm: true`, only two
  model sets are used:
  - `$TL_MODELS_DIR/asr/` (parakeet encoder/decoder/tokenizer)
  - `$TL_MODELS_DIR/diar/nemotron3_diar_v3.onnx`

  The LLM (`models/llm/`), embeddings (`models/embed/`) and multilingual ASR
  (`models/asr-ml/`) are **not** required.
- **Audio is optional if eval data was fetched.** It defaults to
  `data/eval/ES2004a-10min.wav` (from `scripts/fetch-eval-data.sh`); override
  with `TL_TEST_AUDIO=<file>`.
- **All downloads are one-time.** `scripts/fetch-models.sh` and
  `scripts/fetch-eval-data.sh` skip files that already exist, so in a normal
  setup everything the test needs is already on disk — no re-download.
- **Expect roughly 1–2 minutes warm.** Model loading dominates; the pipeline
  itself benchmarks at RTF ≈ 0.32 for ASR+diar (see README), so 60 s of audio
  takes ~20 s of ASR wall time. A cold `cargo build --release` adds several
  minutes on top — use `--release` and let the build finish first.
- **It uses the GPU.** Obey the golden rule: run it only when no live session
  is recording.
- **What it asserts:** processed `audio_secs` within 60 ± 1.5 s, at least one
  segment and one window, all segments inside `[0, 61)` s, all windows left in
  `pending` status (LLM extraction is a separate `tl extract` step), and the
  report contains `## Transcript` plus the `run \`tl extract\` to complete`
  hint.
