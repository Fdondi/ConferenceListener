# Talk Listener

Local-first listener for talks, panels and round tables. See [`talk-listener-plan.md`](talk-listener-plan.md) for the full design.

**Status:** milestones M0–M6 are implemented, all in Rust.

| Milestone | What you get |
|---|---|
| M0 Feasibility | `tl bench rtf / diar / contention / lid`, `tl eval wer` |
| M1 File mode | `tl process`: transcript, curated digests, Markdown report |
| M2 Profile and relevance | `tl profile …`, "For me" ranking, `tl relevance`, `tl eval relevance` |
| M3 Live mode | `tl live` (microphone) and the local web UI (`tl serve`) |
| M4 Priming | `tl prime`: event pages → speakers, recording rules, who-to-talk-to shortlist |
| M5 Claude on request | Opus at Finalize and when you highlight or comment; budget and call log |
| M7 Curated sessions | ~10-min digests replace per-window spam; manual notes + `tl finalize` reconcile the final report |
| M6 Multilingual and polish | language routing and ID, overlap flags, cross-session search, speaker-map editing in the UI |

```
audio file ─ffmpeg─┐                       ┌─ en: Nemotron-3 diarization + multitalker Parakeet (per-speaker streams)
microphone ─pw-record┴→ 16 kHz PCM → router ┤
                                            └─ other: Nemotron 3.5 multilingual ASR + Nemotron-3 diarization, merged by time
  → speaker-attributed segments → SQLite (FTS5) → windows
  → highlight a passage and/or comment → Claude answers (`tl ask` / the UI)
  → Finalize → Claude reads everything and writes the report and the questions worth asking
  → Markdown report + web UI on localhost

  only when Claude is forbidden or unreachable, every ~10 minutes:
  → Qwen3-4B on llama-server (Vulkan iGPU), from the last summary + the new stretch: update
    the summary, keep at most 2 quotes and 2 claims (0 is a good answer)
  → relevance: Qwen3-Embedding similarity to my profile, then Qwen3-4B theme scores
  → Finalize writes the report locally, from the summaries, moments and your notes
```

Audio never leaves the machine and is not stored unless you ask (`--keep-audio`). Transcription is always local. Claude only receives text, and only when you ask for it: pressing Finalize, sending a highlight or comment, or the explicit Claude options for priming, the profile, `tl escalate` and `tl debrief`. Nothing is sent automatically during a talk. Every call and its cost is logged.

**Who does the work** is decided per call:
- **Claude allowed and reachable:** only transcription runs. The local LLM and the embedding server stay off, so there is no running summary or relevance scoring, and speakers stay unnamed until you rename them or Finalize names them.
- **Otherwise:** the local LLM starts, digests every ~10 minutes and writes the report at Finalize. If the network returns, digests stop and Finalize uses Claude. A report written locally is replaced by pressing Finalize again later.

Reachable means `GET /v1/models` really succeeded in the last 30 seconds, so a captive portal or a bad key counts as unreachable.

**Offline lessons.** A course can be marked offline (Courses tab, or `tl course <slug> --offline`), and so can one lesson (Before and After tabs, or `--no-cloud`). A lesson that isn't allowed never reaches Claude; the check sits on the path all session calls share. To use Claude for one lesson of an offline course, tick the explicit "allow" in the Before tab, use the After tab's button, or pass `--allow-cloud`. Moving a lesson between courses takes effect at once. `--no-cloud` on `tl finalize` and `tl ask` applies to that one command. A lesson whose course file is missing or unreadable doesn't go to Claude either, until you allow it.

## Setup

Requirements: Rust ≥ 1.88 (edition 2024, let-chains), `ffmpeg`/`ffprobe`, a Vulkan driver for the LLM, and for live mode one of `pw-record` (PipeWire), `parec`, `arecord` or ffmpeg with PulseAudio. `pdftotext` (poppler) is needed only to add PDFs to your profile.

```sh
scripts/fetch-models.sh      # ~5 GB into the global models dir: multitalker ASR, diarizer, Qwen3-4B, Qwen3-Embedding-0.6B, Nemotron 3.5 multilingual
scripts/setup-llama.sh       # prebuilt llama.cpp (Vulkan) into the global llama root
scripts/fetch-eval-data.sh   # optional: AMI ES2004a meeting + reference RTTM for benchmarks
cargo build --release        # first build downloads ONNX Runtime
scripts/start-servers.sh     # optional: LLM on :8080 (iGPU), embeddings on :8081 (CPU); `stop` / `status` too
```

Skip optional downloads with `SKIP_EMBED=1` (no relevance scoring) or `SKIP_ML=1` (English only).

`tl` starts those two servers when a command needs them and they are not already listening. If `tl` started them, it stops them after a successful finalize (`tl finalize` or the UI's Finalize button), and also after 30 minutes with no LLM or embedding request. Servers you started with `scripts/start-servers.sh` keep running until you stop them.

The LLM's context and KV cache type are set by `ctx_size`, `parallel` and `kv_cache` under `[llm]`. The two selectors next to "Local LLM" in the web UI header change them while `tl` runs; the choice is saved in `data/llm-server.json`. A server `tl` started restarts with the new settings once no request is running on it, which takes a few seconds and loses its prompt caches. A digest in progress is never cut off. `kv_cache = "q8_0"` halves the KV memory with negligible quality loss, which matters on the 680M: its "VRAM" is a 4 GB slice of system RAM, and it spills into shared RAM beyond that. Each slot needs at least 6100 tokens. For a server started by the script, set `LLM_CTX`, `LLM_PARALLEL` and `LLM_KV` instead.

### Installing `tl`

`cargo build` leaves the binary at `target/release/tl`. To put `tl` on your PATH:

```sh
cargo install --path .       # copies it to ~/.cargo/bin/tl; re-run after code changes
```

The binary is self-contained (ONNX Runtime is linked in), and all state lives in global locations, so `tl` works from any directory:

| What | Where |
|---|---|
| data: sessions, courses, profile, primes, logs, cloud log | `~/.local/share/talk-listener` (`$XDG_DATA_HOME/talk-listener`, or `$TL_DATA_DIR` to override) |
| models | `~/.local/share/talk-listener/models` (`$TL_MODELS_DIR` to override; `scripts/fetch-models.sh` downloads there) |
| config and `.env` | `./config.toml` / `./.env` when present, else `~/.config/talk-listener/config.toml` / `.env` |
| llama-server binary | `$TL_LLAMA_BIN`, next to the `tl` binary, `~/.local/share/talk-listener/llama` (`$TL_LLAMA_DIR`; where `scripts/setup-llama.sh` installs it), a repo checkout's `tools/llama`, or on `PATH` |

The `data/` paths in this README mean the data dir above — e.g. `data/sessions/<id>.sqlite` is `~/.local/share/talk-listener/sessions/<id>.sqlite`. File arguments still resolve relative to your working directory, so give absolute paths for recordings (e.g. `tl process ~/Downloads/talk.mp4`).

To change any setting, copy `config.example.toml` to `./config.toml` or `~/.config/talk-listener/config.toml`. Global flags `--threads`, `--max-speakers`, `--latency` and `--llm-url` override the file.

For Claude, set `ANTHROPIC_API_KEY` (or `ANTHROPIC_AUTH_TOKEN`, or log in with `ant auth login`); a `.env` file in the working directory or in `~/.config/talk-listener` is read at start. Without credentials everything still works on the local LLM, but there are no hooks or debriefs. `[cloud] enabled = false` guarantees that no call is ever made.

The model picker in the web UI header chooses **Claude Haiku 5.5, Sonnet 5.5 or Opus 5.5** and the effort (`low` … `max`), or **Local model** (no Claude calls at all, including at Finalize). The choice is saved in `data/cloud-choice.json`, applies from the next call (also inside a running session, and to the CLI), and overrides `[cloud] model` / `effort`. Next to it the header shows what Claude cost for the open talk and since `tl` started. When Claude is chosen but a call fails (offline, DNS, timeout, no credit), Finalize and your requests fall back on the local LLM and say so. Each lesson has a budget, `session_budget_usd` ($2 by default); a Finalize costs about $0.20–0.40.

## Usage

### 1. Describe yourself (once, then occasionally)

Tell it what matters to you. The quickest way is the interview: a few questions about your interests, what you can offer, your current goals and open problems. Each answer becomes a theme; the local LLM writes a fuller description of each to help matching. The web UI has the same questions in its **Profile** tab, and opens there until a profile exists. `tl process` and `tl live` warn when there is none, since nothing is matched to you without it.

```sh
tl profile interview                                  # answer in the terminal; shows the result and asks before saving
tl profile add ~/cv.pdf ~/notes/ ~/src/*/README.md   # and/or: chunk + embed your documents (local)
tl profile distill                                    # propose themes with the local LLM, show the diff, ask to save
tl profile distill --cloud                            # same with Claude (sends the corpus text)
tl profile init                                       # or start from a template and edit data/profile/profile.toml
tl profile list | show
```

The profile has a short summary plus 10–20 themes. Each theme has a kind (`interest`, `capability`, `goal` or `problem`) and a weight; set the weight to 0 to switch a theme off. The profile is the fixed prompt prefix for relevance scoring and for Claude, so it stays small and readable. Edit it freely: the themes are keyed by id.

### 2. Before the talk (online)

```sh
tl prime --url https://conf.example/sessions/inference-panel --rules-url https://conf.example/code-of-conduct \
         --speaker "Ada Lovelace, Analytical Engines" [--lang it] [--cloud] [--hooks] [--course probabilistic-ai]
```

This writes `data/primes/<title>.json` with the abstract, speakers and the recording rules. The rules are the model's reading **plus the verbatim sentences from the pages**. The verdict is forced to "unclear" when the pages say nothing, and an organiser's video is not treated as permission for you to record. Fields the pages don't support (affiliations, dates) are dropped rather than guessed.

Priming also picks up to 100 vocabulary words: topical words from the pages that the transcription model has to assemble from many SentencePiece pieces — the jargon, names and acronyms it is likely to mishear. During the session the pipeline corrects near misses toward them (a heard word is only rewritten when the model would have to compose *it* from many pieces too, so common words stay untouched) and counts, per topic tag (`--tag`, default the title's slug), which primed words actually occurred, in `data/primes/vocab-tally.json`. Later primes for the same tag rank words that already proved their worth higher.

With a profile, priming also builds a "worth talking to" shortlist from speaker bios. `--hooks` asks Claude for a reason and an opening line per speaker.

**Courses.** The data model is course → lesson → recording: a *course* is a high-level topic whose *lessons* (one database each) share an offline preset, and a *lesson* groups its *recordings* (capture runs). `tl prime --course <slug>` opens or extends the course's preset in `data/courses/<slug>.json` (vocabulary, expected speakers, languages); the next lesson on the same topic starts with `tl live --course <slug>` and reuses it — no pages to re-fetch. The loop closes online: when the digest model is confident that a word was mistranscribed, the correction is saved into the preset, so future lessons in the course transcribe it right.

### 3. During the talk

```sh
tl live --prime data/primes/inference-panel.json      # web UI at http://127.0.0.1:7878, Ctrl-C to stop
tl live --course probabilistic-ai                     # a lesson in a course: reuses its shared preset
tl live --no-ui --title "Hallway chat" --lang auto     # terminal only, prints the transcript
tl serve                                              # UI only: prepare, start and stop sessions from the browser
```

Before capture starts, the rules are shown and you must confirm unless recording is explicitly allowed (`--yes` skips the prompt). The UI has these tabs:
- **Before:** prepare a session and read the rules, then start listening.
- **Profile:** the interview questions and your themes, editable (title, description, kind, weight).
- **During:** the live transcript (speaker-coloured) and a box to send a request: highlight a passage and/or write a comment, and Claude answers from the whole transcript so far. A highlight with no comment drafts up to 2 questions, or says none is worth asking. Speaker chips are click-to-rename, and **Mark this moment** saves a note. When the local LLM is doing the work, this tab also has the curated summary with a countdown to the next digest and a **Digest now** button, plus quotes and claims as each digest closes.
- **After:** a notes field for your manual notes and the **Finalize** button, which names who will write the report and why it isn't Claude when it isn't. The report opens with a short summary and up to 4 questions worth asking, with the organized talk folded under them. **Ask about this talk** works as in the During tab, before or after Finalize, citing `[mm:ss]` moments that jump into the transcript. **Finalize conversation** updates the report with what came up. Then the "For me" ranking, moments, marks, the full transcript with local summaries between its stretches, **Go to** a time, **Remove part of this transcript** and a Markdown export. A **Search** tab covers all sessions.

Mark items **Useful**, **Not for me** or **I used this** to build the relevance evaluation set.

### 4. Recordings and after the talk

```sh
tl process talk.mp4 --title "Panel: inference at scale" [--prime …] [--lang auto] [--no-cloud]
tl process talk.wav --no-llm                               # transcript only; LLM later:
tl extract    data/sessions/<id>.sqlite                    # (re)runs pending/failed local digests (+ relevance)
tl relevance  data/sessions/<id>.sqlite                    # re-score against the current profile
tl escalate   data/sessions/<id>.sqlite <item id>          # Claude takeaway (+ hook) for one item
tl finalize   data/sessions/<id>.sqlite --notes "…"        # the final report, from everything the session has
tl ask        data/sessions/<id>.sqlite what is paged attention   # ask about a talk; finalize folds the answers in
tl debrief    data/sessions/<id>.sqlite                    # ranked takeaways, who to talk to, follow-ups
tl cloud-log  data/sessions/<id>.sqlite [--full]           # what was sent to Claude, what it cost, how long it took
tl search     data/sessions/<id>.sqlite speculative decoding
tl search     all speculative decoding                     # every session
tl sessions                                                # lessons grouped by course, with their recordings
tl courses                                                 # the course presets and their lessons
tl speaker    data/sessions/<id>.sqlite 2 "Ada Lovelace"   # manual slot → name (wins over intros)
tl report     data/sessions/<id>.sqlite -o -               # re-render the report
tl eval relevance data/sessions/<id>.sqlite -k 10           # precision@10 of "for me" against your labels
```

The report contains:
- **Final** (once `tl finalize` or the UI's Finalize has run): the summary, the questions worth asking, then key points, what needed explaining, quotes and follow-ups.
- **Summary:** the curated running summary (local digests, before finalization).
- **For me:** items ranked by relevance to your profile, with the reason and the verbatim evidence (local digests only).
- **Moments:** the quotes and claims the digests kept, in order.
- **Speakers**, **Notes** (Claude takeaways and hooks), **Marked moments**, **My notes** (as pasted), **Questions and comments** (with the answers).
- **Transcript:** the full speaker-attributed text, with local summaries between its stretches.

In local digests, quotes and evidence are copied from stored segments; the model only points at segment ids. Hooks follow the plan's template: "*Speaker* said *A* at mm:ss; your *B* addresses it because *C*."

`tl process` starts the model servers only when the local LLM is needed. If they cannot be started, the session is transcribed and its windows stay pending until `tl extract`. Without the embedding server or a profile, relevance is skipped.

### Removing part of a transcript

The After tab's **Remove part of this transcript** takes a range (filled from your highlight; an empty end means the end of the lesson), previews the counts and asks before deleting. It refuses while that lesson is recording.

| Data | What happens |
|---|---|
| Segments | Every segment overlapping the range goes |
| Summaries, claims, quotes | Everything from the first affected summary onward, since a running summary carries text forward. The last clean summary stays |
| Report, debrief, questions and answers | All deleted, since any of them may quote the text. The Markdown report is re-rendered |
| Marks, speakers | Marks in the range, and speakers with no segments left |
| Stored Claude calls | Request and response blanked; tokens and cost stay, so spend stays right |
| `data/cloud-log.jsonl` | Every line of this lesson's Claude calls goes, including the parts that weren't removed. Costs stay in the session |
| Retained audio | The whole file |
| Search index and file | Rebuilt, vacuumed, WAL truncated |

Not reached: text already sent to Anthropic (the preview counts the calls that held it), your manual notes, words saved to a course's vocabulary, and old copies in filesystem snapshots or backups.

## M0 benchmarks

```sh
tl bench rtf        data/eval/ES2004a-10min.wav
tl bench diar       data/eval/ES2004a-10min.wav --ref data/eval/ES2004a.rttm [--profile offline|low|very-low|ultra] \
                    [--onset .3 --offset .2 --min-off 1 --pad .15 --median 11]
tl bench contention data/eval/ES2004a-10min.wav --max-secs 300    # needs llama-server
tl bench lid        talk.mp3 [--secs 20]                          # language ID
tl eval wer --ref ref.txt --hyp hyp.txt
```

### Results (Ryzen 7 7735HS, Radeon 680M, 2026-10-01)

AMI ES2004a, Mix-Headset recording, 4 speakers.

| Measurement | Result |
|---|---|
| Multitalker ASR + diarization, 10 min | **RTF 0.32** (3.1× real time), 1.5 GB peak RSS, stable over time |
| ASR threads 4 / 6 / 8 | RTF 0.34 / 0.32 / 0.32: memory-bound, extra threads don't help |
| Diarization only (Nemotron-3, offline profile) | RTF 0.03 |
| DER, default binarization (onset 0.5, no padding) | 31.6% (miss 30.9%, FA 0.5%, confusion 0.2%) |
| DER, `--onset .3 --offset .2 --min-off 1 --pad .15 --median 11` | **12.4%** (miss 8.2%, FA 3.4%, confusion 0.8%) |
| LLM alone (Qwen3-4B Q4_K_M, Vulkan) | 22 tok/s generation, ~250 tok/s prompt |
| **ASR while the LLM generates nonstop** | **RTF 0.57 (+94%)**, LLM 19 tok/s (−12%) → M0 exit criterion (< 0.7) **PASS** |
| Real pipeline, 10 min (LLM runs once per window) | ASR RTF 0.44; 9/9 windows extracted; ~360-token system prefix reused from KV cache |

Takeaways:
- **The plan's main risk is real.** Memory-bandwidth contention nearly doubles ASR time when the iGPU is decoding. File mode doesn't care. Live mode (M3) still has headroom, but the LLM should stay low-duty (one call per window, short outputs), as the plan says.
- **Open question 1 is answered by the library.** parakeet-rs drives the multitalker ASR with Nemotron-3 (8 slots), and its Sortformer loader rejects v2/v2.1 exports, so Candidate A isn't an option with this stack.
- **Diarizer misses come from binarization, not speaker confusion.** Confusion stays under 1%. The low-threshold, gap-filling settings above are a good starting point when DER matters. The multitalker ASR consumes raw diarizer probabilities, so these settings don't affect transcription.

### Later measurements (2026-10-03)

| Measurement | Result |
|---|---|
| Multilingual path (Nemotron 3.5 int8 + diarizer), Italian audiobook, 3 min | RTF 0.66, language ID 100% `it` in 6.7 s |
| Language ID, German audiobook / English AMI | `de` 100% / `en` (the model tags no English: see notes) |
| Multilingual path on 3 min of 4-speaker AMI | 4 slots, talk-time split close to the multitalker path's |
| Live mode, 150 s played into a virtual sink | ~0.7 s behind the source; items a few seconds after each digest closes |
| Relevance on AMI (synthetic designer profile) | usability/design claims scored 0.9, off-topic items ≤ 0.3 |

The multilingual path is about twice as slow as the English one (RTF 0.66 vs 0.32), and LLM contention nearly doubled ASR time in M0. Live non-English sessions may therefore run close to real time while the LLM is busy. Watch the lag shown in the UI; `--threads` and a lighter LLM duty are the levers.

## Design notes and deviations from the plan

- **Spans are segment-id ranges** (`segs: [first, last]`), not seconds. A 4B model points at `#ids` far more reliably than at timestamps. Timestamps are derived from the ranges, so quotes are still pointers into the transcript.
- **The digest schema is enforced by llama-server's grammar.** Keys are ordered with the summary first, and every string has a `maxLength`. Without those caps the 4B model sometimes ran on until `max_tokens`. A digest that fails twice leaves its windows pending, and `tl extract` retries them.
- **Digested every ~10 minutes, not per window.** Per-window extraction produced a stream of low-value claims and quotes. The digest instead hands the model the previous curated summary plus the new stretch, and asks for at most two of each — silence is the common case. It writes no questions: judging what is worth the room's time is the part a 4B model can't do, so questions come from Claude.
- **Relevance has two stages.**
  - Claims, asks, quotes and questions are embedded and compared with the themes. A digest's top 5 items with similarity ≥ 0.35 go to the local LLM, which scores them per theme with the profile as a fixed prefix (kept in llama-server's cache; `-np 2` gives digests and relevance a slot each).
  - `for_me` = max(score × weight). An ask that matches a `capability` theme is flagged; that, or `for_me` ≥ 0.7, pins the item as a hit.
  - Items keep their embedding similarities (`sim`) and their matched corpus chunks (`chunks`) in `relevance_json`.
- **No sqlite-vec.** A profile corpus is a few hundred chunks, so a brute-force cosine over vectors held in memory is instant. That avoids a native extension.
- **One SQLite file per session, no global index.** Cross-session search opens each session file. This is simple and never out of sync; revisit if you collect thousands of sessions.
- **Claude calls** go over raw HTTP; there is no official Rust SDK.
  - The model is `claude-opus-5-5` at effort `medium` by default (adaptive thinking is always on), or what the header picker chose; structured outputs (`output_config.format`) everywhere but follow-up answers (plain text), and `fallbacks: "default"` for safety declines (not on Haiku 5.5, which has no server-side fallback).
  - Prices follow the model: Haiku 5.5 is $0.10 / $0.50 per MTok up to a 100K-token prompt and 5× above; Sonnet 5.5 $2 / $10; Opus 5.5 $4 / $20.
  - Follow-up questions put the whole transcript in the cached system block, so each question after the first reads it at the cache price. The final pass and the questions are session calls (budget-checked, in `cloud_call`).
  - The system block (instructions + profile) carries `cache_control`, so repeated calls in a session read it from the cache. Task instructions go in the user turn so the prefix stays identical.
  - Each call is checked against `session_budget_usd` using an estimate (full-price input + 30% of `max_tokens` as output), and logged in the session's `cloud_call` table and in `data/cloud-log.jsonl`. Priming and distillation calls have no session, so they go only to the JSONL log.
- **Speaker naming:**
  - Introductions picked up by the local LLM are fuzzy-matched against primed names. A match gets the agenda's spelling and confidence 0.75, above a bare intro's 0.6. A talk with one expected speaker names the slot with more than 60% of the talk time at the end of the session.
  - Manual names always win.
- **Multilingual path (M6).** Nemotron 3.5 is a single stream with no speaker conditioning, so overlap can't be separated. Words are held until the streaming diarizer (low-latency profile, about 1 s) covers them. Each word then takes the slot most active during it and is flagged `overlap` when a second slot is substantially active.
- **Language ID findings.**
  - The model's inline language tags give the language. In `auto` mode the 3.5 export tags Italian and German but emits **no tag for English**, so plenty of decoded text with no tag is taken as English.
  - The tokenizer sometimes emits the word boundary `▁` as a piece of its own; it must start the next word.
- **Live capture uses a recorder subprocess** (`pw-record --raw`, `parec --raw`, `arecord`, or ffmpeg/pulse) instead of cpal, so the build needs no ALSA headers.
  - A reader thread drains it continuously. If the ASR falls behind, audio queues in memory instead of being dropped; the lag is shown in the UI and logged.
  - There is no VAD-based silence skipping: it would shift the streaming models' timeline. Silence costs CPU but does not break anything.
- **The web UI** is a single file embedded in the binary (no CDN, so it works offline at a venue) and is served on localhost only. POSTs require an `X-TL` header and a local `Host`, so other web pages can't drive it.
- **Priming with the local 4B model is approximate.** On the test page it invented an affiliation and a "Chatham House rule". Grounding against the page text removes such fields, and the rules verdict needs a verbatim excerpt behind it. `--cloud` reads long pages better.
- **Segmenter details:**
  - The streaming ASR returns per-chunk word deltas.
  - Word pieces and punctuation can arrive about 2 s after their word. They are glued onto the speaker's pending words, and a quiet speaker's pending words are flushed after 3 s.
  - `tl bench rtf` checks that the segments reproduce the model's own per-slot transcript.
  - parakeet-rs drops immediate word repeats ("I'm I'm") from its word list, and segments inherit that.
- **parakeet-rs 0.3.8 caveat:** `Sortformer::feed()` fails with the offline profile ("non-contiguous layout"). The DER bench uses `diarize()`; the multilingual path streams with the low-latency profile, which works.
- **Build caveat:** ort and reqwest both use rustls, so the build doesn't need `openssl-devel`.

## Layout

```
src/audio/          AudioSource trait; FileSource (ffmpeg), MicSource (recorder subprocess), WAV writer,
                    PrefixedSource (read-ahead for language ID)
src/asr/            SpeechEngine trait; multitalker Transcriber (en); multilingual.rs (Nemotron 3.5 + diarizer
                    merge, language ID); SegmentBuilder
src/store/          SQLite schema (session, speaker, segment, window, digest, item, mark, label, manual_notes,
                    final_report, qa, cloud_call, debrief, FTS5)
src/window.rs       60–120 s window builder (transcript chunking; digests span several windows)
src/llm/            llama-server client (JsonModel trait); digest prompt + JSON schema
src/items.rs        digests → validated items, verbatim quotes, speaker-intro proposals
src/finalize.rs     the final pass: Claude reads everything, or the local LLM writes from its summaries
src/ask.rs          requests about a talk: highlight and/or comment (whole transcript on Claude, matching lines locally)
src/removal.rs      remove part of a transcript, with everything derived from it
src/embed.rs        embedding client (llama-server --embedding)
src/profile.rs      profile.toml, corpus (chunks + embeddings), distillation
src/relevance.rs    embedding prefilter + LLM theme scoring, precision@k
src/cloud.rs        Claude Messages API client: who may use Claude (policy, reachability, route), model choice,
                    caching, structured output, cost, budget, call log, local fallback
src/escalate.rs     takeaways, hooks, debrief (explicit CLI commands)
src/prime.rs        event pages → speakers, recording rules (verbatim), shortlist
src/course.rs       course presets (data/courses/<slug>.json): shared vocabulary, speakers, languages, corrections
src/pipeline.rs     session runner for files and the microphone; Analyzer (local digest → relevance)
src/server.rs       local web UI + JSON API; src/ui/index.html
src/search.rs       session listing and cross-session search
src/report.rs       Markdown report
src/bench/          RTF, DER (+RTTM), WER, ASR/LLM contention
```

## Tests

```sh
cargo test                                               # unit tests (incl. a mock Claude API and the web API), no models needed
TL_MODELS_DIR=models cargo test --release -- --ignored   # end to end on the first 60 s of real audio
```

See [TESTING.md](TESTING.md) for the quirks of the ignored e2e test (required env
vars, which models it actually needs, expected runtime) and for the rule about
never running tests while a live session owns the GPU.

## Model licences

- Diarizer: Nemotron-3 Diarization ONNX, OpenMDW-1.1 (see `models/diar/LICENSE`).
- ASR: multitalker-parakeet. The plan lists the NVIDIA Open Model License; verify on the model card.
- Multilingual ASR: Nemotron 3.5 streaming int8 export, OpenMDW-1.1 per its model card; verify.
- LLM: Qwen3, Apache-2.0. Embeddings: Qwen3-Embedding-0.6B, Apache-2.0.

Re-check all of them before any product use, as the plan says.
