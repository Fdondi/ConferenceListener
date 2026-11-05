# Making Finalize faster: findings so far

Written by Claude (Opus 5.5) on 2026-11-05, to pick up later. "I" below means that session.

Nothing here is built unless it says so. The only related code is v0.18.2, which records how long each Claude call takes.

## Where this stands

**The goal.** Claude calls should take under 60 s about 99% of the time. The long timeout stays, but only as a limit. For Finalize it is about 1000 s (`max(timeout_secs, max_tokens / 64)` in `src/cloud.rs`).

**The finding.** A full Finalize can't fit in 60 s as one call. Opus rewrites the whole transcript as the organized talk, and that is 87-91% of its visible answer.

**The best option so far.** Sonnet cleans the transcript in 10-minute stretches, and Opus stops writing the talk. Opus still reads the raw transcript and writes the questions, summary and key points. Finalize should get about twice as fast or better, at about today's cost: an estimated $0.37 against $0.38 measured on one lecture.

**What isn't known yet:**
- How Sonnet's text compares with a real Opus talk on the same passage.
- How fast calls really are. No call had been timed before v0.18.2, and v0.18.2 has never run.
- Whether Opus's new question prompt is any good. The trial failed twice for lack of credit, $0 spent.

## Decisions still needed

1. **Is Sonnet's text good enough to replace Opus's talk?** Check this first. Run one Sonnet agent on a 10-minute stretch of `20261104-111236` using the brief in the appendix, then read the same passage in Opus's talk. That lecture has an Opus talk and isn't held out. Read a sample as well: `stretches/20261016-111933.sonnet-half.txt`, in the folder listed under Files.
2. **When should cleaning run?**
   - **At Finalize, all stretches in parallel (my recommendation).** Nothing leaves until you press, so a private stretch can still be removed first.
   - **Live, as one conversation every 4 minutes.** You can read cleaned text during the lecture, about 4 minutes behind. But anything said reaches Anthropic within about 4 minutes, it costs about $0.23 more per lecture with Opus, and it would need a quick way to pause sending.
3. **Escalate by paragraph?** I recommend not yet. See Escalation below.

## To finish, in order

1. Build v0.18.x and run `cargo test` when no session is live. It has never been compiled, so expect errors.
2. Top up the Anthropic account. It had no credit on 2026-11-05.
3. Mark past private sessions offline before pressing Finalize or asking on them (see Rules to keep).
4. Run one real Finalize on a normal lecture and read `tl cloud-log`. That gives the first real duration and output speed, which every 60-second figure here depends on.
5. Make decisions 1 and 2.
6. Build it (sketch below).
7. Rerun the question trial. If Opus stops writing the talk, change the trial's prompt to match first.

## Sketch of the build

A starting point from reading the code. Check each part when starting.

- **`src/finalize.rs`:** take `organized` out of Opus's schema and prompt. Keep storing `organized` in the final report, stitched from the stretches, so `src/report.rs` and the UI need no change.
- **New cleaning pass:** one call per stretch, using the existing 10-minute windows, in parallel. `session_exchange` takes a `&Store`, so the calls probably have to run in threads and log back on one thread.
- **Budget:** the check in `session_exchange` is per call. A parallel pass should check the whole pass before it starts.
- **Failures:** a stretch that fails keeps its raw text, and a failed cleaning shouldn't lose Opus's result, or the reverse.
- **Who may run:** `cloud::route` as now. Offline lessons keep the local flow, which already writes no talk.
- **Prompt:** start from the appendix. Add the course vocabulary (`Course::words`) and speaker names, which might fix names like "mega john". That is untested.
- **Model setting:** the header picker chooses Opus's model, so cleaning needs its own setting.

## Why Finalize is slow

Measured from past `cloud_call` rows: full-lecture Opus calls, using the prompt from before v0.18. Thinking and the talk's share are estimates, taking 3.5 characters per token for the visible answer.

| Lecture | Raw words | Talk words | Talk / raw | Output tokens | Thinking | Talk's share of visible answer | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| `20261030-102054` | 11,490 | 4,956 | 43% | 14,081 | about 4,280 | 91% | $0.380 |
| `20261030-144351` | 4,154 | 3,207 | 77% | 7,556 | about 1,451 | 87% | $0.195 |
| `20261104-101812` | 6,944 | 3,418 | 49% | 9,275 | about 2,366 | 88% | $0.249 |
| `20261104-111236` | 5,837 | 4,117 | 71% | 12,896 | about 4,696 | 90% | $0.314 |
| **All four** | **28,425** | **15,698** | **55%** | | | | |

- **One call:** fitting 60 s needs a sustained 126-235 output tokens per second. I doubt Opus can hold that, but real speed is unknown.
- **Without the talk:** the same calls come to 2,245-5,516 tokens. With the fields v0.18 added, I estimate 3,000-6,500, so 60 s needs 50-108 tokens per second. That may still need lower effort.
- **Effort alone isn't enough:** thinking is only about 19-36% of output.
- **Shortening the input alone doesn't help:** time goes mostly on what Opus writes. Its talk is already 55% of the raw words, about the length of Sonnet's cleaned text, so fed that text it would write about as much. This is reasoning, not a timing.
- **Earlier requests should already fit:** the closest past calls, the automatic ones, produced 141-887 tokens.

## The clean-up test

**Method.** One 10-minute stretch from each of four `dev` lectures, always starting 40% of the way through so nothing was picked by hand. I read each stretch before sending it. One agent per stretch, so each saw only its own 10 minutes. Same brief for both models (see the appendix), asking for two versions. Agents reported `claude-haiku-5-5` and `claude-sonnet-5-5`.

| Stretch | Raw words | Haiku, empty words only | Haiku, aiming for 50% | Sonnet, empty words only | Sonnet, aiming for 50% |
|---|---:|---:|---:|---:|---:|
| LSAIE week 5, `20261014-105211` | 1,700 | 85% | 51% | 83% | 59% |
| RTAI, `20261014-142644` | 1,458 | 90% | 62% | 86% | 47% |
| PAI, board derivation, `20261016-111933` | 800 | 96% | 66% | 79% | 41% |
| LSAIE later, `20261028-101756` | 1,600 | 91% | 58% | 80% | 58% |
| **Total** | **5,558** | **90%** | **58%** | **82%** | **53%** |

**Can it drop 50% without losing meaning?** Sonnet roughly can, at 53% overall. Haiku manages about 60%, and its one stretch near 50% lost meaning. No number was really lost by either model; the few differences are numbers reformatted or written as words.

**Where Sonnet beat Haiku:**

| What was said or heard | Haiku | Sonnet |
|---|---|---|
| "nulling part of your Tanora architecture" | kept as heard, and cut "the part with the nonlinearity", the only clear clue | "nonlinear part of your transformer architecture" |
| "max over cube" | "arg max over theta" (wrong, also in its light version) | "argmax over q" (right) |
| "page tool" | kept as heard | "Bayes rule" |
| "extra open prediction" | "extra forward pass" (wrong) | "next token prediction" |
| "at most and tokens" | "[unclear]" | "at most n tokens" |
| "not based to a greater extent" | kept as heard | "not on gradients" |
| lecturer corrects themselves on softmax | lost, so its text says both | kept |
| timestamps | up to about 70 s off in the short versions | right where I checked |

**Where Sonnet slipped:**
- **A wrong formula step:** "x minus xi greater than or equal to 0" in RTAI, which the lecturer didn't say.
- **Hidden guesses:** in PAI it rebuilt the derivation from what it knows, adding terms that aren't in the transcript. It was right there, but the text doesn't show where it guessed. This also breaks the brief's "add nothing".
- **A wrong expansion:** "direct policy optimization" for DPO. Haiku correctly had "preference".
- **Small drops:** an opening fragment in RTAI, and part of a remark about x7.

**Both models** keep garbled names: "mega john", "deep sequel 3", "hatogram", and the mixed-up "6 billion / 16 / 60" model sizes.

**Speed, roughly.** Agent run times for both versions, overhead included: Sonnet 32-55 s, Haiku 50-104 s. These aren't API timings and they ran at the same time, so they only suggest Sonnet isn't slow.

**Limits of this test.** Four stretches, judged only by my reading. It ran through Claude Code agents, not the app's API call. It wasn't compared with an Opus talk.

## Cost

Estimates on the 92-minute PAI lecture `20261030-102054`, except the measured $0.38. "Finalize" means Opus writing everything but the talk.

| Design | Cleaning | Finalize | Lecture total | Runs |
|---|---:|---:|---:|---|
| Today: Opus writes the talk | - | - | **$0.38** (measured) | at Finalize |
| Haiku, one call per stretch | $0.01 | $0.20 | $0.21 | parallel, at Finalize |
| **Sonnet, one call per stretch** | **$0.17** | **$0.20** | **$0.37** | **parallel, at Finalize** |
| Sonnet, one conversation | $0.23 | $0.20 | $0.43 | in sequence, at Finalize |
| Sonnet, one conversation | $0.28 | $0.20 | $0.48 | live, every 4 or 10 minutes |
| Opus, one conversation | $0.44 | $0.11 | $0.55 | in sequence, at Finalize |
| Opus, one conversation | $0.49 | $0.11 | $0.60 | live, every 4 minutes |
| Opus, one conversation | $0.53 | $0.11 | $0.64 | live, every 10 minutes |
| Opus, one conversation | $0.57 | $0.11 | $0.68 | live, every 2 minutes |
| Opus, one conversation | $0.73 | $0.11 | $0.84 | live, every minute |

**Assumptions:**
- 22,000 transcript tokens, and 500 tokens of instructions per call or conversation.
- 12,000 output tokens for cleaning, thinking included, whatever the model or gap. 23 short turns may think more in total: at 100-300 tokens per turn, Opus every 4 minutes becomes $0.58-0.70.
- Finalize without the talk uses the measured 24,111 input and 14,081 output tokens, minus about 8,919 for the talk.

**Prices per million tokens:**

| Model | Input | Output | Cache write, 5 min | Cache write, 1 hour | Cache read |
|---|---:|---:|---:|---:|---:|
| Opus 5.5 | $4 | $20 | $5 | $8 | $0.20 |
| Sonnet 5.5 | $2 | $10 | $2.50 | $4 | $0.20 |
| Haiku 5.5 (prompts up to 100K tokens) | $0.10 | $0.50 | $0.125 | not checked | $0.01 |

**Why Sonnet per stretch saves nothing.** Half-price output saves money, but Opus still reads the raw transcript, so the transcript gets paid for twice. Repeating the instructions is only about $0.01. Giving Opus Sonnet's text instead would save about $0.04, but Opus could then no longer catch Sonnet's errors, so I wouldn't.

## What caching does and doesn't do

Sources: `shared/prompt-caching.md` in the bundled `claude-api` skill, and `prices` in `src/cloud.rs`.

- **Reads are cheap.** A live Opus conversation resends about 129,000-374,000 tokens in total, for $0.03-0.08. Without the cache, the 10-turn cleaning would cost $0.96 instead of $0.44-0.54.
- **Writes and output are what cost.** Output is never discounted, and a cache write costs more than plain input.
- **Expiry.** A read refreshes the timer, and the lifetime counts from the start of a request. A gap under 5 minutes keeps the 5-minute cache warm; 5-60 minutes needs the 1-hour cache. So every 10 minutes means the dearer write, and about 4 minutes is the cheapest live gap.
- **Breaks.** A 15-minute pause halfway through loses the cache, about $0.09 to write again. A small keep-alive request during the pause avoids that for about $0.01.
- **Parallel calls can't share.** An entry is readable only once the first response begins streaming. So a conversation can't run in parallel, and run at Finalize it likely takes a few minutes, which misses the 60 s target.
- **Per model.** Opus can't read a cache written by Sonnet.
- **What breaks a live conversation.** Changing effort or thinking invalidates the messages cache. Removing a stretch from the history breaks the cache from that point and invalidates later thinking blocks, so removal would have to restart the conversation.

## Transcriber confidence

- **Stored data:** `segment.confidence` exists (`src/store/schema.sql`), but 0 of 11,099 segments have a value. Nothing writes to it.
- **English, which is all these lectures:** `parakeet-rs` 0.3.8 takes the top token and discards its score (`src/multitalker.rs:620` in the crate). `WordTimestamp` holds only the word and its times. Keeping the score means a small patch, for example through `[patch.crates-io]`, then carrying it through `Word` and `Segment` to `insert_segment`.
- **Other languages:** `Nemotron` gives `TokenInfo.logprob`. The app receives it (`src/asr/multilingual.rs:110`) and ignores it.
- **It can't be tested on lectures yet.** No lecture audio is kept. The only audio on disk is an AMI meeting in `data/eval/`.
- **What it would measure:** how sure the model was of the sound, not whether the sentence makes sense. A clearly heard wrong word could still score high. This is reasoning, not a test.

## Escalation by paragraph

The idea: use a cheap model on clear text and a stronger one where the text is unintelligible. I recommend holding off:
- **Every stretch needed it.** All four had errors Sonnet fixed, including the fluent lectures, so a good signal would have sent all four to Sonnet.
- **The saving is small.** At most about $0.16 per lecture, Haiku against Sonnet.
- **Haiku didn't flag its own mistake.** It stated "over theta" with no sign of doubt, so asking the cheap model where it is unsure may not work. That is one example, not a test.
- **It needs a signal we can't test yet,** plus the crate patch.

If cost matters later, slow and fragmented speech looks like a free starting signal, available from the text alone. PAI was the worst stretch and had the fewest words per minute (about 80, against 146-170) and the most segments (128, against 72-115). Four stretches don't prove that.

## Also open from v0.18

**Check by hand once it builds** (from the plan at `~/.claude/plans/encapsulated-toasting-allen.md`):
1. Record online: no `llama-server` starts, `data/logs/llm.args` doesn't change, and `tl cloud-log` shows no call until you ask or finalize.
2. Record offline, or in an offline lesson: digests run every 10 minutes, and summaries show between stretches after Finalize.
3. Lose the network mid-lecture, then get it back: digests catch up, then stop.
4. In an offline course, Finalize makes no Claude call. Allow Claude for that lesson and it uses Opus.
5. On a copy of a session, remove a stretch, then `grep` the `.sqlite`, the `.md` and `cloud-log.jsonl` for a removed sentence. Expect no matches.
6. Try "Go to" with `mm:ss` and `h:mm:ss`, then send a highlight only and a comment only. With neither, the button stays disabled.

**Other open items:**
- **Running build:** the installed `tl serve` was still 0.17.3 on the morning of 2026-11-05.
- **No credit looks like a working network:** `GET /v1/models` still succeeds, so Finalize says it will use Claude, Claude refuses, and the local model then digests the whole lecture, which can take many minutes.
- **Web UI:** it passed 89 checks, but only against a mock API.
- **Missing tests:** the offline setting surviving a resume, and the worker leaving windows pending when Claude is available.
- **Curated questions:** the 48 written by Claude in `data/training/` haven't been reviewed.
- **Highlights:** one clears after a successful send, which differs from the plan. You asked what it meant and didn't ask to change it.

## Rules to keep

- **Never send to a cloud model:** `20261021-141817` from segment #931 on, `20261028-141829` from #474 on, `20261028-162929` #375-#437.
- **Past sessions have no saved offline setting,** so they count as allowed. Mark those three offline, or remove those stretches, before pressing Finalize or asking on them.
- **Held-out lectures** (`split: heldout` in `data/training/`) stay out of prompts and training; they are how a change gets measured. Prompt examples come from `dev` only.
- **Opening session databases from a script:** use `?mode=ro&immutable=1`, and skip any session with a `-wal` file. Plain `mode=ro` leaves empty `-wal` and `-shm` files that make every session look live. That happened once on 2026-11-05 and was cleaned up with no database bytes changed.
- **Never print the API key** from `.env`.
- **No `cargo test` or heavy builds from an agent** (`AGENTS.md`). The user runs them.
- **A Mistral agent also edits this repo,** sometimes at the same time. Check `Cargo.toml` before bumping the version.

## Files

All in `data/experiments/2026-11-05-cleanup/`. `data/` is ignored by git and this repo has no remote, so these have no backup.

- **`stretches/`:** for each of the four stretches, `<id>.txt` is the input, `.clean.txt` and `.half.txt` are Haiku's, `.sonnet-clean.txt` and `.sonnet-half.txt` are Sonnet's.
- **`scripts/`, run from the repo root:**
  - `make_stretches.py` cuts the stretches, and `compress_measure2.py` gives the word counts.
  - `call_sizes.py`, `finalize_shape.py`, `compress_survey.py` and `confidence_survey.py` give the measured tables; they print numbers only.
  - `cache_cost.py` and `cache_gap.py` give the cost table.
  - `trial_finalize.py` and `trial_compare.py` are the question trial, capped at $2.80. They need a venv with `anthropic`, and they need the new Finalize prompt if that changes.
  - `ui_mock_test.py` and `syntax_check.py` check the web UI and parse the Rust without compiling.

## Appendix: the brief both models got

Only the file paths, word counts and example marker changed per stretch.

```text
You are cleaning up a 10-minute stretch of a university lecture's automatic
speech-recognition transcript. This is a test of how far such a transcript can
be shortened without losing meaning.

Read this one file and no others: <input>

It has <N> words. Each line is `#<segment id> S<speaker> <mm:ss> <text>`. Lines
break at arbitrary points, often mid-sentence. Expect misheard words.

Write two versions with the Write tool. Do the rewriting yourself: use only the
Read and Write tools, no scripts, and write each file out in full.

1. <output 1>
Remove only what carries no meaning: filler, false starts, repeated words and
repeated sentences. No word target.

2. <output 2>
Same content, aiming for about 50% of the input's word count (about <N/2> words),
by tightening sentences and merging repeated explanations. If you can't reach 50%
without dropping content, stop there: content matters more than the target.

Rules for both versions:
- Keep every fact, number, name, definition, formula step, example, step of an
  argument, question and answer, and anything about the course itself (deadlines,
  exercises, what to study). Keep the order.
- Add nothing: no summary, headings, explanations or outside knowledge.
- Keep the speaker's language and technical terms.
- Recognition errors: fix a word only when the context makes the right word
  certain. Otherwise keep it as heard. Never invent a name or a number.
- Write flowing sentences. Start each change of speaker with a marker like
  `[16:05 S0]`, and also start a new paragraph with a fresh marker about every two
  minutes, so a reader can jump back to the recording. Use the timestamps from
  the input.

End with a very short message and nothing else: the exact model ID you are running
as (from your system prompt), and whether the second version reached 50% and, if
not, why.
```
