# Talk Listener — Project Plan

Working title. A local-first app that listens to a talk, panel or round table (live microphone or a recording) and surfaces:

1. **Takeaways that matter to me**, ranked against my own profile.
2. **Hooks**: what *I* do that could interest a given speaker, ready for Q&A or a coffee-break conversation.
3. **A searchable, speaker-attributed transcript** so any takeaway can be confirmed against the exact words.

## Principles

- **Audio never leaves the device.** Only short, matched text excerpts go to a cloud LLM (Opus), and only on a hit or on demand.
- **Online priming, offline capture.** Network use is allowed *before* the session (agenda, abstracts, speaker bios, recording rules) and for escalation; capture, transcription and diarization are fully local.
- **Compress "me" once, keep the live loop cheap.** The expensive part is my corpus, not the talk (~13k tokens per hour of speech).
- **Small models fill schemas; they don't write prose.** Quotes are pointers into the transcript, never regenerated text.
- **One pipeline, two sources.** Microphone and file feed the same chunked streaming pipeline; file mode can additionally run a slower, more accurate offline pass.

## Non-goals (v1)

- Mobile app (desktop/laptop first; target hardware Ryzen 7 7735HS + Radeon 680M, no discrete GPU).
- Live translation.
- Multi-device or shared sessions.
- Storing audio by default.

---

## Architecture

```
            ┌──────────────┐   ┌──────────────┐
            │  MicSource   │   │  FileSource  │  (ffmpeg → 16 kHz mono PCM)
            └──────┬───────┘   └──────┬───────┘
                   └────────┬─────────┘
                            ▼
                  AudioSource (chunks, ~1.12 s)
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
     Diarizer (speaker activity)   Language ID (first N s + priming hint)
              │                           │
              └──────────┬────────────────┘
                         ▼
          ASR router ──► EN: multitalker ASR (per-speaker streams)
                     └─► other: multilingual ASR + timestamp merge
                         │
                         ▼
               Segment store (SQLite: FTS5 + vectors)
                         │
                         ▼
           Window builder (60–120 s topic windows)
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
  Embedding filter vs profile    Small local LLM (schema extraction)
          └──────────────┬──────────────┘
                         ▼
               Items: claims, asks, quote spans, relevance
                         │
             hit / on demand │
                         ▼
          Opus escalation (takeaway, hook, question draft)
                         │
                         ▼
               UI: live feed, speaker map, search, report
```

### Source modes

| | Microphone (live) | Recorded file |
|---|---|---|
| Input | System mic, 16 kHz mono | Any ffmpeg-readable file, resampled |
| Pacing | Real time | As fast as hardware allows |
| Diarizer latency | Medium setting (seconds, not sub-second) | Max lookahead / offline mode |
| ASR | Streaming, 1.12 s chunks | Streaming at max chunk, optionally a second batch pass |
| LLM | Per window, may lag one window | Per window, then a full-session consolidation pass |
| Audio retention | Off by default | User's own file; no copy made |
| Opus | Hits + "prep my question" button | Hits + end-of-session report |

Both modes implement the same `AudioSource` interface (`next_chunk() -> PCM`, `is_live`, `position`). Everything downstream is mode-agnostic except pacing and the optional second pass.

---

## Components

### 1. Priming (online, before the session)

Input: event URL / agenda, session title, optionally a speaker list.

- Fetch the abstract, speaker names, affiliations and bios.
- Fetch the event's recording/photography rules and show them to me before capture starts.
- Record the expected language(s) for ASR routing.
- Pre-compute matches between speaker topics and my profile → **"talk to these people about X"** shortlist before the talk even starts.
- Seed the speaker map with expected names (used later to label diarizer slots).

Output: `session.json` with metadata, expected speakers, pre-computed hooks. With
`--course <slug>` the priming also opens or extends the course's shared preset, so the
next lesson on the same topic starts with `--course` alone — no pages to re-fetch.

### 2. "Me" profile (offline, refreshed occasionally)

- Corpus: CV, project READMEs, papers and notes I choose to include.
- Chunk + embed → local vector index.
- Distill into a **curated profile of 2–3k tokens**: themes, open problems I care about, capabilities I can offer, current goals (e.g. job search).
- The profile is the static prompt prefix: KV-cached locally, prompt-cached for Opus.
- Refresh command re-runs the distillation; diff shown for approval.

### 3. Audio front end

- `MicSource`: cross-platform capture (e.g. cpal or PortAudio), ring buffer, VAD to skip silence.
- `FileSource`: ffmpeg decode → 16 kHz mono float PCM, chunked.
- Optional: enroll my own voice (30 s) so my questions are tagged as "me".

### 4. Diarization

- Candidate A: **Streaming Sortformer v2/v2.1** (4 speakers): known to pair with the multitalker ASR.
- Candidate B: **Nemotron 3 Diarization** (~100M params, up to 8 speakers, latency 0.32–30.4 s): better DER, same Sortformer family; compatibility with the multitalker ASR's speaker kernels is **unverified**.
- Output: per-frame per-slot speaker activity; slots are arrival-ordered, not named.
- Runs on CPU.

### 5. ASR (routed by language)

- **English → multitalker-parakeet-streaming-0.6b-v1.** Diarization-conditioned (speaker kernel injection): one stream per active speaker, so overlaps produce separate transcripts. Compute scales with *concurrent* speakers, usually one.
- **Other languages → Nemotron 3.5 ASR** (0.6B, 40 locales, streaming) + timestamp merge with diarizer output. Overlap regions are flagged `low_confidence`.
- Prototype runtime: `parakeet-rs` (Rust, ONNX int8, CPU) for the multitalker path; ONNX exports for the multilingual model (validate community exports against the original).

### 6. Speaker map

- Diarizer slot → name, with confidence and source (`priming`, `self-intro`, `moderator-intro`, `manual`).
- The small LLM scans for introductions ("I'm X from Y", "over to you, Z") and proposes mappings.
- The UI lets me fix a mapping in one tap; fixes propagate to all items.

### 7. Storage and search: the data model

Three levels, top down:

```
course     a high-level topic; holds everything per-course, not per-session: the
           event/code-of-conduct pages it was prepared from, the recording rules,
           the vocabulary, the expected speakers, the languages —
           data/courses/<slug>.json
  └─ lesson  one logical content unit; one SQLite file in data/sessions/; produces
              one transcript (one running digest summary, one final report)
        └─ recording  one continuous capture run (the live lesson, each `tl live
                    --resume`); wall-clock start/end + the transcript range it covers
```

- **Recording** = a row in the session database's `recording` table. Resuming appends a
  new recording to the same lesson; its audio continues the lesson's transcript timeline.
- **Lesson** = the session database itself (the `session` row is the lesson record; its
  `course` column says which course it belongs to). One or more recordings, one
  transcript, one set of windows/digests/items, one report.
- **Course** = the shared preparation, reused across lessons without re-priming the
  same pages: the pages, recording rules, vocabulary, speakers and languages.
  `tl prime --course <slug>` (or the web UI's "Prepare course") opens or extends it
  from an event's pages; `tl live --course <slug>` starts a new lesson in it, adding
  only session data (date — automatic —, optional title, notes, and the speakers
  present, picked from the course's list plus temporary additions). The vocabulary
  tally is kept under the course slug.

The loop closes online: the digest model may return `corrections` — words the speech
recognition clearly got wrong, with the intended spelling and a confidence. Grounded,
confident (≥ 0.8) corrections are saved into the course preset's vocabulary, and future
lessons in the course bias their transcription toward them (`VocabBias`).

Past data is browsable with this in mind: `tl sessions` groups lessons by course, `tl
courses` lists the presets, and the web UI's session picker is grouped the same way.

Per-lesson SQLite (the `session` row plus the tables below):

```
session(id, title, source_mode, started_at, language, course, event_meta_json)
recording(id, session_id, started_at, ended_at, t_start, t_end)
speaker(session_id, slot, name, confidence, source)
segment(id, session_id, slot, t_start, t_end, text, lang, confidence, overlap_flag)
window(id, session_id, t_start, t_end, summary_line)
item(id, window_id, type, text, slot, span_refs_json, relevance_json, escalated)
   -- type ∈ {claim, ask, quote, takeaway, hook, question}
profile_chunk(id, text, embedding)
```

- FTS5 over `segment.text` and `item.text`; vector search via sqlite-vec.
- Cross-session search ("who talked about speculative decoding this year?"), with the
  hit's course attached.

### 8. Local LLM (schema extraction)

- Runtime: llama.cpp server, **Vulkan backend** on the 680M (avoid ROCm on this iGPU).
- Model: multilingual 3–4B instruct, Q4. Benchmark candidates on my own transcripts.
- Per window, JSON-schema-constrained output:

```json
{
  "claims": [{"text": "...", "slot": 2, "span": [t0, t1]}],
  "asks": [{"text": "...", "slot": 1, "span": [t0, t1]}],
  "quote_spans": [{"slot": 2, "span": [t0, t1], "why": "..."}],
  "theme_relevance": {"theme_id": 0.0},
  "speaker_intros": [{"slot": 3, "name": "...", "evidence_span": [t0, t1]}]
}
```

- Quotes: the app copies exact text from `segment` rows using the spans, so quotes are verbatim and attributed.
- Static prefix (instructions + profile) stays in the KV cache; each call prefills only the window (~300–500 tokens).
- Relevance: an embedding similarity pre-filter decides which items the LLM scores; the LLM score refines them.

### 9. Opus escalation

Triggers:
- Relevance above a threshold on any theme.
- A speaker *ask* matches one of my capabilities.
- "Prep my question" button (live) / end of session (both modes).

Payload: window text + matched profile chunks + cached profile + speaker metadata. Never audio.

Outputs:
- **Takeaway**: one or two sentences, with links to source spans.
- **Hook**: "Speaker X said A at mm:ss; my B addresses it because C."
- **Question draft**: one or two variants, 20–30 s spoken length.
- **End-of-session report**: ranked takeaways, hooks per speaker, follow-up actions.

Controls: per-session token budget, prompt caching on the profile prefix, a log of every call (what was sent and its cost).

### 10. UI (v1: local web UI on localhost)

- **Before**: priming form, rules display, pre-computed shortlist.
- **During**: live feed of items (newest first), hot hooks pinned at top, speaker map strip, "prep my question" button, "mark this moment" button.
- **After**: report, transcript with speaker colours, search, export to Markdown.

---

## Resource budget (7735HS, shared DDR5)

| Component | Where | Priority | Notes |
|---|---|---|---|
| Diarizer (~100M) | CPU | Real time | Pinned cores |
| ASR (0.6B, int8) | CPU | Real time | Per concurrent speaker |
| Embeddings (small) | CPU or iGPU | Low | Bursty |
| LLM 3–4B Q4 | iGPU (Vulkan) | Low | May lag one window |

Main risk: memory-bandwidth contention between ASR and LLM decoding. Mitigations: keep LLM outputs short, run LLM work between ASR chunks, let the LLM fall behind rather than the ASR. Check the BIOS UMA allocation for the iGPU.

---

## Milestones

**M0 — Feasibility spike (1–2 days)**
- Run `parakeet-rs` multitalker + Sortformer on a recorded panel; measure real-time factor on the 7735HS.
- Run Nemotron 3 Diarization on CPU; measure RTF and DER on a hand-labelled 10-minute clip.
- Test whether Nemotron 3 Diarization output can drive the multitalker speaker kernels.
- Run a 4B Q4 model on Vulkan *while ASR is running*; measure tokens/s and ASR RTF degradation.
- Exit criteria: combined RTF < 0.7 with the LLM active.

**M1 — File mode end to end**
- FileSource → diarization → ASR → SQLite → per-window extraction → Markdown report.
- No profile yet; generic "important" scoring.
- Rationale: reproducible, testable, no real-time pressure.

**M2 — Profile and relevance**
- Build the corpus, embeddings and curated profile; theme relevance scoring; "takeaways for me" view.

**M3 — Live microphone mode**
- MicSource, real-time scheduling, live UI feed, audio retention off by default.

**M4 — Priming**
- Agenda/abstract/bio fetch, rules display, speaker map seeding, pre-event shortlist.

**M5 — Opus escalation and Q&A prep**
- Triggers, payload builder, prompt caching, budget, question drafts.

**M6 — Multilingual and polish**
- Language routing to Nemotron 3.5 ASR, overlap flags, cross-session search, speaker-map editing.

---

## Evaluation

- **ASR**: WER on 3–5 hand-corrected clips (EN, IT, DE; one with heavy overlap).
- **Diarization**: DER on the same clips; speaker-naming accuracy after intros.
- **Relevance**: I label 50 items per session as useful / not useful → precision@10 of the "for me" list.
- **Hooks**: did I actually use one? Log it.
- **Performance**: real-time factor live; wall time per hour of audio in file mode.
- **Cost**: Opus spend per session-hour.

---

## Legal and privacy

- Switzerland: recording non-public conversations without consent is a criminal offence (StGB Art. 179bis/ter). Public talks are lower risk; closed round tables need consent.
- Priming shows the event's recording rules before capture.
- Live mode: transcribe in place, discard audio by default.
- Opus calls log exactly what text left the device.
- Model licences to verify before any product use: NVIDIA Open Model License (ASR models), Nemotron 3 Diarization licence (the preview was evaluation-only; check the general release).

---

## Open questions

1. Does Nemotron 3 Diarization drive the multitalker ASR, or am I limited to Sortformer v2.x and four speakers for overlap-aware English?
2. Is far-field audience-position audio good enough, or do I need a clip-on mic near the PA speaker?
3. Rust (`parakeet-rs`) for the whole audio path, or Rust audio core plus Python orchestration?
4. Which 3–4B model handles schema extraction best in EN/IT/DE under Q4?
5. How often to refresh the profile, and should job-search goals be a weighted theme?
