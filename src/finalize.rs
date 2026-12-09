//! The closing pass, run when the user asks: turn the whole session into the final report.
//!
//! Claude receives everything the session has — the transcript, the moments the attendee
//! marked, their notes and profile, the conversation so far, and whatever the local LLM
//! wrote — and produces the **organized talk** (the full account of what was said, cleaned
//! up, with minimal loss of information: NOT a summary), a short summary, the questions
//! worth asking, key points and quotes. It also names speakers and reports
//! mistranscriptions, which local digests would otherwise have done.
//!
//! The local LLM runs only when Claude can't be used (see `cloud::route`). Its context is
//! too small for the full transcript, so it first digests whatever is pending, then works
//! from the abstract and items alone. The final report's full text is the running account
//! (assembled from the digests' appends) plus the appends the model returns at finalize —
//! the local model never re-emits the account. It writes no questions: judging what is
//! worth the room's time is what it does badly.
//!
//! Manual notes are written from memory during or after the talk; they may be incomplete
//! or wrong. The model is told to treat them as hints and reconcile them against the
//! transcript-derived material, never to let them override it.
//!
//! After a conversation (`ask`), finalizing again updates the report with it: the previous
//! report and the conversation are added to the input, and the explanations the attendee
//! needed become part of the report.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::cloud::{self, CloudClient, Route, session_call};
use crate::config::Config;
use crate::course::Course;
use crate::escalate::SpeakerNames;
use crate::fmt_ts;
use crate::llm::{JsonModel, LlamaClient, digest};
use crate::pipeline::{self, Analyzer};
use crate::profile::Profile;
use crate::report;
use crate::store::{QaRow, Store};

/// What a question worth asking looks like: the rules from
/// `data/training/good-questions.md`, with real in-room examples from the `dev` split only.
pub const QUESTION_TARGET: &str = "\
A question worth asking is:
- Anchored: it points at something specific that was said, and would make no sense in \
another talk.
- Has an angle: it challenges a claim, tests a limit, connects two points, fills a gap, or \
asks what only this speaker knows.
- Still open: nothing in the transcript answers it, including what comes after the moment \
it refers to, and nobody in the room already asked it.
- Speakable: about 30 seconds to say, 240 characters at most.
- Worth the room's time: the answer would change how the attendee understands or uses the \
material.
- Optional: when nothing meets this bar, give fewer or none. No question is better than a \
weak one.

Do not restate the topic as a question, and do not ask what the speaker has just explained. \
Openers like \"How does\" or \"What specific\" usually signal one of those two mistakes.

Real questions from other talks, to show the level:
- After you keep only the top-2 experts, do you need to renormalize the router's \
probabilities before averaging their outputs?
- The long-run return here is above 4% but the technical rate is around 1 point something. \
Where does that excess return actually go?
- Why is eight GPUs the limit in a node? Is it physical? If you can connect two devices this \
way, it sounds like you could do more.
- Is the radius still valid if the other classes' probabilities change or the runner-up \
switches, as long as the top class stays the same?";

/// Claude's prompt, before the question target.
const SYSTEM_TASKS: &str = "\
You close out the notes for a talk that has ended. You receive: the talk's title and \
speakers, the full transcript (speaker-attributed and timestamped; it comes from speech \
recognition, so expect misheard words), who the attendee is, the moments they marked, and \
their manual notes. When the local model ran during the talk you also get its running \
account (the full cleaned text of the talk so far) and the claims and quotes it recorded; \
these are often absent.

Your main job: write the organized talk — the complete account of what was said, cleaned up \
and structured. This is NOT a summary. Rules for `organized`:
- Cover everything that was said: every fact, number, name, argument and point. Nothing is \
omitted other than filler; retain 100% of the concepts in full. You have no length limit, \
so completeness always beats brevity.
- Remove only filler: false starts (eemh, uhm), repeated words, \"let me think\", \"so \
basically\" when it adds nothing. If the exposition was verbose or meandering, compact it \
for clarity — but never at the cost of a concept. Fix obvious transcription errors when \
the context makes the intended word unambiguous.
- Add structure: group related points into paragraphs, add short section headings (## …) \
where the talk naturally changes topic. Keep the speaker attribution and timestamps ([mm:ss] \
Name: …) so moments can still be cited.
- Improve clarity: fix run-on sentences, make pronouns clear, but do not change the meaning \
or add interpretation.
- The result reads like a well-written account of the talk: complete, structured, clean — \
not a transcript with the ums removed, and not a summary.

Then, from the same material:
- summary: the talk in at most 120 words of plain prose.
- questions: at most 4 questions worth asking the speaker, as the attendee would say them, \
in the language of the talk. The talk is over, so these are for the next lesson, office hours \
or an email. `to` is who to ask, `at` the [mm:ss] of the moment it refers to, `why` one short \
sentence on what the answer would change. The rules are below.
- key_points: 3–8 points worth remembering, each one sentence. `at` is the [mm:ss] of the \
moment it comes from (\"\" when it comes from the notes alone). `source` is \"transcript\" or \
\"notes\".
- quotes: at most 6 passages worth keeping word for word: a crisp or surprising formulation, \
not just an important fact. Fix only obvious recognition errors. `who` is the speaker, `at` \
the [mm:ss].
- explanations: background the attendee needed explained to follow the talk: the concepts, \
terms or steps the follow-up conversation (below) had to explain. Each has a short `topic` \
and a self-contained `text` of 2–4 sentences. [] when there is no conversation or nothing in \
it needed explaining.
- follow_ups: concrete next steps for the attendee (people to contact, things to read, send, \
or try). [] when none.
- speakers: for each speaker labelled S<n>, the `slot` n and their `name`, only when the \
transcript states it (\"I'm X\", \"over to you, Z\"). [] when none.
- corrections: at most 6 words the speech recognition clearly got wrong — a name, product, \
method or dataset — `heard` as transcribed, `intended` as it should be spelled, and your \
`confidence` from 0.0 to 1.0. Only when you are sure; [] is a common answer.";

/// Claude's prompt, after the question target.
const SYSTEM_RULES: &str = "\
Manual notes were written from memory and may be inaccurate or garbled: treat them as hints, \
reconcile them against the transcript, and never let them override what was recorded. Use the \
attendee's profile only to judge what is worth asking; everything you write must come from \
the talk.

The input may end with the previous version of this report and a conversation: while the talk \
ran or after reading that version, the attendee highlighted passages, commented and asked \
questions, which were answered from the transcript. Treat the conversation as feedback: fix \
what it showed to be wrong, missing or unclear. Where the attendee's claims and the answers \
disagree, the answers (checked against the transcript) win. Do not retell the conversation: \
fold in what changes the account of the talk, and put the explanations that proved necessary \
in `explanations`.

Return JSON only.";

/// Local fallback prompt (no full transcript — the context is too small). The report's
/// account is the running account plus a delta; the model never re-emits the account.
const LOCAL_SYSTEM: &str = "\
You finalize the notes for a talk that has ended. You receive: the curated abstract \
written while it happened (a short introduction — the full account of the talk exists but \
is too long for your context and is not included), the notable quotes and claims that \
were recorded (each with an id and timestamp), and the attendee's own manual notes.

Write the final, reconciled report. Rules:
- appends: return only additions, never a rewrite — the reader's full text is assembled \
from what the digests appended plus your `appends`. `appends` carries, in full, whatever \
the manual notes and the conversation below add that the abstract shows the talk lacks. \
Reconcile the manual notes against the talk: the transcript-derived material is \
authoritative; the notes were written from memory and may be inaccurate or garbled, so \
never let them override what was recorded. Do not weight the manual notes more than the \
recorded material.
- key_points: 3–8 points worth remembering, each one sentence. `item_ids` links a point \
to the recorded items it comes from (use their ids; [] when it comes from the notes \
alone). `source` is \"transcript\" or \"notes\".
- explanations: background the attendee needed explained to follow the talk: the \
concepts, terms or steps the follow-up conversation (below) had to explain. Each has a \
short `topic` and a self-contained `text` of 2–4 sentences. [] when there is no \
conversation or nothing in it needed explaining.
- keep_quotes: the ids of the recorded quotes worth keeping in the final report.
- follow_ups: concrete next steps for the attendee (people to contact, things to read, \
send, or try). [] when none.

The input may end with the previous version of this report and a follow-up \
conversation: the attendee read that version and asked questions, which were answered \
from the full transcript. Treat the conversation as feedback on the report: fix what \
it showed to be wrong, missing or unclear. Where the attendee's claims and the answers \
disagree, the answers (checked against the transcript) win. Do not retell the \
conversation: fold in what changes the account of the talk, and put the explanations \
that proved necessary in `explanations`.

Return JSON only.";

/// Claude's output cap for the final pass (thinking included). The organized talk is
/// the full account, so it needs a generous budget.
const CLOUD_MAX_TOKENS: u32 = 64_000;
const LOCAL_MAX_TOKENS: u32 = 3_500;
/// Characters of follow-up conversation the local LLM gets (its context is small).
const LOCAL_CONVERSATION_CHARS: usize = 4_000;
/// The API strips `maxItems` from a schema, so the caps are stated in the prompt and
/// applied here.
const MAX_QUESTIONS: usize = 4;
const MAX_QUOTES: usize = 6;
const MAX_KEY_POINTS: usize = 8;
const MAX_EXPLANATIONS: usize = 6;
const MAX_FOLLOW_UPS: usize = 8;
/// A name the transcript states, as Claude reads it: below a name set by hand.
const SPEAKER_CONFIDENCE: f64 = 0.8;

/// One pass's output, and who wrote it.
struct Pass {
    out: Value,
    written_by: String,
    warning: Option<String>,
}

fn system() -> String {
    format!("{SYSTEM_TASKS}\n\n{QUESTION_TARGET}\n\n{SYSTEM_RULES}")
}

/// Write the final report of `db` and rewrite its Markdown. `notes` (when given) replaces
/// the stored manual notes first.
///
/// Claude writes it when `use_cloud` and `cloud::route` allow. Otherwise, or if the call
/// finds the API gone or the account empty, the local LLM does.
pub fn finalize(cfg: &Config, db: &Path, notes: Option<&str>, use_cloud: bool) -> Result<Value> {
    // A session that is still stopping: the last of its audio is on its way in.
    pipeline::wait_for_worker(db);
    let mut store = Store::open(db)?;
    if let Some(n) = notes {
        store.set_manual_notes(n)?;
    }
    if store.segments()?.is_empty() && store.manual_notes()?.trim().is_empty() {
        bail!("nothing to finalize: this session has no transcript and no manual notes yet");
    }
    let qa = store.qa()?;
    let previous = store.final_report()?;
    let route = if use_cloud {
        Some(cloud::route(cfg, &store)?)
    } else {
        None
    };
    let pass = match route {
        Some(Route::Claude) => match claude_pass(cfg, &store, &qa, previous.as_ref()) {
            Ok(p) => p,
            Err(e) if cloud::must_fall_back(&e) => {
                let why = format!("Claude can't be used right now ({})", e.root_cause());
                local_pass(cfg, &mut store, &qa, previous.as_ref(), Some(why))?
            }
            Err(e) => return Err(e),
        },
        Some(Route::Local(why)) => local_pass(cfg, &mut store, &qa, previous.as_ref(), Some(why))?,
        None => local_pass(cfg, &mut store, &qa, previous.as_ref(), None)?,
    };
    tracing::info!("finalized with {}", pass.written_by);
    let final_json = build_report(&pass.out, &pass.written_by, qa.len());
    // Stored first: whatever goes wrong next, a report that was paid for is kept.
    store.set_final_report(&final_json)?;
    if let Err(e) = learn_from_report(cfg, &store, &pass.out) {
        tracing::warn!("speakers and corrections from the report were not saved: {e:#}");
    }
    let path = db.with_extension("md");
    std::fs::write(&path, report::render(&store)?)
        .with_context(|| format!("writing {}", path.display()))?;
    if let Err(e) = crate::model_servers::stop_if_autostarted() {
        tracing::warn!("model servers stayed up after finalize: {e:#}");
    }
    tracing::info!("final report written; Markdown at {}", path.display());
    let mut result = final_json;
    if let Some(w) = pass.warning {
        result["warning"] = json!(w);
    }
    Ok(result)
}

fn claude_pass(
    cfg: &Config,
    store: &Store,
    qa: &[QaRow],
    previous: Option<&Value>,
) -> Result<Pass> {
    let client = CloudClient::from_config(cfg)?
        .context("Claude is not available: set ANTHROPIC_API_KEY, or pick a Claude model in the header")?;
    let profile = Profile::load(cfg)?;
    let input = cloud_input(store, profile.as_ref(), qa, previous)?;
    claude_call(&client, store, &input)
}

fn claude_call(client: &CloudClient, store: &Store, input: &str) -> Result<Pass> {
    let r = session_call(
        client,
        store,
        "finalize",
        &system(),
        input,
        &schema(),
        CLOUD_MAX_TOKENS,
    )
    .context("cloud finalize failed")?;
    Ok(Pass {
        written_by: format!("{} (effort {})", r.model, client.effective().effort),
        out: r.value,
        warning: None,
    })
}

/// Everything the session has, for Claude.
fn cloud_input(
    store: &Store,
    profile: Option<&Profile>,
    qa: &[QaRow],
    previous: Option<&Value>,
) -> Result<String> {
    let names = SpeakerNames::load(store)?;
    let mut user = format!("Talk: {}\n", store.session()?.title);
    user.push_str(&names.listing());
    user.push_str("\nFull transcript:\n");
    user.push_str(&full_transcript(store, &names)?);
    let marks = store.marks()?;
    if !marks.is_empty() {
        user.push_str("\nMoments the attendee marked:\n");
        for m in &marks {
            user.push_str(&format!("[{}] {}\n", fmt_ts(m.t), m.note.trim()));
        }
    }
    user.push_str(&notes_block(&store.manual_notes()?));
    if let Some(p) = profile {
        user.push_str("\nAbout the attendee:\n");
        user.push_str(&p.render());
        user.push('\n');
    }
    // Claude has no context limit, so it gets the full-length account, not just the abstract.
    let account = store.latest_account()?.unwrap_or_default();
    if !account.trim().is_empty() {
        user.push_str("\nRunning account from the local model (the full cleaned text so far):\n");
        user.push_str(account.trim());
        user.push('\n');
    }
    let (items, _) = recorded_items(store, &names)?;
    if !items.is_empty() {
        user.push_str("\nClaims and quotes the local model recorded:\n");
        user.push_str(&items);
    }
    user.push_str(&follow_up(qa, previous, usize::MAX));
    Ok(user)
}

/// The local LLM's report. It digests what is pending first (a failure is logged: the
/// report then rests on what there is).
fn local_pass(
    cfg: &Config,
    store: &mut Store,
    qa: &[QaRow],
    previous: Option<&Value>,
    why: Option<String>,
) -> Result<Pass> {
    if !store.unfinished_windows()?.is_empty()
        && let Err(e) = catch_up(cfg, store)
    {
        tracing::warn!("digesting the rest of the talk failed: {e:#}");
    }
    let prev_abstract = store.latest_summary()?.unwrap_or_default();
    let account = store.latest_account()?.unwrap_or_default();
    let manual = store.manual_notes()?;
    if account.trim().is_empty() && manual.trim().is_empty() {
        bail!(
            "nothing to finalize locally: the local model wrote no account (is llama-server \
             up?) and there are no manual notes yet"
        );
    }
    let names = SpeakerNames::load(store)?;
    let (items, quote_ids) = recorded_items(store, &names)?;
    let mut user = format!("Curated abstract:\n{prev_abstract}\n\nRecorded items:\n{items}");
    user.push_str(&notes_block(&manual));
    user.push_str(&follow_up(qa, previous, LOCAL_CONVERSATION_CHARS));
    let llm = LlamaClient::connect(&cfg.llm)?;
    let mut out = llm.json("finalize", LOCAL_SYSTEM, &user, &local_schema(), LOCAL_MAX_TOKENS)?;
    // The report's text is the running account with the model's appends applied; the local
    // model only ever sees the abstract, so it cannot re-emit the account.
    let delta: digest::Digest = serde_json::from_value(json!({
        "appends": out["appends"].as_array().cloned().unwrap_or_default(),
    }))?;
    out["summary"] = json!(digest::apply(&prev_abstract, &account, &delta).account);
    out["keep_quotes"] = known_ids(&out["keep_quotes"], &quote_ids);
    let warning = why.map(|w| format!("{w}; the local model wrote this report"));
    if let Some(w) = &warning {
        tracing::info!("{w}");
    }
    Ok(Pass {
        out,
        written_by: local_name(&llm),
        warning,
    })
}

/// Digest every pending window: a lecture Claude was going to read, until it couldn't.
fn catch_up(cfg: &Config, store: &mut Store) -> Result<()> {
    crate::model_servers::ensure_for_work()?;
    let analyzer = Analyzer::for_session(cfg, store)?;
    if analyzer.llm.is_none() {
        bail!("llama-server not reachable at {}", cfg.llm.url);
    }
    let stats = pipeline::extract_pending(store, &analyzer)?;
    tracing::info!("caught up: {} digests, {} failed", stats.done, stats.failed);
    Ok(())
}

/// The ids in `v` that are in `known`.
fn known_ids(v: &Value, known: &[i64]) -> Value {
    let ids: Vec<i64> = v
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_i64)
        .filter(|id| known.contains(id))
        .collect();
    json!(ids)
}

/// The claims and quotes the local LLM recorded, one per line, and the quotes' ids. Old
/// sessions also hold its questions, which are left out: Claude replaces them.
fn recorded_items(store: &Store, names: &SpeakerNames) -> Result<(String, Vec<i64>)> {
    let mut text = String::new();
    let mut quotes = Vec::new();
    for it in store.items()? {
        if !matches!(it.kind.as_str(), "claim" | "quote") {
            continue;
        }
        if it.kind == "quote" {
            quotes.push(it.id);
        }
        let who = it.slot.map_or_else(|| "?".to_string(), |s| names.label(s));
        let kept = if it.escalated { " (kept by the attendee)" } else { "" };
        text.push_str(&format!(
            "#{} ({}): [{}] {}: {}{}\n",
            it.id,
            it.kind,
            fmt_ts(it.spans.t0),
            who,
            it.text,
            kept
        ));
    }
    Ok((text, quotes))
}

fn notes_block(manual: &str) -> String {
    let notes = if manual.trim().is_empty() {
        "(none)"
    } else {
        manual.trim()
    };
    format!("\nManual notes of the attendee (unverified, may be inaccurate):\n{notes}\n")
}

/// The conversation so far and the report it was about; empty when there was none.
fn follow_up(qa: &[QaRow], previous: Option<&Value>, max_chars: usize) -> String {
    if qa.is_empty() {
        return String::new();
    }
    let mut s = String::new();
    if let Some(p) = previous {
        s.push_str("\nPrevious version of this report:\n");
        s.push_str(&report_text(p));
    }
    s.push_str("\nConversation (the attendee's highlights, comments and questions, answered from the transcript):\n");
    s.push_str(&conversation(qa, max_chars));
    s
}

/// The stored report: only what the display reads, within the caps.
fn build_report(out: &Value, written_by: &str, qa_turns: usize) -> Value {
    let capped = |key: &str, max: usize| -> Vec<Value> {
        out[key]
            .as_array()
            .map(|a| a.iter().take(max).cloned().collect())
            .unwrap_or_default()
    };
    let mut f = json!({
        "key_points": capped("key_points", MAX_KEY_POINTS),
        "explanations": capped("explanations", MAX_EXPLANATIONS),
        "follow_ups": capped("follow_ups", MAX_FOLLOW_UPS),
        "written_by": written_by,
        // Conversation turns folded in; later ones call for another pass.
        "qa_turns": qa_turns,
    });
    // Claude writes the organized talk and a summary; the local LLM only the summary.
    for key in ["organized", "summary"] {
        if let Some(text) = out[key].as_str().filter(|s| !s.trim().is_empty()) {
            f[key] = json!(text);
        }
    }
    for (key, max) in [
        ("questions", MAX_QUESTIONS),
        ("quotes", MAX_QUOTES),
        ("keep_quotes", MAX_QUOTES),
    ] {
        if out[key].is_array() {
            f[key] = json!(capped(key, max));
        }
    }
    f
}

/// What a report teaches beyond itself: speaker names, stored as proposals so a name set
/// by hand stays, and mistranscriptions, saved to the course preset. These used to come
/// from local digests, which no longer run on an online lecture.
fn learn_from_report(cfg: &Config, store: &Store, out: &Value) -> Result<()> {
    let segments = store.segments()?;
    for s in out["speakers"].as_array().into_iter().flatten() {
        let (Some(slot), Some(name)) = (
            s["slot"].as_u64().map(|n| n as usize),
            s["name"].as_str().map(str::trim).filter(|n| !n.is_empty()),
        ) else {
            continue;
        };
        if segments.iter().any(|x| x.slot == slot)
            && store.propose_speaker(slot, name, SPEAKER_CONFIDENCE, "finalize")?
        {
            tracing::info!("speaker S{slot} = {name} (finalize)");
        }
    }
    let corrections = out["corrections"].as_array();
    let Some(slug) = store.session()?.course.filter(|_| corrections.is_some()) else {
        return Ok(());
    };
    let Some(mut course) = Course::load(cfg, &slug)? else {
        return Ok(());
    };
    let text = segments
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let mut added = 0;
    for c in corrections.into_iter().flatten() {
        if course.record_correction(
            c["heard"].as_str().unwrap_or_default(),
            c["intended"].as_str().unwrap_or_default(),
            c["confidence"].as_f64().unwrap_or(0.0),
            &text,
        ) {
            added += 1;
        }
    }
    if added > 0 {
        course.save(cfg)?;
        tracing::info!("course {slug}: {added} confirmed mistranscription(s) added to the preset");
    }
    Ok(())
}

/// The full transcript as "[mm:ss] Name: text" lines, one line per speaker turn
/// (consecutive segments of one speaker joined, cut at ~30 s so timestamps stay useful).
fn full_transcript(store: &Store, speakers: &SpeakerNames) -> Result<String> {
    let segments = store.segments()?;
    let mut lines: Vec<(f64, String)> = Vec::new();
    let mut current: Option<(usize, f64)> = None; // slot, start of the current line
    for s in &segments {
        match (current, lines.last_mut()) {
            (Some((slot, t0)), Some(line)) if slot == s.slot && s.t_start - t0 < 30.0 => {
                line.1.push(' ');
                line.1.push_str(s.text.trim());
            }
            _ => {
                lines.push((
                    s.t_start,
                    format!(
                        "[{}] {}: {}",
                        fmt_ts(s.t_start),
                        speakers.name(s.slot),
                        s.text.trim()
                    ),
                ));
                current = Some((s.slot, s.t_start));
            }
        }
    }
    let mut out = String::new();
    for (_, line) in &lines {
        out.push_str(line);
        out.push('\n');
    }
    Ok(out)
}

/// The local LLM as named in a report: the model llama-server serves, if it says.
pub fn local_name(c: &LlamaClient) -> String {
    c.served_model()
        .map_or_else(|| "the local LLM".into(), |m| format!("{m} (local)"))
}

/// A final report as plain text, for prompts: the organized talk (or summary), questions,
/// key points, explanations, follow-ups.
pub fn report_text(f: &Value) -> String {
    let mut s = String::new();
    if let Some(o) = f["organized"].as_str().filter(|s| !s.is_empty()) {
        s.push_str(o);
        s.push('\n');
    } else if let Some(sum) = f["summary"].as_str().filter(|s| !s.is_empty()) {
        s.push_str(sum);
        s.push('\n');
    }
    let list = |key: &str| f[key].as_array().cloned().unwrap_or_default();
    for q in list("questions") {
        s.push_str(&format!("Question to ask: {}\n", q["text"].as_str().unwrap_or_default()));
    }
    for kp in list("key_points") {
        s.push_str(&format!("- {}\n", kp["text"].as_str().unwrap_or_default()));
    }
    for e in list("explanations") {
        s.push_str(&format!(
            "Explained: {}: {}\n",
            e["topic"].as_str().unwrap_or_default(),
            e["text"].as_str().unwrap_or_default()
        ));
    }
    for fu in list("follow_ups") {
        s.push_str(&format!("Follow-up: {}\n", fu.as_str().unwrap_or_default()));
    }
    s
}

/// The follow-up turns as "Q: … / A: …", the newest ones within `max_chars` (answers
/// clipped when the budget is tight), oldest first.
pub fn conversation(turns: &[QaRow], max_chars: usize) -> String {
    let clip_answer = max_chars < usize::MAX;
    let mut picked = Vec::new();
    let mut used = 0;
    for t in turns.iter().rev() {
        let answer = if clip_answer {
            clip(&t.answer, 600)
        } else {
            t.answer.clone()
        };
        let turn = format!("Q: {}\nA: {}\n", t.question.trim(), answer.trim());
        if used + turn.len() > max_chars && !picked.is_empty() {
            break;
        }
        used += turn.len();
        picked.push(turn);
    }
    picked.reverse();
    picked.concat()
}

/// `s` cut to at most `max` characters, with an ellipsis when cut.
pub fn clip(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

/// Claude's schema: `organized` is the main output, so it comes first. No length caps: the
/// API strips them.
fn schema() -> Value {
    let text = json!({"type": "string"});
    let obj = |props: Value| -> Value {
        let required: Vec<String> = props.as_object().map_or_else(Vec::new, |o| o.keys().cloned().collect());
        json!({
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": false,
        })
    };
    let list = |items: Value| json!({"type": "array", "items": items});
    obj(json!({
        "organized": text,
        "summary": text,
        "questions": list(obj(json!({"text": text, "to": text, "at": text, "why": text}))),
        "key_points": list(obj(json!({
            "text": text,
            "at": text,
            "source": {"type": "string", "enum": ["transcript", "notes"]},
        }))),
        "quotes": list(obj(json!({"text": text, "who": text, "at": text}))),
        "explanations": list(obj(json!({"topic": text, "text": text}))),
        "follow_ups": list(text.clone()),
        "speakers": list(obj(json!({"slot": {"type": "integer"}, "name": text}))),
        "corrections": list(obj(json!({
            "heard": text,
            "intended": text,
            "confidence": {"type": "number"},
        }))),
    }))
}

/// Local fallback schema: appends onto the running account (no `organized`, no questions,
/// no `summary` — the account itself is the report's text).
fn local_schema() -> Value {
    let text = |max: usize| json!({"type": "string", "maxLength": max});
    json!({
        "type": "object",
        "properties": {
            "appends": {"type": "array", "items": text(700), "maxItems": 8},
            "key_points": {"type": "array", "maxItems": 8, "items": {
                "type": "object",
                "properties": {
                    "text": text(300),
                    "item_ids": {"type": "array", "items": {"type": "integer"}, "maxItems": 3},
                    "source": {"type": "string", "enum": ["transcript", "notes"]},
                },
                "required": ["text", "source"],
                "additionalProperties": false,
            }},
            "explanations": {"type": "array", "maxItems": 6, "items": {
                "type": "object",
                "properties": {"topic": text(80), "text": text(700)},
                "required": ["topic", "text"],
                "additionalProperties": false,
            }},
            "keep_quotes": {"type": "array", "items": {"type": "integer"}, "maxItems": 6},
            "follow_ups": {"type": "array", "items": text(200), "maxItems": 8},
        },
        "required": ["appends", "key_points", "explanations", "keep_quotes", "follow_ups"],
        "additionalProperties": false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::tests::{client_for, mock_api, reply};
    use crate::store::tests::{item, meta, seg};

    #[test]
    fn schema_has_organized_first_and_everything_required() {
        let s = schema();
        assert_eq!(s["type"], "object");
        let keys: Vec<&String> = s["properties"].as_object().unwrap().keys().collect();
        assert_eq!(keys[0], "organized", "the main output comes first");
        assert_eq!(s["required"].as_array().unwrap().len(), keys.len());
        for key in ["summary", "questions", "quotes", "speakers", "corrections"] {
            assert!(s["required"].as_array().unwrap().contains(&json!(key)), "{key}");
        }
        assert!(s["properties"].get("keep_questions").is_none());
        assert_eq!(
            s["properties"]["key_points"]["items"]["properties"]["source"]["enum"],
            json!(["transcript", "notes"])
        );
        assert_eq!(s["properties"]["questions"]["items"]["required"], json!(["text", "to", "at", "why"]));
    }

    #[test]
    fn local_schema_is_appends_only_and_has_no_questions() {
        let s = local_schema();
        assert!(
            s["required"].as_array().unwrap().contains(&json!("appends")),
        );
        assert!(s["properties"].get("summary").is_none(), "no rewrite of the account");
        assert!(s["properties"].get("edits").is_none(), "the model never sees the account");
        assert!(s["properties"].get("organized").is_none());
        assert!(s["properties"].get("keep_questions").is_none());
        assert!(LOCAL_SYSTEM.contains("never a rewrite"));
        assert!(!LOCAL_SYSTEM.contains("questions still worth"));
    }

    #[test]
    fn the_prompt_carries_the_question_target() {
        let p = system();
        assert!(p.contains("Worth the room's time"));
        assert!(p.contains("at most 4 questions"));
        assert!(p.ends_with("Return JSON only."));
    }

    #[test]
    fn report_text_prefers_organized_over_summary() {
        let with_org = json!({
            "organized": "The organized talk.",
            "summary": "Old summary.",
            "questions": [{"text": "Why eight GPUs?"}],
            "key_points": [],
            "explanations": [],
            "follow_ups": []
        });
        let t = report_text(&with_org);
        assert!(t.starts_with("The organized talk."));
        assert!(t.contains("Question to ask: Why eight GPUs?"));
        let with_sum = json!({
            "summary": "Just a summary.",
            "key_points": [{"text": "Point."}],
            "explanations": [],
            "follow_ups": ["Do it"]
        });
        let t = report_text(&with_sum);
        assert!(t.starts_with("Just a summary."));
        assert!(t.contains("- Point."));
        assert!(t.contains("Follow-up: Do it"));
    }

    #[test]
    fn conversation_keeps_the_newest_turns_in_budget() {
        let turn = |q: &str, a: &str| QaRow {
            id: 0,
            at: String::new(),
            question: q.into(),
            answer: a.into(),
            model: String::new(),
            reply_to: None,
        };
        let turns = vec![turn("first?", &"x".repeat(900)), turn("second?", "short")];
        let all = conversation(&turns, usize::MAX);
        assert!(all.starts_with("Q: first?") && all.contains("Q: second?"));
        assert!(all.contains(&"x".repeat(900)), "no clipping without a budget");
        let tight = conversation(&turns, 100);
        assert!(!tight.contains("first?") && tight.contains("second?"));
        let clipped = conversation(&turns, 2000);
        assert!(clipped.contains("first?") && !clipped.contains(&"x".repeat(601)));
        assert_eq!(clip("héllo", 2), "hé…");
    }

    #[test]
    fn full_transcript_groups_speaker_turns() {
        let store = Store::create_in_memory(&meta()).unwrap();
        store
            .insert_segment(&seg(0, 0.0, 4.0, "We cache the KV blocks."))
            .unwrap();
        store
            .insert_segment(&seg(0, 4.0, 8.0, "Paging keeps them small."))
            .unwrap();
        store
            .insert_segment(&seg(1, 8.0, 12.0, "How big is a block?"))
            .unwrap();
        store
            .insert_segment(&seg(0, 40.0, 44.0, "Sixteen tokens per block."))
            .unwrap();
        let speakers = SpeakerNames::load(&store).unwrap();
        let t = full_transcript(&store, &speakers).unwrap();
        // Consecutive segments of one speaker are joined into one line.
        assert!(t.contains("[00:00] S0: We cache the KV blocks. Paging keeps them small."));
        assert!(t.contains("[00:08] S1: How big is a block?"));
        // A gap > 30 s starts a new line even for the same speaker.
        assert!(t.contains("[00:40] S0: Sixteen tokens per block."));
    }

    /// A session with a transcript, one local claim, one old local question and a mark.
    fn session() -> Store {
        let mut s = Store::create_in_memory(&meta()).unwrap();
        let a = s.insert_segment(&seg(0, 0.0, 4.0, "We cache the KV blocks.")).unwrap();
        let w = s.insert_window(0.0, 4.0, a, a).unwrap();
        s.store_window_result(
            w,
            "Caching",
            &[
                item(w, "claim", "Blocks are cached.", vec![a], 0.7),
                item(w, "question", "How big is a block?", vec![a], 0.5),
            ],
        )
        .unwrap();
        s.add_mark(2.0, "look this up").unwrap();
        s.set_manual_notes("About KV caches.").unwrap();
        s
    }

    #[test]
    fn claude_gets_everything_but_the_old_questions() {
        let store = session();
        store.add_qa("What is paged?", "The blocks.", "claude-opus-5-5", None).unwrap();
        let qa = store.qa().unwrap();
        let previous = json!({"organized": "Earlier account."});
        let input = cloud_input(&store, None, &qa, Some(&previous)).unwrap();
        assert!(input.starts_with("Talk: Test session\n"));
        assert!(input.contains("[00:00] S0: We cache the KV blocks."));
        assert!(input.contains("[00:02] look this up"));
        assert!(input.contains("About KV caches."));
        assert!(input.contains("Blocks are cached."));
        assert!(!input.contains("How big is a block?"), "old questions stay out");
        assert!(input.contains("Earlier account."));
        assert!(input.contains("Q: What is paged?"));
    }

    #[test]
    fn claude_needs_no_digest() {
        let store = Store::create_in_memory(&meta()).unwrap();
        store.insert_segment(&seg(0, 0.0, 4.0, "We cache the KV blocks.")).unwrap();
        let input = cloud_input(&store, None, &[], None).unwrap();
        assert!(input.contains("We cache the KV blocks."));
        assert!(!input.contains("Running summary"));
        assert!(!input.contains("Claims and quotes"));
    }

    #[test]
    fn claudes_report_is_capped_and_teaches_speakers() {
        let dir = tempfile::tempdir().unwrap();
        let q = |i: usize| json!({"text": format!("Q{i}?"), "to": "S0", "at": "00:01", "why": "w"});
        let answer = json!({
            "organized": "The whole talk.",
            "summary": "Short.",
            "questions": [q(1), q(2), q(3), q(4), q(5), q(6)],
            "key_points": [{"text": "Point.", "at": "00:01", "source": "transcript"}],
            "quotes": [{"text": "Cache it.", "who": "S0", "at": "00:01"}],
            "explanations": [],
            "follow_ups": [],
            "speakers": [{"slot": 0, "name": "Ada"}, {"slot": 9, "name": "Nobody"}],
            "corrections": [],
        });
        let (url, seen) = mock_api(vec![reply(&answer.to_string())]);
        let client = client_for(&url, dir.path());
        let store = session();
        let pass = claude_call(&client, &store, "input").unwrap();
        assert!(pass.written_by.contains("claude-opus-5-5"));
        assert_eq!(seen.lock().unwrap()[0]["messages"][0]["content"], "input");
        let f = build_report(&pass.out, &pass.written_by, 2);
        assert_eq!(f["organized"], "The whole talk.");
        assert_eq!(f["summary"], "Short.", "both are kept");
        assert_eq!(f["questions"].as_array().unwrap().len(), 4);
        assert_eq!(f["quotes"][0]["who"], "S0");
        assert_eq!(f["qa_turns"], 2);
        assert!(f.get("speakers").is_none() && f.get("corrections").is_none());

        store.set_speaker(1, "Grace").unwrap();
        learn_from_report(&Config::default(), &store, &pass.out).unwrap();
        let speakers = store.speakers().unwrap();
        let name = |slot: usize| {
            speakers
                .iter()
                .find(|s| s.slot == slot)
                .and_then(|s| s.name.clone())
        };
        assert_eq!(name(0).as_deref(), Some("Ada"));
        assert_eq!(name(9), None, "slot 9 never spoke");
        assert_eq!(name(1).as_deref(), Some("Grace"));
    }

    #[test]
    fn a_name_set_by_hand_stays() {
        let store = session();
        store.set_speaker(0, "Grace").unwrap();
        let out = json!({"speakers": [{"slot": 0, "name": "Ada"}]});
        learn_from_report(&Config::default(), &store, &out).unwrap();
        assert_eq!(store.speakers().unwrap()[0].name.as_deref(), Some("Grace"));
    }

    #[test]
    fn corrections_reach_the_course_preset() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.storage.courses_dir = dir.path().to_path_buf();
        Course {
            slug: "kv".into(),
            title: "KV".into(),
            ..Default::default()
        }
        .save(&cfg)
        .unwrap();
        let mut m = meta();
        m.course = Some("kv".into());
        let store = Store::create_in_memory(&m).unwrap();
        store.insert_segment(&seg(0, 0.0, 4.0, "We run kubernetis here.")).unwrap();
        let out = json!({"corrections": [
            {"heard": "kubernetis", "intended": "Kubernetes", "confidence": 0.95},
            {"heard": "absent", "intended": "Nothing", "confidence": 0.95},
        ]});
        learn_from_report(&cfg, &store, &out).unwrap();
        let words = Course::load(&cfg, "kv").unwrap().unwrap().words();
        assert!(words.iter().any(|w| w == "Kubernetes"), "{words:?}");
        assert!(!words.iter().any(|w| w == "Nothing"), "not in the transcript");
    }

    #[test]
    fn the_local_report_keeps_only_real_quotes_and_no_questions() {
        let out = json!({
            "summary": "A local account.",
            "key_points": [],
            "explanations": [],
            "keep_quotes": known_ids(&json!([1, 2, 99]), &[1, 2]),
            "follow_ups": [],
        });
        let f = build_report(&out, "local", 0);
        assert_eq!(f["summary"], "A local account.");
        assert!(f.get("organized").is_none());
        assert_eq!(f["keep_quotes"], json!([1, 2]));
        assert!(f.get("questions").is_none());
    }
}
