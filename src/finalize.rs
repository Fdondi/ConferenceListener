//! The closing pass: organize the full talk into the final report.
//!
//! The cloud model receives the complete transcript plus the curated running summary
//! and produces the **organized talk** — the full account of what was said, cleaned up
//! (fillers removed, structure added) with minimal loss of information. This is NOT a
//! summary: it covers everything. The local LLM is only a last resort (no cloud
//! credentials, API unreachable, or cloud disabled): its context is too small for the
//! full transcript, so it works from the summary and items alone and writes a
//! condensed report in the old summary shape.
//!
//! Manual notes are written from memory during or after the talk; they may be incomplete
//! or wrong. The model is told to treat them as hints and reconcile them against the
//! transcript-derived material, never to let them override it.
//!
//! After the follow-up conversation (`ask`), finalizing again updates the report with
//! it: the previous report and the conversation are added to the input, and the
//! explanations the attendee needed become part of the report.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::cloud::{CloudClient, is_unreachable, session_call};
use crate::config::Config;
use crate::fmt_ts;
use crate::llm::{JsonModel, LlamaClient};
use crate::report;
use crate::store::{QaRow, Store};

/// Cloud prompt: the full transcript goes in, the organized talk comes out.
const SYSTEM: &str = "\
You close out the notes for a talk that has ended. You receive: the full transcript \
(speaker-attributed and timestamped), the curated running summary written while it \
happened, the notable quotes, claims and questions that were recorded (each with an \
id and timestamp), and the attendee's own manual notes.

Your main job: write the organized talk — the complete account of what was said, \
cleaned up and structured. This is NOT a summary. Rules for `organized`:
- Cover everything that was said: every fact, number, name, argument and point. \
Minimal loss of information.
- Remove filler words and false starts (eemh, uhm, repeated words, \"let me think\", \
\"so basically\" when it adds nothing). Fix obvious transcription errors when the \
context makes the intended word unambiguous.
- Add structure: group related points into paragraphs, add short section headings \
(## …) where the talk naturally changes topic. Keep the speaker attribution and \
timestamps ([mm:ss] Name: …) so moments can still be cited.
- Improve clarity: fix run-on sentences, make pronouns clear, but do not change the \
meaning or add interpretation.
- The result reads like a well-written account of the talk: complete, structured, \
clean — not a transcript with the ums removed, and not a summary.

Then, from the same material:
- key_points: 3–8 points worth remembering, each one sentence. `item_ids` links a point \
to the recorded items it comes from (use their ids; [] when it comes from the notes \
alone). `source` is \"transcript\" or \"notes\".
- explanations: background the attendee needed explained to follow the talk: the \
concepts, terms or steps the follow-up conversation (below) had to explain. Each has a \
short `topic` and a self-contained `text` of 2–4 sentences. [] when there is no \
conversation or nothing in it needed explaining.
- keep_quotes: the ids of the recorded quotes worth keeping in the final report.
- keep_questions: the ids of the questions still worth asking or following up on.
- follow_ups: concrete next steps for the attendee (people to contact, things to read, \
send, or try). [] when none.

Manual notes were written from memory and may be inaccurate or garbled: treat them as \
hints, reconcile them against the transcript-derived material, and never let them \
override what was recorded. Do not weight the manual notes more than the recorded \
material.

The input may end with the previous version of this report and a follow-up \
conversation: the attendee read that version and asked questions, which were answered \
from the full transcript. Treat the conversation as feedback on the report: fix what \
it showed to be wrong, missing or unclear. Where the attendee's claims and the answers \
disagree, the answers (checked against the transcript) win. Do not retell the \
conversation: fold in what changes the account of the talk, and put the explanations \
that proved necessary in `explanations`.

Return JSON only.";

/// Local fallback prompt (no full transcript — the context is too small). Produces
/// the old summary-shaped report.
const LOCAL_SYSTEM: &str = "\
You finalize the notes for a talk that has ended. You receive: the curated running \
summary written while it happened, the notable quotes, claims and questions that were \
recorded (each with an id and timestamp), and the attendee's own manual notes.

Write the final, reconciled report. Rules:
- summary: the definitive account of the talk (max 250 words, plain prose). Fold the \
manual notes into it where they add anything, but reconcile: the transcript-derived \
material is authoritative; the manual notes were written from memory and may be \
inaccurate or garbled, so never let them override what was recorded. Do not weight the \
manual notes more than the recorded material.
- key_points: 3–8 points worth remembering, each one sentence. `item_ids` links a point \
to the recorded items it comes from (use their ids; [] when it comes from the notes \
alone). `source` is \"transcript\" or \"notes\".
- explanations: background the attendee needed explained to follow the talk: the \
concepts, terms or steps the follow-up conversation (below) had to explain. Each has a \
short `topic` and a self-contained `text` of 2–4 sentences. [] when there is no \
conversation or nothing in it needed explaining.
- keep_quotes: the ids of the recorded quotes worth keeping in the final report.
- keep_questions: the ids of the questions still worth asking or following up on.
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

/// Run the final reconciliation on `db` and rewrite its Markdown report.
/// `notes` (when given) replaces the stored manual notes first.
///
/// Cloud first, always: the cloud model gets the full transcript and writes the
/// organized talk. The local LLM runs only when the cloud is not an option — no
/// credentials, cloud disabled, or the API unreachable — and then works from the
/// summary and items alone (its context is too small for the full transcript).
pub fn finalize(cfg: &Config, db: &Path, notes: Option<&str>, use_cloud: bool) -> Result<Value> {
    let store = Store::open(db)?;
    if let Some(n) = notes {
        store.set_manual_notes(n)?;
    }
    let summary = store.latest_summary()?.unwrap_or_default();
    let manual = store.manual_notes()?;
    if summary.is_empty() && manual.trim().is_empty() {
        bail!(
            "nothing to finalize: no digest ran (is the LLM server up?) and there are \
             no manual notes yet"
        );
    }

    let items = store.items()?;
    let candidates: Vec<_> = items
        .iter()
        .filter(|i| matches!(i.kind.as_str(), "claim" | "quote" | "question"))
        .collect();
    let speakers = crate::escalate::SpeakerNames::load(&store)?;

    // Shared input: recorded items + manual notes (both paths get these).
    let mut shared = String::new();
    shared.push_str("Recorded items:\n");
    for it in &candidates {
        let who = it
            .slot
            .map(|s| speakers.label(s))
            .unwrap_or_else(|| "?".into());
        let kept = if it.escalated { " (kept by the attendee)" } else { "" };
        shared.push_str(&format!(
            "#{} ({}): [{}] {}: {}{}\n",
            it.id,
            it.kind,
            fmt_ts(it.spans.t0),
            who,
            it.text,
            kept
        ));
    }
    shared.push_str("\nManual notes of the attendee (unverified, may be inaccurate):\n");
    shared.push_str(if manual.trim().is_empty() {
        "(none)"
    } else {
        manual.trim()
    });
    shared.push('\n');

    let qa = store.qa()?;
    let previous = store.final_report()?;
    let follow_up = |max_chars: usize| -> String {
        if qa.is_empty() {
            return String::new();
        }
        let mut s = String::new();
        if let Some(p) = &previous {
            s.push_str("\nPrevious version of this report:\n");
            s.push_str(&report_text(p));
        }
        s.push_str("\nFollow-up conversation (the attendee's questions, answered from the transcript):\n");
        s.push_str(&conversation(&qa, max_chars));
        s
    };

    // Cloud first: the full transcript + last summary → organized talk.
    // Local only when the cloud is not an option at all.
    let cloud_input = || -> Result<String> {
        let mut user = String::new();
        user.push_str("Curated summary (written during the talk):\n");
        user.push_str(&summary);
        user.push_str("\n\nFull transcript:\n");
        user.push_str(&full_transcript(&store, &speakers)?);
        user.push('\n');
        user.push_str(&shared);
        user.push_str(&follow_up(usize::MAX));
        Ok(user)
    };

    let local_input = || -> String {
        let mut user = String::new();
        user.push_str("Curated summary:\n");
        user.push_str(&summary);
        user.push('\n');
        user.push_str(&shared);
        user.push_str(&follow_up(LOCAL_CONVERSATION_CHARS));
        user
    };

    let (out, written_by, warning) = if use_cloud && cfg.cloud.enabled {
        match CloudClient::from_config_force_cloud(cfg)? {
            Some(c) => match cloud_input() {
                Ok(input) => {
                    let r = session_call(&c, &store, "finalize", SYSTEM, &input, &schema(), CLOUD_MAX_TOKENS)
                        .context("cloud finalize failed");
                    match r {
                        Ok(r) => (
                            r.value,
                            format!("{} (effort {})", r.model, c.effective().effort),
                            None,
                        ),
                        Err(e) if is_unreachable(&e) => {
                            let w = format!(
                                "Claude is unreachable ({}); the local model answered instead",
                                e.root_cause()
                            );
                            tracing::warn!("{w}");
                            (local_call(cfg, &local_input(), &store)?, local_name_for(cfg), Some(w))
                        }
                        Err(e) => return Err(e),
                    }
                }
                Err(e) => return Err(e),
            },
            None => {
                let w = "no Anthropic credentials (set ANTHROPIC_API_KEY in .env); the local \
                         model answered instead"
                    .to_string();
                tracing::warn!("{w}");
                (local_call(cfg, &local_input(), &store)?, local_name_for(cfg), Some(w))
            }
        }
    } else {
        (local_call(cfg, &local_input(), &store)?, local_name_for(cfg), None)
    };
    tracing::info!("finalized with {written_by}");

    let valid_ids = |v: &Value| -> Vec<i64> {
        v.as_array()
            .into_iter()
            .flatten()
            .filter_map(|id| id.as_i64())
            .filter(|id| candidates.iter().any(|it| it.id == *id))
            .collect()
    };
    let mut final_json = json!({
        "key_points": out["key_points"].as_array().cloned().unwrap_or_default(),
        "explanations": out["explanations"].as_array().cloned().unwrap_or_default(),
        "keep_quotes": valid_ids(&out["keep_quotes"]),
        "keep_questions": valid_ids(&out["keep_questions"]),
        "follow_ups": out["follow_ups"].as_array().cloned().unwrap_or_default(),
        "written_by": written_by,
        // Follow-up turns folded in; later ones call for another pass.
        "qa_turns": qa.len(),
    });
    // The cloud writes the organized talk; the local fallback writes a summary.
    if let Some(organized) = out["organized"].as_str().filter(|s| !s.is_empty()) {
        final_json["organized"] = json!(organized);
    } else if let Some(summary) = out["summary"].as_str().filter(|s| !s.is_empty()) {
        final_json["summary"] = json!(summary);
    }
    store.set_final_report(&final_json)?;
    let path = db.with_extension("md");
    std::fs::write(&path, report::render(&store)?)
        .with_context(|| format!("writing {}", path.display()))?;
    if let Err(e) = crate::model_servers::stop_if_autostarted() {
        tracing::warn!("model servers stayed up after finalize: {e:#}");
    }
    tracing::info!("final report written; Markdown at {}", path.display());
    let mut result = final_json;
    if let Some(w) = warning {
        result["warning"] = json!(w);
    }
    Ok(result)
}

/// The local fallback call: summary-shaped report from the summary + items.
fn local_call(cfg: &Config, input: &str, _store: &Store) -> Result<Value> {
    let c = LlamaClient::connect(&cfg.llm)?;
    c.json("finalize", LOCAL_SYSTEM, input, &local_schema(), LOCAL_MAX_TOKENS)
}

/// The local LLM's name as recorded in a report.
fn local_name_for(cfg: &Config) -> String {
    match LlamaClient::connect(&cfg.llm) {
        Ok(c) => local_name(&c),
        Err(_) => "the local LLM".into(),
    }
}

/// The full transcript as "[mm:ss] Name: text" lines, one line per speaker turn
/// (consecutive segments of one speaker joined, cut at ~30 s so timestamps stay useful).
fn full_transcript(store: &Store, speakers: &crate::escalate::SpeakerNames) -> Result<String> {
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

/// A final report as plain text, for prompts: the organized talk (or summary), key
/// points, explanations, follow-ups.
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

/// Cloud schema: `organized` is the main output — the full talk, cleaned up.
fn schema() -> Value {
    let text = |max: usize| json!({"type": "string", "maxLength": max});
    json!({
        "type": "object",
        "properties": {
            "organized": {"type": "string"},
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
            "keep_quotes": {"type": "array", "items": {"type": "integer"}, "maxItems": 8},
            "keep_questions": {"type": "array", "items": {"type": "integer"}, "maxItems": 8},
            "follow_ups": {"type": "array", "items": text(200), "maxItems": 8},
        },
        "required": ["organized", "key_points", "explanations", "keep_quotes", "keep_questions", "follow_ups"],
        "additionalProperties": false,
    })
}

/// Local fallback schema: the old summary shape (no `organized`).
fn local_schema() -> Value {
    let text = |max: usize| json!({"type": "string", "maxLength": max});
    json!({
        "type": "object",
        "properties": {
            "summary": text(2200),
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
            "keep_quotes": {"type": "array", "items": {"type": "integer"}, "maxItems": 8},
            "keep_questions": {"type": "array", "items": {"type": "integer"}, "maxItems": 8},
            "follow_ups": {"type": "array", "items": text(200), "maxItems": 8},
        },
        "required": ["summary", "key_points", "explanations", "keep_quotes", "keep_questions", "follow_ups"],
        "additionalProperties": false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_has_organized_as_required() {
        let s = schema();
        assert_eq!(s["type"], "object");
        assert!(
            s["required"]
                .as_array()
                .unwrap()
                .contains(&json!("organized"))
        );
        assert_eq!(s["properties"]["organized"]["type"], "string");
        assert_eq!(s["properties"]["key_points"]["maxItems"], 8);
        assert_eq!(
            s["properties"]["key_points"]["items"]["properties"]["source"]["enum"],
            json!(["transcript", "notes"])
        );
    }

    #[test]
    fn local_schema_has_summary_not_organized() {
        let s = local_schema();
        assert!(
            s["required"]
                .as_array()
                .unwrap()
                .contains(&json!("summary"))
        );
        assert!(s["properties"].get("organized").is_none());
    }

    #[test]
    fn report_text_prefers_organized_over_summary() {
        let with_org = json!({
            "organized": "The organized talk.",
            "summary": "Old summary.",
            "key_points": [],
            "explanations": [],
            "follow_ups": []
        });
        assert!(report_text(&with_org).starts_with("The organized talk."));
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
        use crate::store::tests::{meta, seg};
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
        let speakers = crate::escalate::SpeakerNames::load(&store).unwrap();
        let t = full_transcript(&store, &speakers).unwrap();
        // Consecutive segments of one speaker are joined into one line.
        assert!(t.contains("[00:00] S0: We cache the KV blocks. Paging keeps them small."));
        assert!(t.contains("[00:08] S1: How big is a block?"));
        // A gap > 30 s starts a new line even for the same speaker.
        assert!(t.contains("[00:40] S0: Sixteen tokens per block."));
    }
}
