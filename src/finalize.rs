//! The final pass: reconcile the curated summary, the digest's quotes, claims and
//! questions, and the user's manual notes into the finalized report.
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

use crate::cloud::session_call;
use crate::config::Config;
use crate::fmt_ts;
use crate::llm::{JsonModel, LlamaClient};
use crate::report;
use crate::store::{QaRow, Store};

const SYSTEM: &str = "\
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
from the full transcript. Treat the conversation as feedback on the report: fix what it \
showed to be wrong, missing or unclear. Where the attendee's claims and the answers \
disagree, the answers (checked against the transcript) win. Do not retell the \
conversation: fold in what changes the account of the talk, and put the explanations \
that proved necessary in `explanations`.

Return JSON only.";

/// Claude's output cap for the final pass (thinking included).
const CLOUD_MAX_TOKENS: u32 = 16_000;
const LOCAL_MAX_TOKENS: u32 = 3_500;
/// Characters of follow-up conversation the local LLM gets (its context is small).
const LOCAL_CONVERSATION_CHARS: usize = 4_000;

/// Run the final reconciliation on `db` and rewrite its Markdown report.
/// `notes` (when given) replaces the stored manual notes first. Runs on Claude when
/// `use_cloud` and Claude is the chosen model; on the local LLM otherwise, or when
/// Claude cannot be reached (the result then carries a `warning`).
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
    let mut user = String::new();
    user.push_str("Curated summary:\n");
    user.push_str(&summary);
    user.push_str("\n\nRecorded items:\n");
    for it in &candidates {
        let who = it
            .slot
            .map(|s| speakers.label(s))
            .unwrap_or_else(|| "?".into());
        let kept = if it.escalated { " (kept by the attendee)" } else { "" };
        user.push_str(&format!(
            "#{} ({}): [{}] {}: {}{}\n",
            it.id,
            it.kind,
            fmt_ts(it.spans.t0),
            who,
            it.text,
            kept
        ));
    }
    user.push_str("\nManual notes of the attendee (unverified, may be inaccurate):\n");
    user.push_str(if manual.trim().is_empty() {
        "(none)"
    } else {
        manual.trim()
    });
    user.push('\n');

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

    let ((out, written_by), warning) = crate::cloud::with_fallback(
        cfg,
        use_cloud,
        |c| {
            let input = format!("{user}{}", follow_up(usize::MAX));
            let r = session_call(c, &store, "finalize", SYSTEM, &input, &schema(), CLOUD_MAX_TOKENS)?;
            Ok((r.value, format!("{} (effort {})", r.model, c.effective().effort)))
        },
        || {
            let c = LlamaClient::connect(&cfg.llm)?;
            let input = format!("{user}{}", follow_up(LOCAL_CONVERSATION_CHARS));
            let v = c.json("finalize", SYSTEM, &input, &schema(), LOCAL_MAX_TOKENS)?;
            Ok((v, local_name(&c)))
        },
    )?;
    tracing::info!("finalized with {written_by}");

    let valid_ids = |v: &Value| -> Vec<i64> {
        v.as_array()
            .into_iter()
            .flatten()
            .filter_map(|id| id.as_i64())
            .filter(|id| candidates.iter().any(|it| it.id == *id))
            .collect()
    };
    let final_json = json!({
        "summary": out["summary"].as_str().unwrap_or_default(),
        "key_points": out["key_points"].as_array().cloned().unwrap_or_default(),
        "explanations": out["explanations"].as_array().cloned().unwrap_or_default(),
        "keep_quotes": valid_ids(&out["keep_quotes"]),
        "keep_questions": valid_ids(&out["keep_questions"]),
        "follow_ups": out["follow_ups"].as_array().cloned().unwrap_or_default(),
        "written_by": written_by,
        // Follow-up turns folded in; later ones call for another pass.
        "qa_turns": qa.len(),
    });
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

/// The local LLM as named in a report: the model llama-server serves, if it says.
pub fn local_name(c: &LlamaClient) -> String {
    c.served_model()
        .map_or_else(|| "the local LLM".into(), |m| format!("{m} (local)"))
}

/// A final report as plain text, for prompts: summary, key points, explanations,
/// follow-ups.
pub fn report_text(f: &Value) -> String {
    let mut s = String::new();
    s.push_str(f["summary"].as_str().unwrap_or_default());
    s.push('\n');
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

fn schema() -> Value {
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
    fn schema_is_strict_object() {
        let s = schema();
        assert_eq!(s["type"], "object");
        assert_eq!(s["properties"]["key_points"]["maxItems"], 8);
        assert_eq!(
            s["properties"]["key_points"]["items"]["properties"]["source"]["enum"],
            json!(["transcript", "notes"])
        );
        assert!(s["required"].as_array().unwrap().contains(&json!("explanations")));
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
}
