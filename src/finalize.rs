//! The final pass: reconcile the curated summary, the digest's quotes, claims and
//! questions, and the user's manual notes into the finalized report.
//!
//! Manual notes are written from memory during or after the talk; they may be incomplete
//! or wrong. The model is told to treat them as hints and reconcile them against the
//! transcript-derived material, never to let them override it.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::cloud::CloudClient;
use crate::config::Config;
use crate::fmt_ts;
use crate::llm::LlamaClient;
use crate::llm::JsonModel;
use crate::report;
use crate::store::Store;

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
- keep_quotes: the ids of the recorded quotes worth keeping in the final report.
- keep_questions: the ids of the questions still worth asking or following up on.
- follow_ups: concrete next steps for the attendee (people to contact, things to read, \
send, or try). [] when none.

Return JSON only.";

/// Run the final reconciliation on `db` and rewrite its Markdown report.
/// `notes` (when given) replaces the stored manual notes first.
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

    let model: Box<dyn JsonModel> = match (use_cloud, CloudClient::from_config(cfg)?) {
        (true, Some(c)) => Box::new(c),
        _ => {
            let c = LlamaClient::new(&cfg.llm)?;
            if !c.healthy() {
                bail!(
                    "neither Claude credentials nor a reachable llama-server at {}; \
                     start it with scripts/start-servers.sh",
                    cfg.llm.url
                );
            }
            Box::new(c)
        }
    };
    tracing::info!("finalizing with {}", model.describe());
    let out = model.json("finalize", SYSTEM, &user, &schema(), 3000)?;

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
        "keep_quotes": valid_ids(&out["keep_quotes"]),
        "keep_questions": valid_ids(&out["keep_questions"]),
        "follow_ups": out["follow_ups"].as_array().cloned().unwrap_or_default(),
        "written_by": model.describe(),
    });
    store.set_final_report(&final_json)?;
    let path = db.with_extension("md");
    std::fs::write(&path, report::render(&store)?)
        .with_context(|| format!("writing {}", path.display()))?;
    tracing::info!("final report written; Markdown at {}", path.display());
    Ok(final_json)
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
            "keep_quotes": {"type": "array", "items": {"type": "integer"}, "maxItems": 8},
            "keep_questions": {"type": "array", "items": {"type": "integer"}, "maxItems": 8},
            "follow_ups": {"type": "array", "items": text(200), "maxItems": 8},
        },
        "required": ["summary", "key_points", "keep_quotes", "keep_questions", "follow_ups"],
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
    }
}
