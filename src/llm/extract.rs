//! Per-window schema extraction: prompt, JSON schema and response types.
//!
//! The model never writes quotes. It points at transcript segments by id (`segs: [first,
//! last]`); the app copies the verbatim text from the store.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{LlamaClient, Timings};
use crate::fmt_ts;
use crate::store::{SegmentRow, SpeakerRow};

/// Static instructions; identical for every window so llama-server can reuse its KV cache.
pub const SYSTEM_PROMPT: &str = "\
You extract structured notes from a window of a live talk, panel or round-table transcript.

Each transcript line looks like `#<id> [mm:ss] S<n>: <text>`, where <id> is the segment id and \
S<n> is a diarized speaker slot. The transcript comes from speech recognition and may contain errors.

Return JSON only, following the schema:
- summary_line: one plain sentence (max 25 words) saying what this window is about.
- claims: substantive statements a speaker makes (findings, numbers, opinions, announcements, \
recommendations). Skip filler, greetings and logistics. Rewrite each as one short, self-contained \
sentence in English.
- asks: things a speaker is looking for or invites the audience to help with (collaborators, \
hires, data, feedback, users, funding, open problems).
- quote_spans: at most 3 passages worth quoting word for word; give only their segment ids and why.
- speaker_intros: when someone states a speaker's name (\"I'm X from Y\", \"over to you, Z\"), \
the slot of the person named and their name. Only use names said in the transcript.
- importance: 0.0 to 1.0, how much a well-informed attendee would want to remember this item \
(0.2 routine, 0.5 useful, 0.8+ key insight or rare opportunity).
- segs: [first_id, last_id], the segment ids that support the item. Use only ids from the transcript.
- slot: the speaker slot number (n from S<n>) who said it.

Return empty arrays when nothing qualifies. Be concise.";

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct Extraction {
    #[serde(default)]
    pub summary_line: String,
    #[serde(default)]
    pub claims: Vec<Statement>,
    #[serde(default)]
    pub asks: Vec<Statement>,
    #[serde(default)]
    pub quote_spans: Vec<QuoteSpan>,
    #[serde(default)]
    pub speaker_intros: Vec<SpeakerIntro>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Statement {
    pub text: String,
    #[serde(default)]
    pub slot: Option<i64>,
    pub segs: Vec<i64>,
    #[serde(default)]
    pub importance: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct QuoteSpan {
    pub segs: Vec<i64>,
    #[serde(default)]
    pub why: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct SpeakerIntro {
    pub slot: i64,
    pub name: String,
    #[serde(default)]
    pub segs: Vec<i64>,
}

/// JSON schema enforced by llama-server's grammar sampler. Key order is kept (summary
/// first) and every string is length-capped so a degenerate generation cannot run on
/// until `max_tokens`.
pub fn schema() -> Value {
    let text = |max: usize| json!({"type": "string", "maxLength": max});
    let segs = json!({"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2});
    let statement = json!({
        "type": "object",
        "properties": {
            "text": text(220),
            "slot": {"type": "integer"},
            "segs": segs,
            "importance": {"type": "number"},
        },
        "required": ["text", "slot", "segs", "importance"],
        "additionalProperties": false,
    });
    json!({
        "type": "object",
        "properties": {
            "summary_line": text(200),
            "claims": {"type": "array", "items": statement, "maxItems": 6},
            "asks": {"type": "array", "items": statement, "maxItems": 4},
            "quote_spans": {"type": "array", "maxItems": 3, "items": {
                "type": "object",
                "properties": {"segs": segs, "why": text(120)},
                "required": ["segs", "why"],
                "additionalProperties": false,
            }},
            "speaker_intros": {"type": "array", "maxItems": 4, "items": {
                "type": "object",
                "properties": {"slot": {"type": "integer"}, "name": text(60), "segs": segs},
                "required": ["slot", "name", "segs"],
                "additionalProperties": false,
            }},
        },
        "required": ["summary_line", "claims", "asks", "quote_spans", "speaker_intros"],
        "additionalProperties": false,
    })
}

/// Render a window's segments (plus known and expected speaker names) as the user
/// message. Everything session-specific goes here, so the system prompt stays cacheable.
pub fn window_prompt(
    segments: &[SegmentRow],
    speakers: &[SpeakerRow],
    expected: &[String],
) -> String {
    let mut out = String::new();
    let named: Vec<String> = speakers
        .iter()
        .filter_map(|s| s.name.as_ref().map(|n| format!("S{}={n}", s.slot)))
        .collect();
    if !named.is_empty() {
        out.push_str(&format!("Known speakers: {}\n", named.join(", ")));
    }
    if !expected.is_empty() {
        out.push_str(&format!(
            "Expected speakers (from the agenda; use these spellings): {}\n",
            expected.join(", ")
        ));
    }
    if !out.is_empty() {
        out.push('\n');
    }
    out.push_str("Transcript:\n");
    for s in segments {
        out.push_str(&format!(
            "#{} [{}] S{}: {}\n",
            s.id,
            fmt_ts(s.t_start),
            s.slot,
            s.text
        ));
    }
    out
}

pub fn parse(content: &str) -> Result<Extraction> {
    // Tolerate code fences or leading prose in case the grammar was not applied.
    let start = content.find('{').context("no JSON object in LLM output")?;
    let end = content.rfind('}').context("no JSON object in LLM output")?;
    serde_json::from_str(&content[start..=end]).context("LLM output does not match the schema")
}

/// Extract one window, retrying once on transport or parse errors.
pub fn extract_window(
    client: &LlamaClient,
    segments: &[SegmentRow],
    speakers: &[SpeakerRow],
    expected: &[String],
) -> Result<(Extraction, Timings)> {
    let user = window_prompt(segments, speakers, expected);
    let schema = schema();
    let attempt = || -> Result<(Extraction, Timings)> {
        let c = client.complete_json(SYSTEM_PROMPT, &user, &schema)?;
        tracing::debug!("LLM output ({}): {}", c.finish_reason, c.content);
        if c.finish_reason == "length" {
            bail!(
                "output truncated at max_tokens ({} tokens)",
                c.timings.predicted_n
            );
        }
        Ok((parse(&c.content)?, c.timings))
    };
    attempt().or_else(|e| {
        tracing::warn!("extraction failed, retrying once: {e:#}");
        attempt()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_schema_output() {
        let raw = r#"{"summary_line":"Panel on inference costs.",
            "claims":[{"text":"Speculative decoding halves latency.","slot":1,"segs":[12,13],"importance":0.8}],
            "asks":[{"text":"Looking for Rust engineers.","slot":2,"segs":[15,15],"importance":0.6}],
            "quote_spans":[{"segs":[12,12],"why":"crisp"}],
            "speaker_intros":[{"slot":1,"name":"Ada Lovelace","segs":[10,10]}]}"#;
        let e = parse(raw).unwrap();
        assert_eq!(e.claims[0].segs, vec![12, 13]);
        assert_eq!(e.asks[0].slot, Some(2));
        assert_eq!(e.speaker_intros[0].name, "Ada Lovelace");
    }

    #[test]
    fn parses_fenced_output_and_missing_arrays() {
        let e = parse("```json\n{\"summary_line\": \"x\"}\n```").unwrap();
        assert_eq!(e.summary_line, "x");
        assert!(e.claims.is_empty());
        assert!(parse("sorry, no").is_err());
    }

    #[test]
    fn prompt_lists_segments_and_names() {
        let segs = vec![SegmentRow {
            id: 7,
            slot: 1,
            t_start: 83.4,
            t_end: 86.0,
            text: "Hello.".into(),
            overlap: false,
        }];
        let spk = vec![SpeakerRow {
            slot: 1,
            name: Some("Ada".into()),
            confidence: 0.7,
            source: None,
        }];
        let p = window_prompt(&segs, &spk, &["Ada Lovelace".into()]);
        assert!(p.contains("Known speakers: S1=Ada\nExpected speakers"));
        assert!(p.contains("#7 [01:23] S1: Hello."));
    }

    #[test]
    fn schema_is_valid_json_object() {
        let s = schema();
        assert_eq!(s["type"], "object");
        assert_eq!(s["required"].as_array().unwrap().len(), 5);
        let keys: Vec<&String> = s["properties"].as_object().unwrap().keys().collect();
        assert_eq!(keys[0], "summary_line", "summary is generated first");
    }
}
