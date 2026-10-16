//! Curated digests: every ~10 minutes the LLM folds the new transcript into a running
//! summary and emits at most two notable quotes, claims and questions. Zero of each is a
//! good answer; filler is the failure mode this replaces.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{LlamaClient, Timings};
use crate::fmt_ts;
use crate::store::{SegmentRow, SpeakerRow};

pub use super::extract::{QuoteSpan, SpeakerIntro, Statement};

/// Static instructions; identical for every digest so llama-server can reuse its KV cache.
pub const SYSTEM_PROMPT: &str = "\
You are the curator of notes for a live talk, panel or round table. Roughly every ten \
minutes you receive the previous curated summary and the new part of the transcript. Your \
job: update the summary, and surface only what is genuinely worth remembering.

Each transcript line looks like `#<id> [mm:ss] S<n>: <text>`, where <id> is the segment id \
and S<n> a diarized speaker slot. The transcript comes from speech recognition and may \
contain errors.

Return JSON only, following the schema:
- summary: the updated curated summary of the whole talk so far (max 180 words, plain \
prose, no bullet characters). Fold in the new material; keep what still matters, drop \
what is superseded. This summary replaces the previous one.
- claims: at most 2 substantive statements from this stretch that a well-informed \
attendee would regret missing (findings, numbers, decisions, strong opinions). \
Rewrite each as one short, self-contained English sentence. Return [] when nothing \
qualifies — most stretches do not.
- questions: at most 2 questions worth asking a speaker, based on this stretch. Return \
[] when none arise naturally.
- quote_spans: at most 2 passages genuinely worth quoting word for word (a crisp or \
surprising formulation, not just an important fact). Give only their segment ids and \
why. Return [] when none qualify.
- speaker_intros: when someone states a speaker's name (\"I'm X from Y\", \"over to you, \
Z\"), the slot of the person named and their name. Only names said in the transcript.
- importance: 0.0 to 1.0, how much a well-informed attendee would want to remember this \
item (0.5 useful, 0.8+ key insight).
- segs: [first_id, last_id], the segment ids that support the item. Use only ids from \
the transcript.
- slot: the speaker slot number (n from S<n>) who said it.

Be selective. Silence (empty arrays) is better than noise.";

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct Digest {
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub claims: Vec<Statement>,
    #[serde(default)]
    pub questions: Vec<Statement>,
    #[serde(default)]
    pub quote_spans: Vec<QuoteSpan>,
    #[serde(default)]
    pub speaker_intros: Vec<SpeakerIntro>,
}

/// JSON schema enforced by llama-server's grammar sampler. Summary first; every string
/// length-capped so a degenerate generation cannot run on until `max_tokens`.
pub fn schema() -> Value {
    let text = |max: usize| json!({"type": "string", "maxLength": max});
    let segs = json!({"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2});
    let statement = json!({
        "type": "object",
        "properties": {
            "text": text(240),
            "slot": {"type": "integer"},
            "segs": segs,
            "importance": {"type": "number"},
        },
        "required": ["text", "segs", "importance"],
        "additionalProperties": false,
    });
    json!({
        "type": "object",
        "properties": {
            "summary": text(1400),
            "claims": {"type": "array", "items": statement, "maxItems": 2},
            "questions": {"type": "array", "items": statement, "maxItems": 2},
            "quote_spans": {"type": "array", "maxItems": 2, "items": {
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
        "required": ["summary", "claims", "questions", "quote_spans", "speaker_intros"],
        "additionalProperties": false,
    })
}

/// Render the digest's user message: previous summary plus the new transcript.
pub fn digest_prompt(
    prev_summary: &str,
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
    let first = segments.first();
    let last = segments.last();
    out.push_str(&format!(
        "\nPrevious summary:\n{}\n",
        if prev_summary.is_empty() {
            "(none yet; this is the start of the talk)"
        } else {
            prev_summary
        }
    ));
    out.push_str(&format!(
        "\nNew transcript, {}–{}:\n",
        first.map_or("?".into(), |s| fmt_ts(s.t_start)),
        last.map_or("?".into(), |s| fmt_ts(s.t_end))
    ));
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

pub fn parse(content: &str) -> Result<Digest> {
    let start = content.find('{').context("no JSON object in LLM output")?;
    let end = content.rfind('}').context("no JSON object in LLM output")?;
    serde_json::from_str(&content[start..=end]).context("LLM output does not match the schema")
}

/// Run one digest, retrying once on transport or parse errors.
pub fn run_digest(
    client: &LlamaClient,
    prev_summary: &str,
    segments: &[SegmentRow],
    speakers: &[SpeakerRow],
    expected: &[String],
) -> Result<(Digest, Timings)> {
    let user = digest_prompt(prev_summary, segments, speakers, expected);
    let schema = schema();
    let attempt = || -> Result<(Digest, Timings)> {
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
        tracing::warn!("digest failed, retrying once: {e:#}");
        attempt()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_digest_output() {
        let raw = r#"{"summary":"Panel on local-first AI; costs discussed.",
            "claims":[{"text":"Speculative decoding halves latency.","slot":1,"segs":[12,13],"importance":0.8}],
            "questions":[{"text":"Does that hold on iGPUs?","segs":[14,14],"importance":0.6}],
            "quote_spans":[],"speaker_intros":[]}"#;
        let d = parse(raw).unwrap();
        assert!(d.summary.starts_with("Panel"));
        assert_eq!(d.claims.len(), 1);
        assert_eq!(d.questions[0].slot, None);
        assert!(d.quote_spans.is_empty());
    }

    #[test]
    fn empty_digest_is_valid() {
        let d = parse("{\"summary\":\"Nothing new.\"}").unwrap();
        assert_eq!(d.summary, "Nothing new.");
        assert!(d.claims.is_empty() && d.questions.is_empty());
    }

    #[test]
    fn schema_caps_items_at_two() {
        let s = schema();
        assert_eq!(s["properties"]["claims"]["maxItems"], 2);
        assert_eq!(s["properties"]["questions"]["maxItems"], 2);
        assert_eq!(s["properties"]["quote_spans"]["maxItems"], 2);
        let keys: Vec<&String> = s["properties"].as_object().unwrap().keys().collect();
        assert_eq!(keys[0], "summary", "summary is generated first");
    }

    #[test]
    fn prompt_carries_summary_and_segments() {
        let segs = vec![SegmentRow {
            id: 9,
            slot: 0,
            t_start: 60.0,
            t_end: 63.0,
            text: "Hello again.".into(),
            overlap: false,
        }];
        let p = digest_prompt("First ten minutes: intro.", &segs, &[], &["Ada".into()]);
        assert!(p.contains("Previous summary:\nFirst ten minutes: intro."));
        assert!(p.contains("Expected speakers"));
        assert!(p.contains("#9 [01:00] S0: Hello again."));
    }
}
