//! Curated digests, written by the local LLM when Claude can't be used: every ~10 minutes
//! it reads the current abstract and the new stretch of transcript, and produces two things:
//! `appends`, the stretch's content in full, which grow the running **account** — the full
//! text of the talk shown to the user and never fed back to the model — and `summary`, a
//! new compact **abstract** shown on top, which is the only thing of the earlier talk the
//! model ever sees again. Keeping the abstract as the model's input is what keeps the
//! prompt from growing; the account grows without bound and is never re-emitted by the
//! model, only appended to. The digest also emits at most two notable quotes and claims.
//!
//! Questions worth asking are left to Claude (see `crate::finalize`): a stretch and a
//! small model can't judge them.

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
minutes you receive the current abstract — a short introduction to the talk so far, which \
is ALL you will ever see of the earlier stretches — and the new part of the transcript.

Each transcript line looks like `#<id> [mm:ss] S<n>: <text>`, where <id> is the segment id \
and S<n> a diarized speaker slot. The transcript comes from speech recognition and may \
contain errors.

The request ends with an update line. Return JSON with:
- summary: the complete new abstract, replacing the old one (max 200 words, plain prose, \
no bullet characters). It is shown at the top of the notes and is your only memory of the \
talk so far, so it must orient you and the reader: the topic, the speakers, what has been \
established, and where the talk currently is.
- appends: the new stretch's content in full, as self-contained English prose — every \
concept, fact, number, name and argument the stretch adds, edited for clarity. These \
sentences are appended to the full account of the talk shown to the reader and are never \
shown to you again, so make them self-contained; you cannot see the account itself, so \
use the abstract to avoid duplicating what earlier stretches already added. Remove \
filler (ums, false starts, repeated words, \"let me think\", \"so basically\" when it adds \
nothing) and fix obvious recognition errors. If the speaker was verbose or meandering, \
compact the exposition — but retain 100% of the concepts in full; never drop a point to \
save space.

Then, from this stretch only:
- claims: at most 2 substantive statements from this stretch that a well-informed \
attendee would regret missing (findings, numbers, decisions, strong opinions). \
Rewrite each as one short, self-contained English sentence. Return [] when nothing \
qualifies — most stretches do not.
- quote_spans: at most 2 passages genuinely worth quoting word for word (a crisp or \
surprising formulation, not just an important fact). Give only their segment ids and \
why. Return [] when none qualify.
- speaker_intros: when someone states a speaker's name (\"I'm X from Y\", \"over to you, \
Z\"), the slot of the person named and their name. Only names said in the transcript.
- corrections: at most 4 words the speech recognition clearly got wrong — a name, \
product, method or dataset misspelled in a way the context makes unambiguous — with \
the intended spelling and your confidence (0.0 to 1.0). Only when you are sure; most \
stretches have none, so [] is the common answer.
- importance: 0.0 to 1.0, how much a well-informed attendee would want to remember this \
item (0.5 useful, 0.8+ key insight).
- segs: [first_id, last_id], the segment ids that support the item. Use only ids from \
the new transcript.
- slot: the speaker slot number (n from S<n>) who said it.

Be selective about claims, quotes, intros and corrections — silence (empty arrays) is \
better than noise. Never for `appends`: they carry the stretch's whole content.";

const UPDATE_LINE: &str = "Write the new `summary` (the abstract replaces the old one) and \
`appends` (the stretch's content in full, added to the account you never see again).";

/// A word the speech recognition got wrong, with the spelling it should have been.
/// Confident, grounded corrections are saved into the lesson's course preset, so
/// future lessons in the course transcribe the word right.
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct Correction {
    /// The word as transcribed (the misspelling).
    #[serde(default)]
    pub heard: String,
    /// The intended spelling.
    #[serde(default)]
    pub intended: String,
    /// 0.0–1.0.
    #[serde(default)]
    pub confidence: f64,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct Digest {
    /// The complete new abstract; replaces the previous one (empty keeps it).
    #[serde(default)]
    pub summary: String,
    /// The stretch's content in full, appended to the account (never fed back).
    #[serde(default)]
    pub appends: Vec<String>,
    #[serde(default)]
    pub claims: Vec<Statement>,
    #[serde(default)]
    pub quote_spans: Vec<QuoteSpan>,
    #[serde(default)]
    pub speaker_intros: Vec<SpeakerIntro>,
    #[serde(default)]
    pub corrections: Vec<Correction>,
}

/// The result of applying a digest: the new abstract and the grown account.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Applied {
    pub summary: String,
    pub account: String,
}

/// JSON schema enforced by llama-server's grammar sampler. Every string length-capped so a
/// degenerate generation cannot run on until `max_tokens`; `appends` gets the room, since
/// it carries the stretch's whole content, and `summary` is small (the abstract is bounded).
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
            "appends": {"type": "array", "items": text(700), "maxItems": 12},
            "claims": {"type": "array", "items": statement, "maxItems": 2},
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
            "corrections": {"type": "array", "maxItems": 4, "items": {
                "type": "object",
                "properties": {"heard": text(60), "intended": text(60),
                               "confidence": {"type": "number"}},
                "required": ["heard", "intended", "confidence"],
                "additionalProperties": false,
            }},
        },
        "required": [
            "summary", "appends", "claims", "quote_spans", "speaker_intros", "corrections"
        ],
        "additionalProperties": false,
    })
}

pub fn word_count(s: &str) -> usize {
    s.split_whitespace().count()
}

/// The `#<id> [mm:ss] S<n>: <text>` lines of a stretch.
pub fn stretch_block(segments: &[SegmentRow]) -> String {
    let mut out = String::new();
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

/// How many course-vocabulary words the digest prompt lists (the preset is capped higher).
const VOCAB_IN_PROMPT: usize = 120;

/// Render the digest's user message: the current abstract (the only view of the earlier
/// talk the model gets) and the new transcript. `vocabulary` is the lesson's course
/// preset: the correct spellings of the topic's words, so the model can spot (and report)
/// mistranscriptions of them.
pub fn digest_prompt(
    prev_summary: &str,
    segments: &[SegmentRow],
    speakers: &[SpeakerRow],
    expected: &[String],
    vocabulary: &[String],
) -> String {
    let mut out = String::new();
    out.push_str(UPDATE_LINE);
    out.push_str("\n\n");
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
    if !vocabulary.is_empty() {
        let shown = vocabulary
            .iter()
            .take(VOCAB_IN_PROMPT)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        let more = vocabulary.len().saturating_sub(VOCAB_IN_PROMPT);
        out.push_str(&format!(
            "Course vocabulary (correct spellings of the topic's words): {shown}{}\n",
            if more > 0 { format!(" … (+{more} more)") } else { String::new() }
        ));
    }
    let first = segments.first();
    let last = segments.last();
    out.push_str(&format!(
        "\nCurrent abstract (all you will see of the earlier talk):\n{}\n",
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
    out.push_str(&stretch_block(segments));
    out
}

pub fn parse(content: &str) -> Result<Digest> {
    let start = content.find('{').context("no JSON object in LLM output")?;
    let end = content.rfind('}').context("no JSON object in LLM output")?;
    serde_json::from_str(&content[start..=end]).context("LLM output does not match the schema")
}

/// Apply a digest: `summary` replaces the previous abstract (an empty one keeps it); the
/// appends are joined onto the account, which is never shown to the model again.
pub fn apply(prev_summary: &str, prev_account: &str, d: &Digest) -> Applied {
    let trimmed = d.summary.trim();
    let summary = if trimmed.is_empty() {
        prev_summary.trim().to_string()
    } else {
        trimmed.to_string()
    };
    let mut account = prev_account.trim().to_string();
    for a in &d.appends {
        let a = a.trim();
        if a.is_empty() {
            continue;
        }
        if !account.is_empty() {
            account.push(' ');
        }
        account.push_str(a);
    }
    Applied { summary, account }
}

/// Run one digest, retrying once on transport or parse errors. `prev_summary` is the
/// abstract the model sees; `prev_account` is the full account the appends land on.
#[allow(clippy::too_many_arguments)]
pub fn run_digest(
    client: &LlamaClient,
    prev_summary: &str,
    prev_account: &str,
    segments: &[SegmentRow],
    speakers: &[SpeakerRow],
    expected: &[String],
    vocabulary: &[String],
) -> Result<(Digest, Applied, Timings)> {
    let user = digest_prompt(prev_summary, segments, speakers, expected, vocabulary);
    let schema = schema();
    let attempt = || -> Result<(Digest, Applied, Timings)> {
        let c = client.complete_json(SYSTEM_PROMPT, &user, &schema)?;
        tracing::debug!("LLM output ({}): {}", c.finish_reason, c.content);
        if c.finish_reason == "length" {
            bail!(
                "output truncated at max_tokens ({} tokens)",
                c.timings.predicted_n
            );
        }
        let d = parse(&c.content)?;
        Ok((d.clone(), apply(prev_summary, prev_account, &d), c.timings))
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
    fn parses_digest_and_applies_it_to_abstract_and_account() {
        let raw = r#"{"summary":"Panel on inference costs; three vendors compared.",
            "appends":["The panel moved on to inference costs."],
            "claims":[{"text":"Speculative decoding halves latency.","slot":1,"segs":[12,13],"importance":0.8}],
            "quote_spans":[],"speaker_intros":[],"corrections":[]}"#;
        let d = parse(raw).unwrap();
        let a = apply("Old abstract.", "So far: three vendors compared their models.", &d);
        assert_eq!(a.summary, "Panel on inference costs; three vendors compared.");
        assert_eq!(
            a.account,
            "So far: three vendors compared their models. The panel moved on to inference costs."
        );
    }

    #[test]
    fn empty_summary_keeps_the_old_abstract_and_blank_appends_are_skipped() {
        let d = parse(
            r#"{"summary":"  ","appends":["New point.","","   "],
            "claims":[],"quote_spans":[],"speaker_intros":[],"corrections":[]}"#,
        )
        .unwrap();
        let a = apply("Existing abstract.", "Existing account.", &d);
        assert_eq!(a.summary, "Existing abstract.");
        assert_eq!(a.account, "Existing account. New point.");
    }

    #[test]
    fn old_full_summary_output_still_parses() {
        // Output shape from before the account/abstract split, and before questions moved
        // to Claude: keep it readable.
        let raw = r#"{"summary":"Panel on local-first AI; costs discussed.",
            "claims":[{"text":"Speculative decoding halves latency.","slot":1,"segs":[12,13],"importance":0.8}],
            "questions":[{"text":"Does that hold on iGPUs?","segs":[14,14],"importance":0.6}],
            "quote_spans":[],"speaker_intros":[]}"#;
        let d = parse(raw).unwrap();
        assert_eq!(d.summary, "Panel on local-first AI; costs discussed.");
        assert!(d.appends.is_empty());
        assert_eq!(d.claims.len(), 1);
        assert!(d.quote_spans.is_empty());
    }

    #[test]
    fn schema_covers_abstract_and_appends_and_keeps_caps() {
        let s = schema();
        let keys: Vec<&String> = s["properties"].as_object().unwrap().keys().collect();
        assert_eq!(keys[0], "summary", "the abstract comes first");
        assert_eq!(s["properties"]["appends"]["maxItems"], 12);
        assert_eq!(s["properties"]["claims"]["maxItems"], 2);
        assert_eq!(s["properties"]["quote_spans"]["maxItems"], 2);
        assert!(s["properties"].get("edits").is_none(), "the account is never edited");
        assert!(s["properties"].get("rewrite").is_none(), "no rewrite mode");
        assert!(s["required"].as_array().unwrap().contains(&json!("summary")));
        assert!(s["required"].as_array().unwrap().contains(&json!("appends")));
    }

    #[test]
    fn the_schema_and_the_prompt_ask_for_no_questions() {
        let s = schema();
        assert!(s["properties"].get("questions").is_none());
        assert!(!s["required"].as_array().unwrap().contains(&json!("questions")));
        assert!(!SYSTEM_PROMPT.contains("questions"));
    }

    #[test]
    fn prompt_carries_the_summary_and_new_stretch_only() {
        let segs = vec![SegmentRow {
            id: 9,
            slot: 0,
            t_start: 60.0,
            t_end: 63.0,
            text: "Hello again.".into(),
            overlap: false,
        }];
        let p = digest_prompt(
            "First ten minutes: intro.",
            &segs,
            &[],
            &["Ada".into()],
            &["Kubernetes".into(), "WebGraph".into()],
        );
        let mode_at = p.find("Write the new `summary`").expect("update line");
        let summary_at = p
            .find("Current abstract (all you will see of the earlier talk):\nFirst ten minutes: intro.")
            .expect("abstract");
        let new_at = p.find("#9 [01:00] S0: Hello again.").expect("new transcript");
        assert!(mode_at < summary_at && summary_at < new_at);
        assert!(!p.contains("Transcript stretches"), "no past transcript");
        assert_eq!(p.matches("] S0: ").count(), 1, "only the new stretch");
        assert!(p.contains("Expected speakers"));
        assert!(p.contains("Course vocabulary (correct spellings of the topic's words): Kubernetes, WebGraph"));
    }

    #[test]
    fn the_prompt_marks_the_abstract_as_the_only_view_of_the_past() {
        let p = digest_prompt("", &[], &[], &[], &[]);
        assert!(p.contains("added to the account you never see again"));
        assert!(p.contains("(none yet; this is the start of the talk)"));
        assert!(SYSTEM_PROMPT.contains("ALL you will ever see of the earlier stretches"));
        assert!(SYSTEM_PROMPT.contains("100% of the concepts"));
    }

    #[test]
    fn parses_corrections_and_defaults_them_away() {
        let d = parse(
            r#"{"summary":"","appends":[],
            "claims":[],"quote_spans":[],"speaker_intros":[],
            "corrections":[{"heard":"kubernetis","intended":"Kubernetes","confidence":0.9}]}"#,
        )
        .unwrap();
        assert_eq!(d.corrections.len(), 1);
        assert_eq!(d.corrections[0].heard, "kubernetis");
        assert_eq!(d.corrections[0].intended, "Kubernetes");
        assert!((d.corrections[0].confidence - 0.9).abs() < 1e-12);
        // Output from before corrections existed still parses.
        let old = parse(
            r#"{"summary":"Panel on local-first AI.","claims":[],"questions":[],
            "quote_spans":[],"speaker_intros":[]}"#,
        )
        .unwrap();
        assert!(old.corrections.is_empty());
    }
}
