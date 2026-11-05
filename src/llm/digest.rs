//! Curated digests: every ~10 minutes the LLM updates the running summary and emits at
//! most two notable quotes, claims and questions. The update is usually incremental —
//! sentences to append plus at most a few exact find→replace edits — so only the delta
//! has to be generated; a full new summary is written on compaction (the transcript
//! prefix restarts), when the summary outgrows its word cap, at the start of a talk, or
//! when the model deems the new material reorganizing enough to deserve one.
//!
//! The prompt carries the past transcript stretches as a stable prefix (llama-server
//! reuses their KV cache between digests), capped by `digest.compact_tokens`. The cap
//! rule is deterministic and replayed from the stored digest rows, so resume needs no
//! extra persisted state.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{LlamaClient, Timings};
use crate::fmt_ts;
use crate::store::{SegmentRow, SpeakerRow};

pub use super::extract::{QuoteSpan, SpeakerIntro, Statement};

/// Word cap the summary must stay under (stated in the prompt).
pub const SUMMARY_MAX_WORDS: usize = 180;
/// A materialized summary past this many words forces a full rewrite on the next digest.
pub const SUMMARY_REWRITE_WORDS: usize = 220;

/// Static instructions; identical for every digest so llama-server can reuse its KV cache.
pub const SYSTEM_PROMPT: &str = "\
You are the curator of notes for a live talk, panel or round table. Roughly every ten \
minutes you receive the transcript stretches processed so far, the current curated \
summary, and the new part of the transcript. Your job: keep the summary worth reading, \
and surface only what is genuinely worth remembering.

Each transcript line looks like `#<id> [mm:ss] S<n>: <text>`, where <id> is the segment id \
and S<n> a diarized speaker slot. The transcript comes from speech recognition and may \
contain errors.

The request ends with an update-mode line:
- append mode (the preferred path): `appends` carries one to four short, self-contained \
English sentences covering only what this stretch adds. `edits` are exact find-to-replace \
fixes to the current summary for what this stretch changed about earlier material (a \
corrected name or number, a reopened thread); `find` must be an exact substring of the \
current summary. Do not restate what the summary already says.
- rewrite mode: `summary` carries the complete new summary (max 180 words, plain prose, \
no bullet characters), folding in the new material, keeping what still matters and \
dropping what is superseded. It replaces the previous summary entirely.

On your own, switch to a full rewrite (`rewrite`: true) only when this stretch genuinely \
changes how a significant part of what came before must be presented; otherwise stay in \
append mode.

Then, from this stretch only, return JSON with:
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
- corrections: at most 4 words the speech recognition clearly got wrong — a name, \
product, method or dataset misspelled in a way the context makes unambiguous — with \
the intended spelling and your confidence (0.0 to 1.0). Only when you are sure; most \
stretches have none, so [] is the common answer.
- importance: 0.0 to 1.0, how much a well-informed attendee would want to remember this \
item (0.5 useful, 0.8+ key insight).
- segs: [first_id, last_id], the segment ids that support the item. Use only ids from \
the new transcript.
- slot: the speaker slot number (n from S<n>) who said it.

Be selective. Silence (empty arrays) is better than noise.";

const APPEND_LINE: &str = "Update mode: append. Update the current summary with `appends` \
(and at most a few exact `edits`); a full rewrite only if this stretch genuinely \
reorganizes it.";
const REWRITE_LINE: &str = "Update mode: rewrite. Write the complete new summary \
(max 180 words) in `summary`; leave `appends` and `edits` empty.";

/// One exact find→replace fix to the current summary.
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct Edit {
    #[serde(default)]
    pub find: String,
    #[serde(default)]
    pub replace: String,
}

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
    /// True when the model wrote a complete new summary.
    #[serde(default)]
    pub rewrite: bool,
    /// The full new summary; meaningful only when `rewrite` is true.
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub appends: Vec<String>,
    #[serde(default)]
    pub edits: Vec<Edit>,
    #[serde(default)]
    pub claims: Vec<Statement>,
    #[serde(default)]
    pub questions: Vec<Statement>,
    #[serde(default)]
    pub quote_spans: Vec<QuoteSpan>,
    #[serde(default)]
    pub speaker_intros: Vec<SpeakerIntro>,
    #[serde(default)]
    pub corrections: Vec<Correction>,
}

/// The result of applying a digest to the previous summary.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Applied {
    pub summary: String,
    pub edits_applied: usize,
    pub edits_skipped: usize,
}

/// JSON schema enforced by llama-server's grammar sampler. `rewrite` first so the model
/// commits to a mode before writing; every string length-capped so a degenerate
/// generation cannot run on until `max_tokens`.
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
    let edit = json!({
        "type": "object",
        "properties": {"find": text(160), "replace": text(280)},
        "required": ["find", "replace"],
        "additionalProperties": false,
    });
    json!({
        "type": "object",
        "properties": {
            "rewrite": {"type": "boolean"},
            "summary": text(1400),
            "appends": {"type": "array", "items": text(300), "maxItems": 4},
            "edits": {"type": "array", "items": edit, "maxItems": 3},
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
            "corrections": {"type": "array", "maxItems": 4, "items": {
                "type": "object",
                "properties": {"heard": text(60), "intended": text(60),
                               "confidence": {"type": "number"}},
                "required": ["heard", "intended", "confidence"],
                "additionalProperties": false,
            }},
        },
        "required": [
            "rewrite", "summary", "appends", "edits",
            "claims", "questions", "quote_spans", "speaker_intros", "corrections"
        ],
        "additionalProperties": false,
    })
}

/// Rough token estimate: ~4 characters per token, same heuristic as the client's
/// `max_input_chars`.
pub fn est_tokens(s: &str) -> usize {
    s.len().div_ceil(4)
}

pub fn word_count(s: &str) -> usize {
    s.split_whitespace().count()
}

/// The `#<id> [mm:ss] S<n>: <text>` lines of a stretch, shared by the prompt prefix and
/// the new transcript.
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

/// Which past stretch blocks belong to the digest prompt, and whether the incoming
/// stretch triggers compaction. Blocks are `(token estimate, text)`, oldest first; the
/// prefix grows until the next block would exceed `budget`, at which point it restarts
/// from that block. The same rule runs live and on resume (rebuilt from the stored
/// digest rows), so epochs reproduce without persisted state.
pub fn plan_prefix(blocks: &[(usize, String)], incoming: usize, budget: usize) -> (Vec<String>, bool) {
    let mut prefix: Vec<&(usize, String)> = Vec::new();
    let mut used = 0;
    for b in blocks {
        if used + b.0 > budget {
            prefix.clear();
            used = 0;
        }
        prefix.push(b);
        used += b.0;
    }
    if used + incoming > budget {
        return (Vec::new(), true);
    }
    (prefix.into_iter().map(|(_, b)| b.clone()).collect(), false)
}

/// How many course-vocabulary words the digest prompt lists (the preset is capped higher).
const VOCAB_IN_PROMPT: usize = 120;

/// Render the digest's user message: past transcript stretches (stable prefix), then the
/// per-call tail with the current summary and the new transcript. `vocabulary` is the
/// lesson's course preset: the correct spellings of the topic's words, so the model can
/// spot (and report) mistranscriptions of them.
pub fn digest_prompt(
    prefix: &[String],
    prev_summary: &str,
    segments: &[SegmentRow],
    speakers: &[SpeakerRow],
    expected: &[String],
    vocabulary: &[String],
    rewrite: bool,
) -> String {
    let mut out = String::new();
    if !prefix.is_empty() {
        out.push_str("Transcript stretches so far (already reflected in the current summary):\n\n");
        for b in prefix {
            out.push_str(b);
            out.push('\n');
        }
        out.push('\n');
    }
    out.push_str(if rewrite { REWRITE_LINE } else { APPEND_LINE });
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
        "\nCurrent summary:\n{}\n",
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

/// Apply a digest to the previous summary: a rewrite replaces it; otherwise the edits are
/// applied (exact substring, first occurrence, in order) and the appends joined on.
pub fn apply(prev: &str, d: &Digest) -> Applied {
    if d.rewrite && !d.summary.trim().is_empty() {
        return Applied {
            summary: d.summary.trim().to_string(),
            edits_applied: 0,
            edits_skipped: 0,
        };
    }
    let mut s = prev.trim().to_string();
    let (mut applied, mut skipped) = (0, 0);
    for e in &d.edits {
        if e.find.is_empty() || e.find == e.replace || !s.contains(&e.find) {
            skipped += 1;
            continue;
        }
        s = s.replacen(&e.find, &e.replace, 1);
        applied += 1;
    }
    for a in &d.appends {
        let a = a.trim();
        if a.is_empty() {
            continue;
        }
        if !s.is_empty() {
            s.push(' ');
        }
        s.push_str(a);
    }
    Applied {
        summary: s,
        edits_applied: applied,
        edits_skipped: skipped,
    }
}

/// Run one digest, retrying once on transport or parse errors.
#[allow(clippy::too_many_arguments)]
pub fn run_digest(
    client: &LlamaClient,
    prev_summary: &str,
    prefix: &[String],
    segments: &[SegmentRow],
    speakers: &[SpeakerRow],
    expected: &[String],
    vocabulary: &[String],
    rewrite: bool,
) -> Result<(Digest, Applied, Timings)> {
    let user = digest_prompt(prefix, prev_summary, segments, speakers, expected, vocabulary, rewrite);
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
        if rewrite && !d.rewrite {
            tracing::warn!("digest asked for a full rewrite, model appended instead");
        }
        Ok((d.clone(), apply(prev_summary, &d), c.timings))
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
    fn parses_append_digest_and_applies_it() {
        let raw = r#"{"rewrite":false,"summary":"",
            "appends":["The panel moved on to inference costs."],
            "edits":[{"find":"three vendors","replace":"four vendors"}],
            "claims":[{"text":"Speculative decoding halves latency.","slot":1,"segs":[12,13],"importance":0.8}],
            "questions":[],"quote_spans":[],"speaker_intros":[]}"#;
        let d = parse(raw).unwrap();
        assert!(!d.rewrite);
        let a = apply("So far: three vendors compared their models.", &d);
        assert_eq!(
            a.summary,
            "So far: four vendors compared their models. The panel moved on to inference costs."
        );
        assert_eq!(a.edits_applied, 1);
        assert_eq!(a.edits_skipped, 0);
    }

    #[test]
    fn rewrite_replaces_the_summary() {
        let raw = r#"{"rewrite":true,"summary":" Fresh account of the whole talk. ",
            "appends":[],"edits":[],"claims":[],"questions":[],"quote_spans":[],"speaker_intros":[]}"#;
        let d = parse(raw).unwrap();
        assert!(d.rewrite);
        let a = apply("Old summary.", &d);
        assert_eq!(a.summary, "Fresh account of the whole talk.");
    }

    #[test]
    fn missing_find_and_noop_edits_are_skipped() {
        let d = parse(
            r#"{"rewrite":false,"summary":"","appends":["New point."],
            "edits":[{"find":"absent","replace":"x"},{"find":"","replace":"y"},
                     {"find":"same","replace":"same"}],
            "claims":[],"questions":[],"quote_spans":[],"speaker_intros":[]}"#,
        )
        .unwrap();
        let a = apply("Existing summary.", &d);
        assert_eq!(a.summary, "Existing summary. New point.");
        assert_eq!((a.edits_applied, a.edits_skipped), (0, 3));
    }

    #[test]
    fn old_full_summary_output_still_parses() {
        // Output shape written before the delta format: keep it readable.
        let raw = r#"{"summary":"Panel on local-first AI; costs discussed.",
            "claims":[{"text":"Speculative decoding halves latency.","slot":1,"segs":[12,13],"importance":0.8}],
            "questions":[{"text":"Does that hold on iGPUs?","segs":[14,14],"importance":0.6}],
            "quote_spans":[],"speaker_intros":[]}"#;
        let d = parse(raw).unwrap();
        assert!(!d.rewrite);
        assert!(d.summary.starts_with("Panel"));
        assert_eq!(d.claims.len(), 1);
        assert!(d.quote_spans.is_empty());
    }

    #[test]
    fn schema_covers_delta_and_keeps_caps() {
        let s = schema();
        let keys: Vec<&String> = s["properties"].as_object().unwrap().keys().collect();
        assert_eq!(keys[0], "rewrite", "the model commits to a mode first");
        assert_eq!(s["properties"]["appends"]["maxItems"], 4);
        assert_eq!(s["properties"]["edits"]["maxItems"], 3);
        assert_eq!(s["properties"]["claims"]["maxItems"], 2);
        assert_eq!(s["properties"]["quote_spans"]["maxItems"], 2);
        assert!(s["required"].as_array().unwrap().contains(&json!("rewrite")));
    }

    #[test]
    fn prefix_grows_until_the_budget_then_restarts() {
        let b = |i: usize| (1000, format!("block{i}"));
        // Two blocks fit; the third restarts the epoch from itself.
        let (p, _) = plan_prefix(&[b(1), b(2), b(3)], 0, 2500);
        assert_eq!(p, vec!["block3"]);
        // The incoming stretch still fits next to the current prefix.
        let (p, compact) = plan_prefix(&[b(1), b(2)], 500, 2500);
        assert_eq!(p, vec!["block1", "block2"]);
        assert!(!compact);
        // When it would not, compact: empty prefix, full rewrite.
        let (p, compact) = plan_prefix(&[b(1), b(2)], 1000, 2500);
        assert!(p.is_empty());
        assert!(compact);
        // A single oversized block means every digest compacts: rewrite, tail only.
        let (p, compact) = plan_prefix(&[(4000, "huge".into())], 100, 2500);
        assert!(p.is_empty());
        assert!(compact);
    }

    #[test]
    fn prompt_carries_prefix_summary_and_new_stretch() {
        let segs = vec![SegmentRow {
            id: 9,
            slot: 0,
            t_start: 60.0,
            t_end: 63.0,
            text: "Hello again.".into(),
            overlap: false,
        }];
        let p = digest_prompt(
            &["Stretch [00:00–01:00]:\n#1 [00:00] S0: Hello.\n".into()],
            "First ten minutes: intro.",
            &segs,
            &[],
            &["Ada".into()],
            &["Kubernetes".into(), "WebGraph".into()],
            false,
        );
        let prefix_at = p
            .find("Transcript stretches so far")
            .expect("prefix first");
        let mode_at = p.find("Update mode: append").expect("mode line");
        let summary_at = p.find("Current summary:\nFirst ten minutes: intro.").expect("summary");
        let new_at = p.find("#9 [01:00] S0: Hello again.").expect("new transcript");
        assert!(prefix_at < mode_at && mode_at < summary_at && summary_at < new_at);
        assert!(p.contains("Expected speakers"));
        assert!(p.contains("Course vocabulary (correct spellings of the topic's words): Kubernetes, WebGraph"));
    }

    #[test]
    fn rewrite_prompt_asks_for_the_full_summary() {
        let p = digest_prompt(&[], "", &[], &[], &[], &[], true);
        assert!(p.contains("Update mode: rewrite"));
        assert!(p.contains("(none yet; this is the start of the talk)"));
    }

    #[test]
    fn parses_corrections_and_defaults_them_away() {
        let d = parse(
            r#"{"rewrite":false,"summary":"","appends":[],"edits":[],
            "claims":[],"questions":[],"quote_spans":[],"speaker_intros":[],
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
