//! Validates an LLM extraction against the window's real segments and turns it into item
//! rows. Segment references outside the window are clamped or dropped, slots are checked
//! against the referenced segments, and quote text is copied verbatim from the transcript.

use std::collections::HashMap;

use serde_json::{Map, Value};

use crate::llm::digest::Digest;
use crate::llm::extract::{Extraction, SpeakerIntro, Statement};
use crate::store::{ItemRow, SegmentRow, SpanRefs, WindowRow};

/// Confidence given to names picked up from introductions in the transcript.
pub const INTRO_CONFIDENCE: f64 = 0.6;

#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerProposal {
    pub slot: usize,
    pub name: String,
    pub confidence: f64,
    /// `self-intro` when the named speaker is the one talking, else `moderator-intro`.
    pub source: &'static str,
}

#[derive(Debug, Default)]
pub struct WindowItems {
    pub summary: String,
    pub items: Vec<ItemRow>,
    pub speakers: Vec<SpeakerProposal>,
}

/// `segments` must be the window's segments (ids `window.seg_first..=window.seg_last`).
pub fn build(window: &WindowRow, segments: &[SegmentRow], ex: &Extraction) -> WindowItems {
    let mut out = WindowItems {
        summary: ex.summary_line.trim().to_string(),
        ..Default::default()
    };
    for (kind, list) in [("claim", &ex.claims), ("ask", &ex.asks)] {
        for st in list {
            if let Some(item) = statement_item(window, segments, kind, st) {
                out.items.push(item);
            }
        }
    }
    for q in &ex.quote_spans {
        let Some(refs) = resolve(segments, &q.segs) else {
            continue;
        };
        let text = refs
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let mut relevance = Map::new();
        relevance.insert("importance".into(), Value::from(0.5));
        if !q.why.trim().is_empty() {
            relevance.insert("why".into(), Value::from(q.why.trim()));
        }
        out.items.push(ItemRow {
            id: 0,
            window_id: window.id,
            kind: "quote".into(),
            text,
            slot: Some(majority_slot(&refs)),
            spans: span_refs(&refs),
            relevance,
            escalated: false,
        });
    }
    out.speakers = intro_proposals(segments, &ex.speaker_intros);
    out
}

/// Validate the LLM's speaker introductions against the transcript they came from.
fn intro_proposals(segments: &[SegmentRow], intros: &[SpeakerIntro]) -> Vec<SpeakerProposal> {
    let window_text = segments
        .iter()
        .map(|s| s.text.to_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    let mut out = Vec::new();
    for intro in intros {
        let name = intro.name.trim();
        let plausible_slot = (0..8).contains(&intro.slot);
        // Guard against invented names: some part of the name must appear in the transcript.
        let mentioned = name
            .split_whitespace()
            .filter(|p| p.chars().count() >= 3)
            .any(|p| window_text.contains(&p.to_lowercase()));
        if !plausible_slot || name.is_empty() || name.chars().count() > 60 || !mentioned {
            continue;
        }
        let slot = intro.slot as usize;
        let said_by_self =
            resolve(segments, &intro.segs).is_some_and(|refs| refs.iter().all(|s| s.slot == slot));
        out.push(SpeakerProposal {
            slot,
            name: name.to_string(),
            confidence: INTRO_CONFIDENCE,
            source: if said_by_self {
                "self-intro"
            } else {
                "moderator-intro"
            },
        });
    }
    out
}

/// Build the items of one digest: at most two claims, questions and quotes, validated
/// against the digest range's real segments. `anchor` is the window row the items are
/// stored under (the first window of the span); `segments` must cover the whole span.
/// `summary` is the materialized summary after this digest's update was applied.
pub fn build_digest(
    anchor: &WindowRow,
    segments: &[SegmentRow],
    summary: &str,
    ex: &Digest,
) -> WindowItems {
    let mut out = WindowItems {
        summary: summary.trim().to_string(),
        ..Default::default()
    };
    for (kind, list) in [("claim", &ex.claims), ("question", &ex.questions)] {
        for st in list {
            if let Some(mut item) = statement_item(anchor, segments, kind, st) {
                // A question's "importance" is not meaningful; do not rank on it.
                if kind == "question" {
                    item.relevance.remove("importance");
                }
                out.items.push(item);
            }
        }
    }
    for q in &ex.quote_spans {
        let Some(refs) = resolve(segments, &q.segs) else {
            continue;
        };
        let text = refs
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let mut relevance = Map::new();
        relevance.insert("importance".into(), Value::from(0.5));
        if !q.why.trim().is_empty() {
            relevance.insert("why".into(), Value::from(q.why.trim()));
        }
        out.items.push(ItemRow {
            id: 0,
            window_id: anchor.id,
            kind: "quote".into(),
            text,
            slot: Some(majority_slot(&refs)),
            spans: span_refs(&refs),
            relevance,
            escalated: false,
        });
    }
    out.speakers = intro_proposals(segments, &ex.speaker_intros);
    out
}

fn statement_item(
    window: &WindowRow,
    segments: &[SegmentRow],
    kind: &str,
    st: &Statement,
) -> Option<ItemRow> {
    let text = st.text.trim();
    if text.is_empty() {
        return None;
    }
    let refs = resolve(segments, &st.segs)?;
    let slot = match st.slot {
        Some(s) if refs.iter().any(|r| r.slot as i64 == s) => s as usize,
        _ => majority_slot(&refs),
    };
    let importance = if st.importance.is_finite() {
        st.importance.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut relevance = Map::new();
    relevance.insert("importance".into(), Value::from(importance));
    Some(ItemRow {
        id: 0,
        window_id: window.id,
        kind: kind.into(),
        text: text.to_string(),
        slot: Some(slot),
        spans: span_refs(&refs),
        relevance,
        escalated: false,
    })
}

/// Map `[first, last]` (either order; one id is accepted too) to the window's segments,
/// clamping to the window. `None` if nothing in the window is referenced.
fn resolve<'a>(segments: &'a [SegmentRow], segs: &[i64]) -> Option<Vec<&'a SegmentRow>> {
    let (&a, &b) = (segs.first()?, segs.get(1).unwrap_or(segs.first()?));
    let (lo, hi) = (a.min(b), a.max(b));
    let refs: Vec<_> = segments
        .iter()
        .filter(|s| (lo..=hi).contains(&s.id))
        .collect();
    (!refs.is_empty()).then_some(refs)
}

fn majority_slot(refs: &[&SegmentRow]) -> usize {
    let mut talk: HashMap<usize, f64> = HashMap::new();
    for r in refs {
        *talk.entry(r.slot).or_default() += r.t_end - r.t_start;
    }
    talk.into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
        .map_or(0, |(slot, _)| slot)
}

fn span_refs(refs: &[&SegmentRow]) -> SpanRefs {
    SpanRefs {
        segment_ids: refs.iter().map(|s| s.id).collect(),
        t0: refs.iter().map(|s| s.t_start).fold(f64::INFINITY, f64::min),
        t1: refs
            .iter()
            .map(|s| s.t_end)
            .fold(f64::NEG_INFINITY, f64::max),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::extract::parse;

    fn window() -> WindowRow {
        WindowRow {
            id: 3,
            t_start: 0.0,
            t_end: 30.0,
            seg_first: 10,
            seg_last: 13,
            summary_line: None,
            status: "pending".into(),
        }
    }

    fn segments() -> Vec<SegmentRow> {
        let mk = |id, slot, t0: f64, text: &str| SegmentRow {
            id,
            slot,
            t_start: t0,
            t_end: t0 + 5.0,
            text: text.into(),
            overlap: false,
        };
        vec![
            mk(
                10,
                0,
                0.0,
                "Next up is Grace Hopper from the compiler team.",
            ),
            mk(
                11,
                1,
                6.0,
                "Thanks. We cut inference cost by forty percent.",
            ),
            mk(12, 1, 12.0, "We are hiring Rust people, come find me."),
            mk(13, 0, 20.0, "Great, questions?"),
        ]
    }

    #[test]
    fn builds_items_with_verbatim_quotes_and_fixed_slots() {
        let ex = parse(
            r#"{"summary_line":" Compiler team intro. ",
            "claims":[
              {"text":"Inference cost cut by 40%.","slot":0,"segs":[11,11],"importance":1.7},
              {"text":"Out of range.","slot":1,"segs":[50,60],"importance":0.5},
              {"text":"Clamped.","slot":1,"segs":[12,99],"importance":0.4}],
            "asks":[{"text":"Hiring Rust engineers.","slot":1,"segs":[12,12],"importance":0.7}],
            "quote_spans":[{"segs":[12,11],"why":"numbers"}],
            "speaker_intros":[]}"#,
        )
        .unwrap();
        let w = build(&window(), &segments(), &ex);
        assert_eq!(w.summary, "Compiler team intro.");
        let claims: Vec<_> = w.items.iter().filter(|i| i.kind == "claim").collect();
        assert_eq!(claims.len(), 2, "out-of-window claim dropped");
        assert_eq!(
            claims[0].slot,
            Some(1),
            "slot taken from referenced segment"
        );
        assert_eq!(claims[0].importance(), 1.0, "importance clamped");
        assert_eq!(
            claims[1].spans.segment_ids,
            vec![12, 13],
            "range clamped to window"
        );

        let quote = w.items.iter().find(|i| i.kind == "quote").unwrap();
        assert_eq!(
            quote.text,
            "Thanks. We cut inference cost by forty percent. We are hiring Rust people, come find me."
        );
        assert_eq!((quote.spans.t0, quote.spans.t1), (6.0, 17.0));
        assert_eq!(quote.relevance["why"], "numbers");
        assert_eq!(w.items.iter().filter(|i| i.kind == "ask").count(), 1);
    }

    #[test]
    fn speaker_intros_are_checked_against_transcript() {
        let ex = parse(
            r#"{"summary_line":"x","claims":[],"asks":[],"quote_spans":[],
            "speaker_intros":[
              {"slot":1,"name":"Grace Hopper","segs":[10,10]},
              {"slot":0,"name":"Alan Turing","segs":[10,10]},
              {"slot":9,"name":"Grace","segs":[10,10]}]}"#,
        )
        .unwrap();
        let w = build(&window(), &segments(), &ex);
        assert_eq!(w.speakers.len(), 1);
        assert_eq!(w.speakers[0].name, "Grace Hopper");
        assert_eq!(w.speakers[0].slot, 1);
        assert_eq!(w.speakers[0].source, "moderator-intro");
    }

    #[test]
    fn digest_items_are_validated_and_capped_kinds() {
        let d = crate::llm::digest::parse(
            r#"{"summary":" Results and hiring.",
            "claims":[{"text":"Inference cost cut by 40%.","slot":1,"segs":[11,11],"importance":0.8}],
            "questions":[{"text":"Does it run on iGPUs?","slot":1,"segs":[12,12],"importance":0.9}],
            "quote_spans":[{"segs":[12,11],"why":"numbers"}],
            "speaker_intros":[]}"#,
        )
        .unwrap();
        let w = build_digest(&window(), &segments(), &d.summary, &d);
        assert_eq!(w.summary, "Results and hiring.");
        let kinds: Vec<&str> = w.items.iter().map(|i| i.kind.as_str()).collect();
        assert_eq!(kinds, vec!["claim", "question", "quote"]);
        let q = w.items.iter().find(|i| i.kind == "question").unwrap();
        assert!(
            !q.relevance.contains_key("importance"),
            "questions are not ranked on importance"
        );
        let quote = w.items.iter().find(|i| i.kind == "quote").unwrap();
        assert!(quote.text.contains("forty percent"), "quotes are verbatim");
    }
}
