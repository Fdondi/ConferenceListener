//! Cloud escalation (M5): turn flagged moments into takeaways, hooks and question drafts,
//! and write the end-of-session debrief.
//!
//! Payload per call: transcript excerpt (with segment ids) + matched profile chunks +
//! speaker metadata, after a static system prefix holding my profile (prompt-cached).
//! Results are stored as items (`takeaway`, `hook`, `question`) whose spans point back
//! into the transcript; claims about what a speaker said are validated against it.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::cloud::{CloudClient, session_call};
use crate::fmt_ts;
use crate::prime::Prime;
use crate::profile::Profile;
use crate::relevance::RelevanceCtx;
use crate::store::{ItemRow, SegmentRow, SpanRefs, Store, WindowRow};

const SYSTEM: &str = "\
You are a conference companion for the person described below. They attend talks, panels \
and round tables; a local system transcribes them and flags moments that may matter to \
them. You turn those moments into short, concrete notes they can act on.

Ground everything in the transcript excerpts you are given and cite segment ids. Never \
attribute to a speaker anything the excerpt does not support; transcripts come from speech \
recognition and may contain errors. Write plainly and briefly, in English, addressing the \
person as \"you\".

About the person:
";

/// Seconds of transcript before `at` used for question drafts.
const QUESTION_CONTEXT_SECS: f64 = 240.0;

pub struct Escalator<'a> {
    client: &'a CloudClient,
    rel: Option<&'a RelevanceCtx>,
    system: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionDraft {
    pub to_slot: Option<usize>,
    pub to: String,
    pub question: String,
    pub why: String,
    pub at: f64,
    pub item_id: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct TakeawayOut {
    takeaway: String,
    #[serde(default)]
    segs: Vec<i64>,
    hook: HookOut,
}

#[derive(Debug, Deserialize)]
struct HookOut {
    worth_it: bool,
    #[serde(default)]
    they_said: String,
    #[serde(default)]
    my_angle: String,
    #[serde(default)]
    because: String,
    #[serde(default)]
    opener: String,
}

#[derive(Debug, Deserialize)]
struct QuestionsOut {
    #[serde(default)]
    questions: Vec<QuestionOut>,
}

#[derive(Debug, Deserialize)]
struct QuestionOut {
    to_slot: i64,
    #[serde(default)]
    segs: Vec<i64>,
    question: String,
    #[serde(default)]
    why: String,
}

impl<'a> Escalator<'a> {
    pub fn new(
        client: &'a CloudClient,
        profile: Option<&Profile>,
        rel: Option<&'a RelevanceCtx>,
    ) -> Self {
        let about = profile
            .map(|p| p.render())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "(no profile yet: keep notes general)".into());
        Self {
            client,
            rel,
            system: format!("{SYSTEM}{about}"),
        }
    }

    /// Takeaway (and hook, when one is worth it) for an item. Returns the new item ids.
    pub fn escalate_item(&self, store: &Store, item_id: i64, trigger: &str) -> Result<Vec<i64>> {
        let item = store.item(item_id)?;
        let window = store.window(item.window_id)?;
        let segments = store.segments_in_range(window.seg_first, window.seg_last)?;
        let names = SpeakerNames::load(store)?;
        let mut user = format!(
            "Task: takeaway.\nA statement in this talk was flagged as relevant to you ({trigger}).\n\n\
             Flagged item ({}, {} at [{}]): {}\n",
            item.kind,
            item.slot
                .map_or("unknown speaker".into(), |s| names.label(s)),
            fmt_ts(item.spans.t0),
            item.text
        );
        if let Some(why) = item.rel_str("why") {
            user.push_str(&format!("Local relevance note: {why}\n"));
        }
        user.push_str(&names.listing());
        user.push_str("\nTranscript excerpt:\n");
        user.push_str(&render_segments(&segments, &names));
        user.push_str(&self.chunks_section(&item)?);
        user.push_str(
            "\nWrite:\n\
             - takeaway: one or two sentences on what this means for you, grounded in the excerpt.\n\
             - segs: [first_id, last_id] of the segments that support it.\n\
             - hook: if one of your capabilities, results or goals gives you a concrete reason to \
             talk to this speaker, fill it in (they_said: what they said, in a few words; \
             my_angle: the specific thing of yours; because: why it addresses what they said; \
             opener: one sentence to start the conversation). Otherwise set worth_it to false \
             and leave the other fields empty.\n",
        );
        let schema = json!({
            "type": "object",
            "properties": {
                "takeaway": {"type": "string"},
                "segs": {"type": "array", "items": {"type": "integer"}},
                "hook": {"type": "object", "properties": {
                    "worth_it": {"type": "boolean"},
                    "they_said": {"type": "string"},
                    "my_angle": {"type": "string"},
                    "because": {"type": "string"},
                    "opener": {"type": "string"},
                }, "required": ["worth_it", "they_said", "my_angle", "because", "opener"],
                   "additionalProperties": false},
            },
            "required": ["takeaway", "segs", "hook"],
            "additionalProperties": false,
        });
        let purpose = if trigger.starts_with("auto") {
            "escalate-auto"
        } else {
            "escalate"
        };
        let r = session_call(
            self.client,
            store,
            purpose,
            &self.system,
            &user,
            &schema,
            self.client.config().max_tokens,
        )?;
        let out: TakeawayOut = serde_json::from_value(r.value).context("takeaway output")?;
        let spans = resolve_spans(&segments, &out.segs).unwrap_or_else(|| item.spans.clone());
        let mut base = Map::new();
        base.insert("source_item".into(), json!(item.id));
        base.insert("importance".into(), json!(item.importance()));
        if let Some(f) = item.for_me() {
            base.insert("for_me".into(), json!(f));
        }
        base.insert("model".into(), json!(r.model));
        let mut ids = vec![store.insert_item(&ItemRow {
            id: 0,
            window_id: window.id,
            kind: "takeaway".into(),
            text: out.takeaway.trim().to_string(),
            slot: item.slot,
            spans: spans.clone(),
            relevance: base.clone(),
            escalated: true,
        })?];
        let h = out.hook;
        if h.worth_it && !h.my_angle.trim().is_empty() {
            let who = item.slot.map_or("The speaker".into(), |s| names.name(s));
            let text = format!(
                "{who} said {} at {}; your {} addresses it because {}",
                h.they_said.trim().trim_end_matches('.'),
                fmt_ts(item.spans.t0),
                h.my_angle.trim().trim_end_matches('.'),
                h.because.trim()
            );
            let mut rel = base;
            rel.insert("opener".into(), json!(h.opener.trim()));
            ids.push(store.insert_item(&ItemRow {
                id: 0,
                window_id: window.id,
                kind: "hook".into(),
                text,
                slot: item.slot,
                spans,
                relevance: rel,
                escalated: true,
            })?);
        }
        store.set_item_escalated(item.id)?;
        Ok(ids)
    }

    /// Escalate a window's hits automatically, within the session's limits. Returns how
    /// many items were escalated.
    pub fn auto_window(
        &self,
        store: &Store,
        window_id: i64,
        hit_score: f64,
        max_auto: usize,
    ) -> Result<usize> {
        let mut n = 0;
        for it in store.items_in_window(window_id)? {
            if it.escalated || !matches!(it.kind.as_str(), "claim" | "ask" | "quote") {
                continue;
            }
            let capability = it.rel_str("capability_match").map(str::to_string);
            let hit = it.for_me().unwrap_or(0.0) >= hit_score;
            if !hit && capability.is_none() {
                continue;
            }
            let (_, done) = store.cloud_spend(Some("escalate-auto"))?;
            if done >= max_auto {
                tracing::info!("auto escalation limit ({max_auto}) reached for this session");
                break;
            }
            let trigger = match capability {
                Some(c) => {
                    format!("auto: the speaker asks for something your capability [{c}] covers")
                }
                None => format!(
                    "auto: relevance {:.2} to your profile",
                    it.for_me().unwrap_or(0.0)
                ),
            };
            match self.escalate_item(store, it.id, &trigger) {
                Ok(_) => n += 1,
                Err(e) => {
                    tracing::warn!("escalation of item {} failed: {e:#}", it.id);
                    if e.to_string().contains("budget") {
                        break;
                    }
                }
            }
        }
        Ok(n)
    }

    /// Question drafts for the Q&A, from the transcript up to `at` (default: the end).
    pub fn prep_question(&self, store: &Store, at: Option<f64>) -> Result<Vec<QuestionDraft>> {
        let end = match at {
            Some(t) => t,
            None => store.last_segments(1)?.first().map_or(0.0, |s| s.t_end),
        };
        let segments = store.segments_between((end - QUESTION_CONTEXT_SECS).max(0.0), end)?;
        if segments.is_empty() {
            bail!("no transcript yet to draft a question from");
        }
        let names = SpeakerNames::load(store)?;
        let mut user = String::from(
            "Task: question.\nThe Q&A is coming up. From the recent part of the session below, \
             draft up to two questions you could ask. Each should take 20–30 seconds to say \
             (50–75 words), build on something a speaker actually said (cite its segments), and \
             where natural connect to your own work or goals. to_slot: the speaker slot (n in \
             S<n>) it is addressed to.\n",
        );
        user.push_str(&names.listing());
        user.push_str("\nTranscript (most recent last):\n");
        user.push_str(&render_segments(&segments, &names));
        // Relevant items in range give the model a hint of what matters to me.
        let first = segments.first().unwrap().id;
        let notes: Vec<String> = store
            .items()?
            .into_iter()
            .filter(|i| i.spans.segment_ids.first().is_some_and(|&s| s >= first))
            .filter(|i| i.for_me().unwrap_or(0.0) >= 0.5)
            .map(|i| format!("- ({}) {}", i.kind, i.text))
            .collect();
        if !notes.is_empty() {
            user.push_str("\nItems flagged as relevant to you:\n");
            user.push_str(&notes.join("\n"));
            user.push('\n');
        }
        let context: String = segments
            .iter()
            .rev()
            .take(12)
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        user.push_str(&self.chunks_for_text(&context)?);
        let schema = json!({
            "type": "object",
            "properties": {"questions": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "to_slot": {"type": "integer"},
                    "segs": {"type": "array", "items": {"type": "integer"}},
                    "question": {"type": "string"},
                    "why": {"type": "string"},
                },
                "required": ["to_slot", "segs", "question", "why"],
                "additionalProperties": false,
            }}},
            "required": ["questions"],
            "additionalProperties": false,
        });
        let r = session_call(
            self.client,
            store,
            "question",
            &self.system,
            &user,
            &schema,
            self.client.config().max_tokens,
        )?;
        let out: QuestionsOut = serde_json::from_value(r.value).context("question output")?;
        let window = window_at(store, end)?;
        let mut drafts = Vec::new();
        for q in out.questions.into_iter().take(2) {
            let slot = usize::try_from(q.to_slot)
                .ok()
                .filter(|s| segments.iter().any(|x| x.slot == *s));
            let spans = resolve_spans(&segments, &q.segs).unwrap_or(SpanRefs {
                segment_ids: vec![segments.last().unwrap().id],
                t0: end,
                t1: end,
            });
            let item_id = match &window {
                Some(w) => {
                    let mut rel = Map::new();
                    rel.insert("why".into(), json!(q.why.trim()));
                    rel.insert("importance".into(), json!(0.5));
                    rel.insert("model".into(), json!(r.model));
                    Some(store.insert_item(&ItemRow {
                        id: 0,
                        window_id: w.id,
                        kind: "question".into(),
                        text: q.question.trim().to_string(),
                        slot,
                        spans: spans.clone(),
                        relevance: rel,
                        escalated: true,
                    })?)
                }
                None => None,
            };
            drafts.push(QuestionDraft {
                to_slot: slot,
                to: slot.map_or("the panel".into(), |s| names.name(s)),
                question: q.question.trim().to_string(),
                why: q.why.trim().to_string(),
                at: end,
                item_id,
            });
        }
        Ok(drafts)
    }

    /// End-of-session debrief: ranked takeaways, hooks per speaker, follow-up actions.
    pub fn debrief(&self, store: &Store) -> Result<Value> {
        let names = SpeakerNames::load(store)?;
        let windows = store.windows()?;
        let items = store.items()?;
        let segments = store.segments()?;
        if segments.is_empty() {
            bail!("empty session");
        }
        let by_id: HashMap<i64, &SegmentRow> = segments.iter().map(|s| (s.id, s)).collect();
        let mut talk: HashMap<usize, f64> = HashMap::new();
        for s in &segments {
            *talk.entry(s.slot).or_default() += s.t_end - s.t_start;
        }
        let mut user = String::from("Task: debrief.\nThe session has ended.\n");
        user.push_str(&names.listing());
        let mut slots: Vec<_> = talk.into_iter().collect();
        slots.sort_by(|a, b| b.1.total_cmp(&a.1));
        user.push_str(&format!(
            "Talk time: {}\n",
            slots
                .iter()
                .map(|(s, t)| format!("{} {}", names.label(*s), fmt_ts(*t)))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        user.push_str("\nTimeline:\n");
        for w in &windows {
            if let Some(s) = w.summary_line.as_deref().filter(|s| !s.is_empty()) {
                user.push_str(&format!(
                    "[{}–{}] {s}\n",
                    fmt_ts(w.t_start),
                    fmt_ts(w.t_end)
                ));
            }
        }
        let mut ranked: Vec<&ItemRow> = items
            .iter()
            .filter(|i| matches!(i.kind.as_str(), "claim" | "ask" | "quote"))
            .collect();
        ranked.sort_by(|a, b| {
            let k = |i: &ItemRow| i.for_me().unwrap_or(0.0) * 2.0 + i.importance();
            k(b).total_cmp(&k(a))
        });
        user.push_str("\nItems (most relevant to you first): [item id] (kind, speaker, time, relevance) text — said: verbatim\n");
        for it in ranked.iter().take(40) {
            let said: String = it
                .spans
                .segment_ids
                .iter()
                .filter_map(|id| by_id.get(id))
                .map(|s| s.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            user.push_str(&format!(
                "[{}] ({}, {}, {}, for you {:.2}, importance {:.2}) {} — said: \"{}\"\n",
                it.id,
                it.kind,
                it.slot.map_or("?".into(), |s| names.label(s)),
                fmt_ts(it.spans.t0),
                it.for_me().unwrap_or(0.0),
                it.importance(),
                it.text,
                crate::text::truncate_chars(&said, 300)
            ));
        }
        let notes: Vec<&ItemRow> = items
            .iter()
            .filter(|i| matches!(i.kind.as_str(), "takeaway" | "hook"))
            .collect();
        if !notes.is_empty() {
            user.push_str("\nNotes written during the session:\n");
            for n in notes {
                user.push_str(&format!("- ({}) {}\n", n.kind, n.text));
            }
        }
        let marks = store.marks()?;
        if !marks.is_empty() {
            user.push_str("\nMoments you marked:\n");
            for m in marks {
                let near: String = store
                    .segments_between(m.t - 20.0, m.t)?
                    .iter()
                    .map(|s| s.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                user.push_str(&format!(
                    "- [{}] {} — just before: \"{}\"\n",
                    fmt_ts(m.t),
                    m.note,
                    crate::text::truncate_chars(&near, 300)
                ));
            }
        }
        user.push_str(
            "\nWrite:\n\
             - summary: 2–3 sentences on what the session was about, from your point of view.\n\
             - takeaways: up to 7, most important to you first; each cites the item ids it rests on.\n\
             - hooks: for each speaker worth talking to afterwards, why (tied to what they said \
             and to your profile) and a one-sentence opener. slot: their speaker slot number.\n\
             - follow_ups: up to 6 concrete actions (read, contact, try, send).\n",
        );
        let schema = json!({
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "takeaways": {"type": "array", "items": {"type": "object", "properties": {
                    "text": {"type": "string"},
                    "item_ids": {"type": "array", "items": {"type": "integer"}},
                }, "required": ["text", "item_ids"], "additionalProperties": false}},
                "hooks": {"type": "array", "items": {"type": "object", "properties": {
                    "slot": {"type": "integer"},
                    "speaker": {"type": "string"},
                    "hook": {"type": "string"},
                    "opener": {"type": "string"},
                }, "required": ["slot", "speaker", "hook", "opener"], "additionalProperties": false}},
                "follow_ups": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["summary", "takeaways", "hooks", "follow_ups"],
            "additionalProperties": false,
        });
        let r = session_call(
            self.client,
            store,
            "debrief",
            &self.system,
            &user,
            &schema,
            self.client.config().max_tokens.max(12_000),
        )?;
        let mut v = r.value;
        // Keep only item ids that exist.
        let known: std::collections::HashSet<i64> = items.iter().map(|i| i.id).collect();
        if let Some(ts) = v["takeaways"].as_array_mut() {
            for t in ts {
                if let Some(ids) = t["item_ids"].as_array_mut() {
                    ids.retain(|id| id.as_i64().is_some_and(|i| known.contains(&i)));
                }
            }
        }
        v["model"] = json!(r.model);
        v["cost_usd"] = json!(r.cost_usd);
        store.set_debrief(&v)?;
        Ok(v)
    }

    fn chunks_section(&self, item: &ItemRow) -> Result<String> {
        let Some(rel) = self.rel else {
            return Ok(String::new());
        };
        let ids: Vec<i64> = item
            .relevance
            .get("chunks")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
            .unwrap_or_default();
        let chunks: Vec<_> = if ids.is_empty() {
            rel.matching_chunks(&item.text, 2)?
        } else {
            ids.iter().filter_map(|&id| rel.chunk(id)).collect()
        };
        Ok(render_chunks(&chunks))
    }

    fn chunks_for_text(&self, text: &str) -> Result<String> {
        match self.rel {
            Some(rel) => Ok(render_chunks(&rel.matching_chunks(text, 3)?)),
            None => Ok(String::new()),
        }
    }
}

fn render_chunks(chunks: &[&crate::profile::Chunk]) -> String {
    if chunks.is_empty() {
        return String::new();
    }
    let mut s = String::from("\nFrom your own documents (possibly related):\n");
    for c in chunks {
        s.push_str(&format!(
            "- ({}) {}\n",
            c.doc_title,
            crate::text::truncate_chars(&c.text.replace('\n', " "), 700)
        ));
    }
    s
}

/// The window containing `t`, else the latest one before it.
fn window_at(store: &Store, t: f64) -> Result<Option<WindowRow>> {
    let ws = store.windows()?;
    Ok(ws
        .iter()
        .find(|w| w.t_start <= t && t <= w.t_end)
        .or_else(|| ws.iter().rev().find(|w| w.t_start <= t))
        .or(ws.last())
        .cloned())
}

/// `[first, last]` segment ids → spans, if they fall inside `segments`.
fn resolve_spans(segments: &[SegmentRow], segs: &[i64]) -> Option<SpanRefs> {
    let a = *segs.first()?;
    let b = *segs.get(1).unwrap_or(&a);
    let (lo, hi) = (a.min(b), a.max(b));
    let refs: Vec<&SegmentRow> = segments
        .iter()
        .filter(|s| (lo..=hi).contains(&s.id))
        .collect();
    if refs.is_empty() {
        return None;
    }
    Some(SpanRefs {
        segment_ids: refs.iter().map(|s| s.id).collect(),
        t0: refs.iter().map(|s| s.t_start).fold(f64::INFINITY, f64::min),
        t1: refs
            .iter()
            .map(|s| s.t_end)
            .fold(f64::NEG_INFINITY, f64::max),
    })
}

/// Slot → display names, with affiliations from priming when names match.
pub struct SpeakerNames {
    names: HashMap<usize, String>,
    affiliation: HashMap<usize, String>,
}

impl SpeakerNames {
    pub fn load(store: &Store) -> Result<Self> {
        let prime: Option<Prime> = serde_json::from_value(store.session()?.event_meta).ok();
        let mut names = HashMap::new();
        let mut affiliation = HashMap::new();
        for sp in store.speakers()? {
            if let Some(n) = sp.name {
                if let Some(p) = &prime
                    && let Some(e) = p.speakers.iter().find(|e| e.name.eq_ignore_ascii_case(&n))
                    && !e.affiliation.is_empty()
                {
                    affiliation.insert(sp.slot, e.affiliation.clone());
                }
                names.insert(sp.slot, n);
            }
        }
        Ok(Self { names, affiliation })
    }

    pub fn name(&self, slot: usize) -> String {
        self.names.get(&slot).cloned().unwrap_or(format!("S{slot}"))
    }

    pub fn label(&self, slot: usize) -> String {
        match self.names.get(&slot) {
            Some(n) => format!("{n} (S{slot})"),
            None => format!("S{slot}"),
        }
    }

    pub fn listing(&self) -> String {
        if self.names.is_empty() {
            return String::new();
        }
        let mut slots: Vec<_> = self.names.keys().copied().collect();
        slots.sort();
        let parts: Vec<String> = slots
            .iter()
            .map(|s| match self.affiliation.get(s) {
                Some(a) => format!("S{s} = {} ({a})", self.names[s]),
                None => format!("S{s} = {}", self.names[s]),
            })
            .collect();
        format!("\nSpeakers: {}\n", parts.join(", "))
    }
}

fn render_segments(segments: &[SegmentRow], names: &SpeakerNames) -> String {
    segments
        .iter()
        .map(|s| {
            format!(
                "#{} [{}] {}: {}\n",
                s.id,
                fmt_ts(s.t_start),
                names.label(s.slot),
                s.text
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::tests::{client_for, mock_api, reply};
    use crate::store::tests::{item, meta, seg};

    fn session() -> (Store, i64) {
        let mut s = Store::create_in_memory(&meta()).unwrap();
        let a = s
            .insert_segment(&seg(
                1,
                0.0,
                4.0,
                "We are looking for help porting our ASR to Rust.",
            ))
            .unwrap();
        let b = s
            .insert_segment(&seg(1, 4.0, 8.0, "Talk to me after the session."))
            .unwrap();
        s.set_speaker(1, "Grace").unwrap();
        let w = s.insert_window(0.0, 8.0, a, b).unwrap();
        let mut ask = item(w, "ask", "Needs help porting ASR to Rust", vec![a], 0.7);
        ask.slot = Some(1);
        ask.relevance.insert("for_me".into(), json!(0.9));
        s.store_window_result(w, "Hiring", &[ask]).unwrap();
        (s, a)
    }

    #[test]
    fn escalation_stores_takeaway_and_hook() {
        let dir = tempfile::tempdir().unwrap();
        let (store, a) = session();
        let answer = json!({
            "takeaway": "Grace's team needs Rust ASR help, which you have built.",
            "segs": [a, a + 1],
            "hook": {"worth_it": true, "they_said": "they need help porting ASR to Rust",
                     "my_angle": "Rust multitalker pipeline", "because": "it already runs on CPU",
                     "opener": "I have a Rust ASR pipeline running."}
        });
        let (url, seen) = mock_api(vec![reply(&answer.to_string())]);
        let client = client_for(&url, dir.path());
        let esc = Escalator::new(&client, None, None);
        let item_id = store.items().unwrap()[0].id;
        let n = esc
            .auto_window(&store, store.windows().unwrap()[0].id, 0.7, 5)
            .unwrap();
        assert_eq!(n, 1);
        let items = store.items().unwrap();
        assert!(items.iter().find(|i| i.id == item_id).unwrap().escalated);
        let t = items.iter().find(|i| i.kind == "takeaway").unwrap();
        assert_eq!(t.spans.segment_ids, vec![a, a + 1]);
        assert_eq!(t.relevance["source_item"], json!(item_id));
        let h = items.iter().find(|i| i.kind == "hook").unwrap();
        assert!(h.text.starts_with("Grace said they need help porting ASR to Rust at 00:00; your Rust multitalker pipeline addresses it"));
        assert_eq!(store.cloud_spend(Some("escalate-auto")).unwrap().1, 1);
        let user = seen.lock().unwrap()[0]["messages"][0]["content"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(user.contains(&format!("#{a} [00:00] Grace (S1): We are looking")));
        // Escalated items are not escalated again.
        assert_eq!(
            esc.auto_window(&store, store.windows().unwrap()[0].id, 0.7, 5)
                .unwrap(),
            0
        );
    }

    #[test]
    fn question_drafts_are_stored() {
        let dir = tempfile::tempdir().unwrap();
        let (store, a) = session();
        let answer = json!({"questions": [
            {"to_slot": 1, "segs": [a, a], "question": "Which parts of the ASR stack would you port first?", "why": "you did this"},
            {"to_slot": 7, "segs": [999, 999], "question": "Second?", "why": ""}
        ]});
        let (url, _) = mock_api(vec![reply(&answer.to_string())]);
        let client = client_for(&url, dir.path());
        let qs = Escalator::new(&client, None, None)
            .prep_question(&store, None)
            .unwrap();
        assert_eq!(qs.len(), 2);
        assert_eq!(qs[0].to, "Grace");
        assert_eq!(qs[1].to_slot, None, "slot 7 never spoke");
        assert_eq!(
            store
                .items()
                .unwrap()
                .iter()
                .filter(|i| i.kind == "question")
                .count(),
            2
        );
    }

    #[test]
    fn debrief_keeps_known_item_ids() {
        let dir = tempfile::tempdir().unwrap();
        let (store, _) = session();
        let id = store.items().unwrap()[0].id;
        let answer = json!({"summary": "s", "takeaways": [{"text": "t", "item_ids": [id, 999]}],
                            "hooks": [], "follow_ups": ["email Grace"]});
        let (url, _) = mock_api(vec![reply(&answer.to_string())]);
        let client = client_for(&url, dir.path());
        let v = Escalator::new(&client, None, None).debrief(&store).unwrap();
        assert_eq!(v["takeaways"][0]["item_ids"], json!([id]));
        assert_eq!(
            store.debrief().unwrap().unwrap()["follow_ups"][0],
            "email Grace"
        );
    }
}
