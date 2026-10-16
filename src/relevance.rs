//! Relevance of extracted items to my profile (M2).
//!
//! 1. Every claim/ask/quote is embedded and compared with the profile themes and the
//!    corpus chunks (cheap, CPU).
//! 2. The window's most similar items above a threshold go to the local LLM, which scores
//!    them per theme with the profile as a static (KV-cached) prefix.
//! 3. `for_me` = max over themes of score × theme weight. Asks that match a capability
//!    are flagged; both feed the cloud escalation triggers.

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::config::{Config, ProfileConfig};
use crate::embed::{EmbedClient, cosine};
use crate::llm::{JsonModel, LlamaClient};
use crate::profile::{Chunk, Corpus, Profile, ThemeKind};
use crate::store::{ItemRow, SegmentRow, Store};

const SCORED_KINDS: [&str; 4] = ["claim", "ask", "quote", "question"];
/// Corpus chunks at least this similar are recorded as evidence about me.
const CHUNK_SIM: f64 = 0.45;
/// A capability scored at least this high on an ask is a hook trigger.
const CAPABILITY_MATCH: f64 = 0.6;

const SYSTEM: &str = "\
You score how relevant statements from a talk are to one person, described by the profile \
below. For each numbered item, list the profile themes it relates to (by id, at most 3) with \
a score from 0.0 to 1.0:
- 0.9 or more: directly addresses the theme (a result, an offer or an ask the person could act on)
- 0.6: clearly related and useful to the person
- 0.3: loosely related
Leave out themes below 0.3; an item can have no themes. For an ask, also consider whether \
the person's capabilities could answer it. \"why\": a short phrase naming the connection \
(at most 15 words; empty when there is none).

Profile:
";

pub struct RelevanceCtx {
    pub profile: Profile,
    /// Embedding per active theme, aligned with `theme_ids`.
    theme_ids: Vec<String>,
    theme_embs: Vec<Vec<f32>>,
    chunks: Vec<Chunk>,
    embed: EmbedClient,
    cfg: ProfileConfig,
    system: String,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct RelevanceStats {
    pub items: usize,
    pub llm_scored: usize,
    pub hits: usize,
}

#[derive(Debug, Deserialize)]
struct LlmOut {
    #[serde(default)]
    items: Vec<LlmItem>,
}

#[derive(Debug, Deserialize)]
struct LlmItem {
    n: usize,
    #[serde(default)]
    themes: Vec<LlmTheme>,
    #[serde(default)]
    why: String,
}

#[derive(Debug, Deserialize)]
struct LlmTheme {
    id: String,
    score: f64,
}

impl RelevanceCtx {
    /// `Ok(None)` when there is no profile, or the embedding server is down (logged).
    pub fn load(cfg: &Config) -> Result<Option<Self>> {
        let Some(profile) = Profile::load(cfg)? else {
            return Ok(None);
        };
        let embed = EmbedClient::new(&cfg.embed)?;
        if !embed.healthy() {
            tracing::warn!(
                "embedding server not reachable at {}; relevance scoring is off",
                cfg.embed.url
            );
            return Ok(None);
        }
        let corpus = Corpus::open(cfg)?;
        let active: Vec<_> = profile.active_themes().cloned().collect();
        let texts: Vec<String> = active.iter().map(|t| t.embed_text()).collect();
        let theme_embs = corpus.theme_embeddings(&embed, &texts)?;
        let chunks = corpus.chunks()?;
        let system = format!("{SYSTEM}{}", profile.render());
        tracing::info!(
            "profile: {} themes, {} corpus chunks",
            active.len(),
            chunks.len()
        );
        Ok(Some(Self {
            theme_ids: active.iter().map(|t| t.id.clone()).collect(),
            theme_embs,
            chunks,
            embed,
            cfg: cfg.profile.clone(),
            system,
            profile,
        }))
    }

    pub fn chunk(&self, id: i64) -> Option<&Chunk> {
        self.chunks.iter().find(|c| c.id == id)
    }

    /// Most similar corpus chunks for a text (for cloud payloads).
    pub fn matching_chunks(&self, text: &str, k: usize) -> Result<Vec<&Chunk>> {
        let q = self.embed.embed_queries(&[text.to_string()])?;
        Ok(self.top_chunks(&q[0], k, 0.0))
    }

    fn top_chunks(&self, q: &[f32], k: usize, min: f64) -> Vec<&Chunk> {
        let mut scored: Vec<(f64, &Chunk)> = self
            .chunks
            .iter()
            .map(|c| (cosine(q, &c.embedding), c))
            .filter(|(s, _)| *s >= min)
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.into_iter().take(k).map(|(_, c)| c).collect()
    }

    /// Score a window's items and store the results in their relevance maps.
    pub fn score_window(
        &self,
        llm: &LlamaClient,
        store: &Store,
        window_id: i64,
    ) -> Result<RelevanceStats> {
        let items: Vec<ItemRow> = store
            .items_in_window(window_id)?
            .into_iter()
            .filter(|i| SCORED_KINDS.contains(&i.kind.as_str()))
            .collect();
        let mut stats = RelevanceStats {
            items: items.len(),
            ..Default::default()
        };
        if items.is_empty() || self.theme_ids.is_empty() {
            return Ok(stats);
        }
        let texts: Vec<String> = items.iter().map(|i| i.text.clone()).collect();
        let embs = self.embed.embed_queries(&texts)?;

        let mut rel: Vec<Map<String, Value>> = Vec::new();
        let mut best: Vec<f64> = Vec::new();
        for (it, e) in items.iter().zip(&embs) {
            let mut sims: Vec<(usize, f64)> = self
                .theme_embs
                .iter()
                .enumerate()
                .map(|(k, t)| (k, cosine(e, t)))
                .collect();
            sims.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut r = it.relevance.clone();
            for key in ["themes", "for_me", "why", "capability_match", "scored_by"] {
                r.remove(key);
            }
            r.insert(
                "sim".into(),
                Value::Object(
                    sims.iter()
                        .take(3)
                        .map(|&(k, s)| (self.theme_ids[k].clone(), json!(round3(s))))
                        .collect(),
                ),
            );
            let chunk_ids: Vec<i64> = self
                .top_chunks(e, 3, CHUNK_SIM)
                .iter()
                .map(|c| c.id)
                .collect();
            r.insert("chunks".into(), json!(chunk_ids));
            r.insert("for_me".into(), json!(0.0));
            r.insert("scored_by".into(), json!("embedding"));
            best.push(sims.first().map_or(0.0, |s| s.1));
            rel.push(r);
        }

        // Candidates for LLM scoring: the most similar items above the threshold.
        let mut order: Vec<usize> = (0..items.len())
            .filter(|&i| best[i] >= self.cfg.prefilter_sim)
            .collect();
        order.sort_by(|&a, &b| best[b].total_cmp(&best[a]));
        order.truncate(self.cfg.prefilter_top.max(1));
        order.sort();

        if !order.is_empty() {
            // Candidates the model leaves out of its answer relate to no theme.
            for &i in &order {
                rel[i].insert("scored_by".into(), json!("llm"));
            }
            stats.llm_scored = order.len();
            let segs = evidence_segments(store, &items, &order)?;
            let user = candidate_prompt(&items, &order, &segs);
            let schema = schema(&self.theme_ids, order.len());
            let out: LlmOut = serde_json::from_value(
                llm.json("relevance", &self.system, &user, &schema, 600)
                    .context("relevance scoring")?,
            )
            .context("relevance output")?;
            for li in out.items {
                let Some(&idx) = li.n.checked_sub(1).and_then(|k| order.get(k)) else {
                    continue;
                };
                let it = &items[idx];
                let r = &mut rel[idx];
                let mut themes = Map::new();
                let mut for_me = 0.0f64;
                let mut capability = None;
                for t in li.themes {
                    let Some(theme) = self.profile.theme(&t.id) else {
                        continue;
                    };
                    let score = if t.score.is_finite() {
                        t.score.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    themes.insert(t.id.clone(), json!(round3(score)));
                    for_me = for_me.max((score * theme.weight).min(1.0));
                    if it.kind == "ask"
                        && theme.kind == ThemeKind::Capability
                        && score >= CAPABILITY_MATCH
                    {
                        capability = Some(t.id.clone());
                    }
                }
                r.insert("themes".into(), Value::Object(themes));
                r.insert("for_me".into(), json!(round3(for_me)));
                r.insert("scored_by".into(), json!("llm"));
                if !li.why.trim().is_empty() {
                    r.insert("why".into(), json!(li.why.trim()));
                }
                if let Some(c) = capability {
                    r.insert("capability_match".into(), json!(c));
                }
                if for_me >= self.cfg.hit_score {
                    stats.hits += 1;
                }
            }
        }
        for (it, r) in items.iter().zip(&rel) {
            store.update_item_relevance(it.id, r)?;
        }
        Ok(stats)
    }
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn evidence_segments(
    store: &Store,
    items: &[ItemRow],
    order: &[usize],
) -> Result<HashMap<i64, SegmentRow>> {
    let ids: Vec<i64> = order
        .iter()
        .flat_map(|&i| items[i].spans.segment_ids.iter().copied())
        .collect();
    Ok(store
        .segments_by_ids(&ids)?
        .into_iter()
        .map(|s| (s.id, s))
        .collect())
}

fn candidate_prompt(items: &[ItemRow], order: &[usize], segs: &HashMap<i64, SegmentRow>) -> String {
    let mut out = String::from("Items:\n");
    for (n, &i) in order.iter().enumerate() {
        let it = &items[i];
        out.push_str(&format!("[{}] ({}) {}\n", n + 1, it.kind, it.text));
        let evidence: Vec<&str> = it
            .spans
            .segment_ids
            .iter()
            .filter_map(|id| segs.get(id))
            .map(|s| s.text.as_str())
            .collect();
        if it.kind != "quote" && !evidence.is_empty() {
            let ev = evidence.join(" ");
            out.push_str(&format!(
                "    said: \"{}\"\n",
                crate::text::truncate_chars(&ev, 400)
            ));
        }
    }
    out
}

fn schema(theme_ids: &[String], n: usize) -> Value {
    json!({
        "type": "object",
        "properties": {
            "items": {"type": "array", "maxItems": n, "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "themes": {"type": "array", "maxItems": 3, "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "enum": theme_ids},
                            "score": {"type": "number"},
                        },
                        "required": ["id", "score"],
                        "additionalProperties": false,
                    }},
                    "why": {"type": "string", "maxLength": 200},
                },
                "required": ["n", "themes", "why"],
                "additionalProperties": false,
            }},
        },
        "required": ["items"],
        "additionalProperties": false,
    })
}

/// Precision@k of the "for me" ranking against my labels (`useful`/`used` vs
/// `not_useful`), over labelled items only. Returns (precision, labelled items in top k).
pub fn precision_at_k(items: &[ItemRow], labels: &HashMap<i64, String>, k: usize) -> (f64, usize) {
    let mut ranked: Vec<&ItemRow> = items
        .iter()
        .filter(|i| labels.contains_key(&i.id) && i.for_me().is_some())
        .collect();
    ranked.sort_by(|a, b| {
        b.for_me()
            .unwrap_or(0.0)
            .total_cmp(&a.for_me().unwrap_or(0.0))
    });
    let top: Vec<&&ItemRow> = ranked.iter().take(k).collect();
    if top.is_empty() {
        return (0.0, 0);
    }
    let good = top
        .iter()
        .filter(|i| matches!(labels[&i.id].as_str(), "useful" | "used"))
        .count();
    (good as f64 / top.len() as f64, top.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::tests::item;

    #[test]
    fn schema_restricts_theme_ids() {
        let s = schema(&["a".into(), "b".into()], 2);
        assert_eq!(
            s["properties"]["items"]["items"]["properties"]["themes"]["items"]["properties"]["id"]
                ["enum"],
            json!(["a", "b"])
        );
    }

    #[test]
    fn precision_counts_useful_in_top_k() {
        let mut items = Vec::new();
        for (id, score) in [(1, 0.9), (2, 0.8), (3, 0.1), (4, 0.7)] {
            let mut it = item(1, "claim", "x", vec![], 0.5);
            it.id = id;
            it.relevance.insert("for_me".into(), json!(score));
            items.push(it);
        }
        let labels: HashMap<i64, String> = [
            (1, "useful".to_string()),
            (2, "not_useful".to_string()),
            (3, "useful".to_string()),
        ]
        .into();
        let (p, n) = precision_at_k(&items, &labels, 2);
        assert_eq!(n, 2);
        assert_eq!(p, 0.5);
    }
}
