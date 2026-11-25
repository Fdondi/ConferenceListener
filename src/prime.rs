//! Priming (M4), online and before the session: fetch the event page(s), extract the
//! abstract, speakers and recording rules, and pre-compute which speakers to talk to
//! about what. Output: a `session.json` (`Prime`) that `tl process`/`tl live` take with
//! `--prime` to seed speaker names, the language and the rules shown before capture.
//!
//! Recording-rule excerpts are copied verbatim from the pages; the model only classifies.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::cloud::CloudClient;
use crate::config::Config;
use crate::embed::{EmbedClient, cosine};
use crate::llm::JsonModel;
use crate::profile::{Corpus, Profile};
use crate::text::{html_to_text, slug, truncate_chars};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Prime {
    pub title: String,
    pub urls: Vec<String>,
    pub fetched_at: String,
    #[serde(rename = "abstract")]
    pub abstract_text: String,
    pub date: String,
    pub venue: String,
    /// Expected languages, ISO 639-1 (`en`, `it`, …), most likely first.
    pub languages: Vec<String>,
    pub speakers: Vec<ExpectedSpeaker>,
    pub rules: RecordingRules,
    pub shortlist: Vec<ShortlistEntry>,
    /// Topic tag the vocabulary tally is kept under (`--tag`, else the title's slug).
    pub topic_tag: String,
    /// Topical words the transcription model likely does not know (at most
    /// [`VOCAB_MAX`]): the pipeline corrects near misses toward them and counts their
    /// use per `topic_tag`.
    pub vocabulary: Vec<String>,
    /// Course this preparation belongs to: the preset shared with the course's other
    /// lessons (`tl prime --course`). Lessons started with this prime join the course.
    pub course: Option<String>,
    /// Which model extracted the details.
    pub extracted_by: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExpectedSpeaker {
    pub name: String,
    pub affiliation: String,
    pub role: String,
    pub bio: String,
    pub topics: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RecordingRules {
    /// `allowed` | `not_allowed` | `ask_first` | `unclear`.
    pub recording: String,
    pub summary: String,
    /// Verbatim sentences from the pages that mention recording, photos, consent, …
    pub excerpts: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ShortlistEntry {
    pub speaker: String,
    /// (theme id, theme title, similarity)
    pub themes: Vec<(String, String, f64)>,
    /// Why to talk to them (cloud), if available.
    pub hook: String,
    pub opener: String,
}

#[derive(Debug, Clone, Default)]
pub struct PrimeRequest {
    pub title: Option<String>,
    pub urls: Vec<String>,
    pub rules_urls: Vec<String>,
    /// "Name" or "Name, Affiliation".
    pub speakers: Vec<String>,
    pub languages: Vec<String>,
    /// Topic tag for the vocabulary tally (default: the title's slug).
    pub tag: Option<String>,
    /// Open or extend this course's shared preset with the primed vocabulary and
    /// speakers (`tl prime --course <slug>`).
    pub course: Option<String>,
    /// Draft "talk to X about Y" hooks with Claude (needs credentials).
    pub cloud_hooks: bool,
}

impl Prime {
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn default_path(&self, cfg: &Config) -> PathBuf {
        cfg.priming.dir.join(format!("{}.json", slug(&self.title)))
    }

    /// The expected speaker whose name best matches `name` (ASR spellings vary).
    pub fn match_speaker(&self, name: &str) -> Option<&ExpectedSpeaker> {
        let heard = name_tokens(name);
        if heard.is_empty() {
            return None;
        }
        self.speakers
            .iter()
            .map(|s| {
                let known = name_tokens(&s.name);
                let score: f64 = heard
                    .iter()
                    .map(|h| known.iter().map(|k| similarity(h, k)).fold(0.0, f64::max))
                    .sum::<f64>()
                    / heard.len() as f64;
                (score, s)
            })
            .filter(|(score, _)| *score >= 0.75)
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, s)| s)
    }

    /// Lines shown before capture starts: the model's reading, then the verbatim quotes.
    pub fn rules_text(&self) -> String {
        let r = &self.rules;
        let verdict = match r.recording.as_str() {
            "allowed" => "attendees may record",
            "not_allowed" => "attendees may NOT record",
            "ask_first" => "ask before recording",
            _ => "unclear: check with the organisers",
        };
        let mut s = format!("Recording rules (model's reading, check the quotes): {verdict}");
        if !r.summary.is_empty() {
            s.push_str(&format!(". {}", r.summary));
        }
        if r.excerpts.is_empty() {
            s.push_str("\n  (the pages say nothing about recording)");
        }
        for e in &r.excerpts {
            s.push_str(&format!("\n  > {e}"));
        }
        s
    }
}

/// Do most of the significant words of `value` occur in `text` (lowercase)?
fn grounded(value: &str, text: &str) -> bool {
    let words: Vec<String> = value
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 3)
        .map(str::to_lowercase)
        .filter(|w| !matches!(w.as_str(), "the" | "and" | "university" | "of"))
        .collect();
    if words.is_empty() {
        return true;
    }
    let found = words.iter().filter(|w| text.contains(w.as_str())).count();
    found as f64 / words.len() as f64 >= 0.6
}

fn name_tokens(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= 2)
        .map(|t| t.to_lowercase())
        .filter(|t| !matches!(t.as_str(), "dr" | "prof" | "mr" | "ms" | "mrs"))
        .collect()
}

/// 1 − normalised edit distance.
pub fn similarity(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            cur.push(
                (prev[j] + (ca != cb) as usize)
                    .min(prev[j + 1] + 1)
                    .min(cur[j] + 1),
            );
        }
        prev = cur;
    }
    1.0 - prev[b.len()] as f64 / a.len().max(b.len()).max(1) as f64
}

/// Fetch a page and return (title, readable text).
pub fn fetch_page(url: &str) -> Result<(String, String)> {
    let http = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30))
        .user_agent("talk-listener/0.1 (event priming)")
        .build()?;
    let resp = http
        .get(url)
        .send()
        .with_context(|| format!("fetching {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("{url} returned {status}");
    }
    let body = resp.text()?;
    let title = body
        .find("<title")
        .and_then(|p| body[p..].find('>').map(|q| p + q + 1))
        .and_then(|start| {
            body[start..]
                .find("</title>")
                .map(|end| &body[start..start + end])
        })
        .map(|t| html_to_text(t).trim().to_string())
        .unwrap_or_default();
    let text = if body.trim_start().starts_with('<') {
        html_to_text(&body)
    } else {
        body
    };
    Ok((title, text))
}

const RULE_WORDS: [&str; 19] = [
    "record",
    "photo",
    "film",
    "livestream",
    "live stream",
    "camera",
    "consent",
    "chatham house",
    "off the record",
    "aufnahme",
    "aufzeichn",
    "fotograf",
    "registrazion",
    "registrare",
    "riprese",
    "enregistr",
    "filmer",
    "media policy",
    "streaming",
];

/// Verbatim sentences mentioning recording rules (at most 8). Headings and link labels
/// ("Video recording (MP4) - 833.") are skipped: a sentence needs six words, or end
/// punctuation and no digits.
pub fn rules_excerpts(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in text.lines() {
        for sentence in line.split_inclusive(['.', '!', '?']) {
            let s = sentence.trim();
            let lower = s.to_lowercase();
            let words = s.split_whitespace().count();
            let sentence_like = words >= 6
                || (words >= 3
                    && s.ends_with(['.', '!', '?'])
                    && !s.chars().any(|c| c.is_ascii_digit()));
            if sentence_like
                && RULE_WORDS.iter().any(|w| lower.contains(w))
                && !out.iter().any(|o| o == s)
            {
                out.push(truncate_chars(s, 400).to_string());
            }
        }
        if out.len() >= 8 {
            break;
        }
    }
    out
}

const EXTRACT_SYSTEM: &str = "\
You extract event details from the text of web pages about a talk, panel or round table, \
for someone who will attend it. Use only what the pages say; leave a field empty when the \
pages do not say. Fields:
- title, abstract (the session description, condensed to at most 120 words), date, venue
- languages: ISO 639-1 codes of the language(s) the session will be held in, if stated or \
obvious from the page language
- speakers: everyone presenting, moderating or on the panel, with affiliation, role \
(speaker, moderator, panelist), a short bio and up to 5 topics they are known for
- recording: whether ATTENDEES may record audio themselves: allowed, not_allowed, ask_first \
(needs consent or organiser approval), or unclear. Only answer allowed or not_allowed when \
the pages say so explicitly. The organisers filming or streaming the session, or publishing \
its video, says nothing about attendees recording: that alone is unclear.
- recording_summary: one sentence quoting or closely paraphrasing what the pages say about \
recording, photos or streaming; empty if they say nothing. Do not mention rules (such as \
the Chatham House rule) the pages do not state.
- vocabulary: up to 200 single words specific to this event's topic that a speech \
transcription model is likely to misrecognize: surnames, product and project names, \
methods, datasets, jargon. Single words only (surnames, not full names); no generic \
words a transcription model has no trouble with. Most important first.";

#[derive(Debug, Deserialize)]
struct ExtractOut {
    #[serde(default)]
    title: String,
    #[serde(default, rename = "abstract")]
    abstract_text: String,
    #[serde(default)]
    date: String,
    #[serde(default)]
    venue: String,
    #[serde(default)]
    languages: Vec<String>,
    #[serde(default)]
    speakers: Vec<ExpectedSpeaker>,
    #[serde(default)]
    recording: String,
    #[serde(default)]
    recording_summary: String,
    #[serde(default)]
    vocabulary: Vec<String>,
}

fn extract_schema() -> Value {
    let s = |n: usize| json!({"type": "string", "maxLength": n});
    json!({
        "type": "object",
        "properties": {
            "title": s(200),
            "abstract": s(900),
            "date": s(60),
            "venue": s(120),
            "languages": {"type": "array", "maxItems": 3, "items": s(5)},
            "speakers": {"type": "array", "maxItems": 15, "items": {
                "type": "object",
                "properties": {
                    "name": s(80), "affiliation": s(120), "role": s(40), "bio": s(400),
                    "topics": {"type": "array", "maxItems": 5, "items": s(60)},
                },
                "required": ["name", "affiliation", "role", "bio", "topics"],
                "additionalProperties": false,
            }},
            "recording": {"type": "string", "enum": ["allowed", "not_allowed", "ask_first", "unclear"]},
            "recording_summary": s(300),
            "vocabulary": {"type": "array", "maxItems": 200, "items": s(40)},
        },
        "required": ["title", "abstract", "date", "venue", "languages", "speakers", "recording", "recording_summary", "vocabulary"],
        "additionalProperties": false,
    })
}

/// The most vocabulary words a prime keeps.
pub const VOCAB_MAX: usize = 100;

/// Pick the primed vocabulary: candidates from the extraction model plus the speaker
/// names, affiliations and topics, kept when they occur on the pages and are words the
/// transcription model has to assemble from many pieces, ranked by how often the pages
/// mention them and boosted by how often they proved worth priming for this topic tag
/// before. Stored in the pages' own spelling (`Kubernetes`, not `kubernetes`), so
/// transcript corrections read naturally.
fn select_vocabulary(
    cfg: &Config,
    p: &Prime,
    candidates: Vec<String>,
    page_text: &str,
) -> Vec<String> {
    let lang = p.languages.first().map(String::as_str).unwrap_or("en");
    let Some(tok) = crate::asr::tokenizer::Tokenizer::for_language(cfg, lang) else {
        return Vec::new();
    };
    // How often each word occurs on the pages (lowercase).
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for w in page_text.split(|c: char| !c.is_alphanumeric()) {
        *counts.entry(w).or_default() += 1;
    }
    // Seed with the essentials even when the model's list is thin.
    let mut seeds: Vec<&str> = candidates.iter().map(String::as_str).collect();
    seeds.push(p.title.as_str());
    for s in &p.speakers {
        seeds.push(s.name.as_str());
        seeds.push(s.affiliation.as_str());
        seeds.extend(s.topics.iter().map(String::as_str));
    }
    let tally = crate::vocab::VocabTally::load(cfg);
    let mut seen = std::collections::HashSet::new();
    let mut scored: Vec<(f64, String)> = Vec::new();
    for word in seeds
        .iter()
        .flat_map(|c| c.split(|ch: char| !ch.is_alphanumeric() && ch != '-' && ch != '\''))
        .filter(|w| w.chars().count() >= 4)
    {
        let lower = word.to_lowercase();
        if !seen.insert(lower.clone()) {
            continue;
        }
        let Some(&occ) = counts.get(lower.as_str()) else {
            continue; // not on the pages: an invention, or a word-form mismatch
        };
        if !tok.unknown(&lower) {
            continue; // the transcription model already writes this easily
        }
        let boost = tally.count(&p.topic_tag, &lower) as f64;
        scored.push((occ as f64 * (1.0 + boost), word.to_string()));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.to_lowercase().cmp(&b.1.to_lowercase())));
    tracing::info!(
        "vocabulary: {} candidates, kept the top {} unknown to the {lang} model",
        scored.len(),
        scored.len().min(VOCAB_MAX)
    );
    scored
        .into_iter()
        .take(VOCAB_MAX)
        .map(|(_, w)| w)
        .collect()
}

/// Fetch and extract. `model` is the local LLM or Claude (public page text only).
pub fn prime(cfg: &Config, model: &dyn JsonModel, req: &PrimeRequest) -> Result<Prime> {
    if req.urls.is_empty() && req.speakers.is_empty() {
        bail!("give at least one --url or --speaker");
    }
    let mut pages = Vec::new();
    for url in req.urls.iter().chain(&req.rules_urls) {
        tracing::info!("fetching {url}");
        let (title, text) = fetch_page(url)?;
        pages.push((url.clone(), title, text));
    }
    let mut p = Prime {
        title: req.title.clone().unwrap_or_default(),
        urls: pages.iter().map(|x| x.0.clone()).collect(),
        fetched_at: crate::store::now_rfc3339(),
        extracted_by: model.describe(),
        ..Default::default()
    };
    // Verbatim rule excerpts from every page.
    for (_, _, text) in &pages {
        for e in rules_excerpts(text) {
            if !p.rules.excerpts.contains(&e) && p.rules.excerpts.len() < 8 {
                p.rules.excerpts.push(e);
            }
        }
    }
    if !pages.is_empty() {
        let limit = if model.max_input_chars() > 100_000 {
            model.max_input_chars()
        } else {
            cfg.priming.local_max_chars
        };
        let mut user = String::new();
        for (url, title, text) in &pages {
            user.push_str(&format!("=== {url} ({title})\n{text}\n\n"));
        }
        let total = user.chars().count();
        if total > limit {
            tracing::warn!(
                "page text is {total} characters; only the first {limit} go to {} \
                 (use --cloud for long pages)",
                model.describe()
            );
            user = truncate_chars(&user, limit).to_string();
        }
        let page_text = user.to_lowercase();
        let out: ExtractOut = serde_json::from_value(model.json(
            "prime",
            EXTRACT_SYSTEM,
            &user,
            &extract_schema(),
            4000,
        )?)
        .context("priming output")?;
        if p.title.is_empty() {
            p.title = out.title;
        }
        p.abstract_text = out.abstract_text;
        // Small models fill fields from general knowledge; keep only what the pages say.
        let keep = |v: String| {
            if grounded(&v, &page_text) {
                v
            } else {
                String::new()
            }
        };
        p.date = keep(out.date);
        p.venue = keep(out.venue);
        p.languages = out
            .languages
            .into_iter()
            .map(|l| crate::asr::multilingual::base_language(&l))
            .filter(|l| l.len() == 2)
            .collect();
        p.speakers = out
            .speakers
            .into_iter()
            .filter(|s| !s.name.trim().is_empty() && grounded(&s.name, &page_text))
            .map(|mut s| {
                if !grounded(&s.affiliation, &page_text) {
                    s.affiliation.clear();
                }
                s
            })
            .collect();
        p.rules.recording = out.recording;
        p.rules.summary = out.recording_summary;
        // A verdict with nothing on the pages to back it is a guess.
        if p.rules.excerpts.is_empty() {
            p.rules.recording = "unclear".into();
            p.rules.summary.clear();
        }
        p.vocabulary = select_vocabulary(cfg, &p, out.vocabulary, &page_text);
    }
    if p.title.is_empty() {
        p.title = pages
            .first()
            .map(|x| x.1.clone())
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| "session".into());
    }
    if p.rules.recording.is_empty() {
        p.rules.recording = "unclear".into();
    }
    for s in &req.speakers {
        let (name, aff) = s.split_once(',').unwrap_or((s, ""));
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        match p
            .speakers
            .iter_mut()
            .find(|e| e.name.eq_ignore_ascii_case(name))
        {
            Some(e) if e.affiliation.is_empty() => e.affiliation = aff.trim().into(),
            Some(_) => {}
            None => p.speakers.push(ExpectedSpeaker {
                name: name.into(),
                affiliation: aff.trim().into(),
                ..Default::default()
            }),
        }
    }
    if !req.languages.is_empty() {
        p.languages = req.languages.clone();
    }
    p.topic_tag = req
        .tag
        .clone()
        .unwrap_or_else(|| slug(&p.title))
        .trim()
        .to_lowercase();
    Ok(p)
}

/// Which speakers to talk to, about what: speaker bios vs my profile themes (local
/// embeddings), plus a drafted hook per speaker from Claude when `cloud` is given.
pub fn shortlist(
    cfg: &Config,
    p: &mut Prime,
    profile: &Profile,
    cloud: Option<&CloudClient>,
) -> Result<()> {
    let embed = EmbedClient::connect(&cfg.embed)?;
    let corpus = Corpus::open(cfg)?;
    let themes: Vec<_> = profile.active_themes().cloned().collect();
    if themes.is_empty() || p.speakers.is_empty() {
        return Ok(());
    }
    let theme_embs = corpus.theme_embeddings(
        &embed,
        &themes.iter().map(|t| t.embed_text()).collect::<Vec<_>>(),
    )?;
    let speaker_texts: Vec<String> = p
        .speakers
        .iter()
        .map(|s| {
            format!(
                "{} ({}). {} Topics: {}",
                s.name,
                s.affiliation,
                s.bio,
                s.topics.join(", ")
            )
        })
        .collect();
    let embs = embed.embed_queries(&speaker_texts)?;
    p.shortlist.clear();
    for (s, e) in p.speakers.iter().zip(&embs) {
        let mut sims: Vec<(usize, f64)> = theme_embs
            .iter()
            .enumerate()
            .map(|(k, t)| (k, cosine(e, t)))
            .collect();
        sims.sort_by(|a, b| b.1.total_cmp(&a.1));
        let matched: Vec<(String, String, f64)> = sims
            .iter()
            .take(2)
            .filter(|(_, sim)| *sim >= cfg.profile.prefilter_sim)
            .map(|&(k, sim)| {
                (
                    themes[k].id.clone(),
                    themes[k].title.clone(),
                    (sim * 1000.0).round() / 1000.0,
                )
            })
            .collect();
        if !matched.is_empty() {
            p.shortlist.push(ShortlistEntry {
                speaker: s.name.clone(),
                themes: matched,
                ..Default::default()
            });
        }
    }
    p.shortlist
        .sort_by(|a, b| b.themes[0].2.total_cmp(&a.themes[0].2));

    if let Some(client) = cloud
        && !p.shortlist.is_empty()
    {
        let system = format!(
            "You help a conference attendee decide whom to talk to and about what. Base every \
             suggestion on the speaker's public bio and on the attendee's profile; be concrete \
             and brief.\n\nAbout the attendee:\n{}",
            profile.render()
        );
        let mut user = format!("Event: {}\n{}\n\nSpeakers:\n", p.title, p.abstract_text);
        for s in &p.speakers {
            user.push_str(&format!(
                "- {} ({}, {}): {} Topics: {}\n",
                s.name,
                s.affiliation,
                s.role,
                s.bio,
                s.topics.join(", ")
            ));
        }
        user.push_str(&format!(
            "\nShortlisted by profile similarity: {}\n\nFor each shortlisted speaker worth \
             approaching, write why (what of the attendee's connects to what of theirs) and a \
             one-sentence opener. Skip speakers with no real connection.",
            p.shortlist
                .iter()
                .map(|e| e.speaker.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
        let schema = json!({
            "type": "object",
            "properties": {"hooks": {"type": "array", "items": {
                "type": "object",
                "properties": {"speaker": {"type": "string"}, "why": {"type": "string"},
                               "opener": {"type": "string"}},
                "required": ["speaker", "why", "opener"],
                "additionalProperties": false,
            }}},
            "required": ["hooks"],
            "additionalProperties": false,
        });
        match client.call(
            "prime-hooks",
            &system,
            &user,
            &schema,
            client.config().max_tokens,
        ) {
            Ok(r) => {
                tracing::info!("shortlist hooks: ${:.4}", r.cost_usd);
                for h in r.value["hooks"].as_array().into_iter().flatten() {
                    let name = h["speaker"].as_str().unwrap_or("");
                    if let Some(e) = p
                        .shortlist
                        .iter_mut()
                        .find(|e| e.speaker.eq_ignore_ascii_case(name))
                    {
                        e.hook = h["why"].as_str().unwrap_or("").to_string();
                        e.opener = h["opener"].as_str().unwrap_or("").to_string();
                    }
                }
            }
            Err(e) => tracing::warn!("shortlist hooks failed: {e:#}"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rule_excerpts_are_verbatim() {
        let text = "Welcome to the summit.\nVideo recording (MP4) - 833.\nPlease note: audio recording of sessions is not permitted. \
                    Photos are fine. The panel follows the Chatham House rule.\nLunch at 12.";
        let ex = rules_excerpts(text);
        assert_eq!(
            ex,
            vec![
                "Please note: audio recording of sessions is not permitted.",
                "Photos are fine.",
                "The panel follows the Chatham House rule."
            ]
        );
    }

    #[test]
    fn speaker_names_match_fuzzily() {
        let p = Prime {
            speakers: vec![
                ExpectedSpeaker {
                    name: "Dr. Grace Hopper".into(),
                    ..Default::default()
                },
                ExpectedSpeaker {
                    name: "Alan Turing".into(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        assert_eq!(
            p.match_speaker("grace hoper").unwrap().name,
            "Dr. Grace Hopper"
        );
        assert_eq!(p.match_speaker("Turing").unwrap().name, "Alan Turing");
        assert!(p.match_speaker("Ada Lovelace").is_none());
        assert!(p.match_speaker("").is_none());
    }

    #[test]
    fn grounding_drops_invented_fields() {
        let page = "huge graph analysis with webgraph. speaker: sebastiano vigna. room ub2.252a";
        assert!(grounded("Sebastiano Vigna", page));
        assert!(!grounded("University of Pisa / INRIA", page));
        assert!(grounded("UB2.252A", page));
        assert!(grounded("", page));
    }

    #[test]
    fn vocabulary_is_grounded_unknown_and_tally_boosted() {
        if !crate::paths::models_root().join("asr/tokenizer.model").exists() {
            return; // models not fetched: skip, not fail
        }
        let mut cfg = Config::default();
        let dir = std::env::temp_dir().join("tl-prime-vocab-test");
        let _ = std::fs::remove_dir_all(&dir);
        cfg.priming.dir = dir.clone();
        let p = Prime {
            title: "WebGraph and huge graphs".into(),
            languages: vec!["en".into()],
            speakers: vec![ExpectedSpeaker {
                name: "Sebastiano Vigna".into(),
                ..Default::default()
            }],
            topic_tag: "graphs".into(),
            ..Default::default()
        };
        let page = "webgraph webgraph webgraph vigna the and about";
        // "Pisazzz" is invented (not on the pages); "the"/"about" never come up as
        // candidates because they are known words.
        let cands = vec!["WebGraph".to_string(), "Vigna".to_string(), "Pisazzz".to_string()];
        let v = select_vocabulary(&cfg, &p, cands, page);
        assert_eq!(v, vec!["WebGraph".to_string(), "Vigna".to_string()]);

        // A word that proved itself in past transcripts ranks above a more frequent one.
        let mut tally = crate::vocab::VocabTally::load(&cfg);
        let mut used = HashMap::new();
        used.insert("vigna".to_string(), 5);
        tally.record(&cfg, "graphs", &used).unwrap();
        let v2 = select_vocabulary(
            &cfg,
            &p,
            vec!["WebGraph".into(), "Vigna".into()],
            page,
        );
        assert_eq!(v2, vec!["Vigna".to_string(), "WebGraph".to_string()]);
    }

    #[test]
    fn prime_json_roundtrip() {
        let p = Prime {
            title: "Panel".into(),
            abstract_text: "About inference.".into(),
            languages: vec!["it".into()],
            shortlist: vec![ShortlistEntry {
                speaker: "Grace".into(),
                themes: vec![("rust".into(), "Rust".into(), 0.61)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let v = serde_json::to_value(&p).unwrap();
        assert_eq!(v["abstract"], "About inference.");
        let back: Prime = serde_json::from_value(v).unwrap();
        assert_eq!(back, p);
    }
}
