//! Priming vocabulary: what it is for and what came of it.
//!
//! `tl prime` stores up to 100 topic words the transcription model likely does not know
//! (`Prime::vocabulary`). The ASR itself cannot take them as biasing input (its only
//! conditioning is a language index), so [`VocabBias`] applies them after the fact: a
//! heard word that the ASR tokenizer itself has to assemble from many pieces — the same
//! test that qualified the primed words — and that closely matches a primed word is
//! rewritten to the primed spelling. Words the model writes with one or two pieces are
//! left alone even when they look similar, which keeps common words from being "fixed"
//! into jargon.
//!
//! Every primed word that then occurs in the transcript (heard correctly or corrected)
//! is counted per topic tag in `<priming.dir>/vocab-tally.json`, so later `tl prime` runs
//! for the same tag can favour words that proved their worth.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::asr::Segment;
use crate::asr::tokenizer::Tokenizer;
use crate::config::Config;

/// How close a heard word must be to a primed word to be corrected.
const MATCH_SIMILARITY: f64 = 0.75;
/// Heard words shorter than this are never rewritten.
const MIN_CORE_CHARS: usize = 4;

/// The primed words applied to ASR output, plus a running usage tally.
pub struct VocabBias {
    /// (as printed by `tl prime`, lowercase) — display form first.
    words: Vec<(String, String)>,
    tok: Tokenizer,
    /// Lowercase word → times it occurred in the transcript so far.
    used: HashMap<String, usize>,
    corrections: usize,
}

impl VocabBias {
    /// Build the bias for `words` (already chosen by priming) and the language actually
    /// transcribed. Words the session's model knows well are dropped, so the list stays
    /// honest when the primed language and the session language differ. `None` when
    /// nothing applies.
    pub fn build(cfg: &Config, lang: &str, words: &[String]) -> Option<Self> {
        if words.is_empty() {
            return None;
        }
        let tok = Tokenizer::for_language(cfg, lang)?;
        let mut seen = HashSet::new();
        let words: Vec<(String, String)> = words
            .iter()
            .filter(|w| {
                let lower = w.to_lowercase();
                seen.insert(lower.clone()) && tok.unknown(&lower)
            })
            .map(|w| (w.clone(), w.to_lowercase()))
            .collect();
        if words.is_empty() {
            tracing::warn!(
                "primed vocabulary is all known to the {lang} model; nothing to bias"
            );
            return None;
        }
        tracing::info!(
            "priming vocabulary: {} words bias the {} transcription",
            words.len(),
            lang
        );
        Some(Self {
            words,
            tok,
            used: HashMap::new(),
            corrections: 0,
        })
    }

    pub fn corrections(&self) -> usize {
        self.corrections
    }

    /// Lowercase primed word → times it occurred in the transcript so far.
    pub fn used(&self) -> &HashMap<String, usize> {
        &self.used
    }

    /// Rewrite a segment's text toward the primed words and count what got used.
    pub fn apply(&mut self, seg: &mut Segment) {
        let mut out = String::with_capacity(seg.text.len());
        for (i, token) in seg.text.split(' ').enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(&self.correct_token(token));
        }
        if out != seg.text {
            seg.text = out;
        }
    }

    fn correct_token(&mut self, token: &str) -> String {
        let core_len = token
            .trim_matches(|c: char| !c.is_alphanumeric())
            .chars()
            .count();
        if core_len < MIN_CORE_CHARS {
            return token.to_string();
        }
        let (prefix, core, suffix) = split_token(token);
        let lower = core.to_lowercase();
        for (display, word) in &self.words {
            if lower == *word {
                *self.used.entry(word.clone()).or_insert(0) += 1;
                // Keep the primed spelling, including capitalisation.
                return format!("{prefix}{display}{suffix}");
            }
        }
        if !self.tok.unknown(&lower) {
            return token.to_string(); // the model writes it easily: believe it
        }
        let mut best: Option<(f64, usize)> = None;
        for (i, (_, word)) in self.words.iter().enumerate() {
            let sim = crate::prime::similarity(&lower, word);
            if sim >= MATCH_SIMILARITY && best.is_none_or(|(b, _)| sim > b) {
                best = Some((sim, i));
            }
        }
        match best {
            Some((sim, i)) => {
                // Clone before the tally mutates `self`.
                let (shown, word) = self.words[i].clone();
                self.corrections += 1;
                *self.used.entry(word).or_insert(0) += 1;
                tracing::debug!("vocabulary: {core} → {shown} ({sim:.2})");
                format!("{prefix}{shown}{suffix}")
            }
            None => token.to_string(),
        }
    }
}

/// `token` → (leading punctuation, alphanumeric core, trailing punctuation).
fn split_token(token: &str) -> (&str, &str, &str) {
    let core_start = token
        .find(char::is_alphanumeric)
        .unwrap_or(token.len());
    let prefix = &token[..core_start];
    let rest = &token[core_start..];
    let core_len = rest
        .rfind(char::is_alphanumeric)
        .map(|i| i + rest[i..].chars().next().map_or(1, char::len_utf8))
        .unwrap_or(0);
    let (core, suffix) = rest.split_at(core_len);
    (prefix, core, suffix)
}

/// tag → lowercase word → times it occurred in transcripts of primed sessions.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VocabTally(HashMap<String, HashMap<String, usize>>);

impl VocabTally {
    pub fn path(cfg: &Config) -> PathBuf {
        cfg.priming.dir.join("vocab-tally.json")
    }

    pub fn load(cfg: &Config) -> Self {
        match std::fs::read_to_string(Self::path(cfg)) {
            Ok(text) => serde_json::from_str(&text).unwrap_or_else(|e| {
                tracing::warn!("vocabulary tally unreadable, starting fresh: {e}");
                Self::default()
            }),
            Err(_) => Self::default(),
        }
    }

    /// Times `word` (lowercase) occurred for `tag`, zero when unknown.
    pub fn count(&self, tag: &str, word: &str) -> usize {
        self.0.get(tag).and_then(|w| w.get(word)).copied().unwrap_or(0)
    }

    /// Add this session's usage under `tag` and save.
    pub fn record(&mut self, cfg: &Config, tag: &str, used: &HashMap<String, usize>) -> Result<()> {
        if used.is_empty() {
            return Ok(());
        }
        let words = self.0.entry(tag.to_string()).or_default();
        for (word, n) in used {
            *words.entry(word.clone()).or_insert(0) += n;
        }
        if let Some(dir) = Self::path(cfg).parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(Self::path(cfg), serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok() -> Tokenizer {
        // Knows the common words, one piece each; everything else is many pieces.
        Tokenizer::from_pieces(
            ["\u{2581}the", "\u{2581}and", "\u{2581}about", "\u{2581}data"]
                .map(String::from),
        )
    }

    fn bias(words: &[&str]) -> VocabBias {
        let words: Vec<String> = words.iter().map(|w| w.to_string()).collect();
        VocabBias {
            words: words
                .iter()
                .map(|w| (w.clone(), w.to_lowercase()))
                .collect(),
            tok: tok(),
            used: HashMap::new(),
            corrections: 0,
        }
    }

    fn segment(text: &str) -> Segment {
        Segment {
            slot: 0,
            t_start: 0.0,
            t_end: 1.0,
            text: text.into(),
            overlap: false,
        }
    }

    #[test]
    fn corrects_unknown_near_misses() {
        let mut b = bias(&["Kubernetes", "Vigna"]);
        let mut seg = segment("we deploy kubernetis on the cloud");
        b.apply(&mut seg);
        assert_eq!(seg.text, "we deploy Kubernetes on the cloud");
        assert_eq!(b.corrections(), 1);
        assert_eq!(b.used.get("kubernetes"), Some(&1));
    }

    #[test]
    fn leaves_easy_words_alone() {
        let mut b = bias(&["Aboutface"]);
        // "about" is a single piece: never rewritten, however similar the primed word.
        let mut seg = segment("the data about it");
        b.apply(&mut seg);
        assert_eq!(seg.text, "the data about it");
        assert_eq!(b.corrections(), 0);
    }

    #[test]
    fn exact_hit_keeps_primed_spelling() {
        let mut b = bias(&["Kubernetes"]);
        let mut seg = segment("kubernetes, right?");
        b.apply(&mut seg);
        assert_eq!(seg.text, "Kubernetes, right?");
        assert_eq!(b.corrections(), 0); // a fix-up, not a correction
        assert_eq!(b.used.get("kubernetes"), Some(&1));
    }

    #[test]
    fn punctuation_stays_attached() {
        let mut b = bias(&["Webgraph"]);
        let mut seg = segment("we use webgraph.");
        b.apply(&mut seg);
        assert_eq!(seg.text, "we use Webgraph.");
    }

    #[test]
    fn tally_roundtrip() {
        let dir = std::env::temp_dir().join("tl-vocab-tally-test");
        let _ = std::fs::remove_dir_all(&dir);
        let mut cfg = Config::default();
        cfg.priming.dir = dir.clone();
        let t = VocabTally::load(&cfg);
        assert_eq!(t.count("ml", "kubernetes"), 0);
        let mut used = HashMap::new();
        used.insert("kubernetes".to_string(), 3);
        let mut t = t;
        t.record(&cfg, "ml", &used).unwrap();
        let t2 = VocabTally::load(&cfg);
        assert_eq!(t2.count("ml", "kubernetes"), 3);
        assert_eq!(t2.count("other", "kubernetes"), 0);
    }
}
