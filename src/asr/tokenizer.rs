//! The transcription models' SentencePiece vocabularies: which words the models "know".
//!
//! Both ASR models ship a `tokenizer.model` (a protobuf `ModelProto` whose field 1 is the
//! repeated `SentencePiece` list). A word the tokenizer covers with one or two pieces is
//! well inside the model's vocabulary; a word it can only assemble from many pieces (or
//! from single characters) is one the decoder is likely to mangle. `Tokenizer::unknown`
//! is that check, used by priming (pick vocabulary words the model does not know) and by
//! the pipeline's post-ASR correction (only rewrite heard words that are themselves
//! unusual).
//!
//! Parsing is a minimal protobuf walk over the piece list; normalizer specs are skipped
//! and matching is greedy longest-piece, an approximation of unigram Viterbi that is
//! enough for a known/unknown verdict.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result};

use crate::config::Config;

/// A word assembled from at least this many pieces is treated as unknown.
const UNKNOWN_PIECES: usize = 3;

#[derive(Debug, Clone)]
pub struct Tokenizer {
    /// SentencePiece pieces, `▁`-prefixed where they start a word.
    pieces: HashSet<String>,
}

impl Tokenizer {
    /// The pieces a tokenizer is built from (tests; also used to parse model files).
    pub fn from_pieces(pieces: impl IntoIterator<Item = String>) -> Self {
        Self {
            pieces: pieces.into_iter().collect(),
        }
    }

    /// Parse a `tokenizer.model` file.
    pub fn from_model(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)
            .with_context(|| format!("reading tokenizer {}", path.display()))?;
        let pieces = parse_pieces(&data)
            .with_context(|| format!("parsing tokenizer {}", path.display()))?;
        Ok(Self {
            pieces: pieces.into_iter().collect(),
        })
    }

    /// The tokenizer of the model that transcribes `lang`, or `None` when its file is
    /// missing (fetch the models with scripts/fetch-models.sh).
    pub fn for_language(cfg: &Config, lang: &str) -> Option<Self> {
        let path = if crate::asr::is_english(lang) {
            &cfg.models.asr_dir
        } else {
            &cfg.models.multilingual_dir
        }
        .join("tokenizer.model");
        match Self::from_model(&path) {
            Ok(t) => Some(t),
            Err(e) => {
                tracing::warn!("vocabulary check unavailable: {e:#}");
                None
            }
        }
    }

    /// Pieces greedy longest-match needs to write `word` (lowercase; a word starting
    /// piece covers the leading `▁`). Uncovered characters count one each.
    pub fn piece_count(&self, word: &str) -> usize {
        let w = format!("\u{2581}{}", word.to_lowercase());
        let chars: Vec<char> = w.chars().collect();
        let (mut i, mut n) = (0usize, 0usize);
        while i < chars.len() {
            let mut matched = 0usize;
            for j in (1..=chars.len() - i).rev() {
                let piece: String = chars[i..i + j].iter().collect();
                if self.pieces.contains(&piece) {
                    matched = j;
                    break;
                }
            }
            n += 1;
            i += matched.max(1);
        }
        n
    }

    /// True when the model likely does not know `word`: it takes three or more pieces
    /// to write it, so the decoder assembles it from parts and is prone to mishear it.
    /// Short words (three characters or fewer) are always taken as known: too many
    /// common words fall in that range for the check to be worth anything.
    pub fn unknown(&self, word: &str) -> bool {
        word.chars().count() > 3 && self.piece_count(word) >= UNKNOWN_PIECES
    }
}

/// The `piece` strings of every `SentencePiece` entry in a `ModelProto`.
fn parse_pieces(data: &[u8]) -> Result<Vec<String>> {
    let mut pieces = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let (header, next) = varint(data, pos).context("tokenizer proto header")?;
        pos = next;
        match (header >> 3, header & 7) {
            // repeated SentencePiece pieces = 1
            (1, 2) => {
                let (len, next) = varint(data, pos).context("piece length")?;
                pos = next;
                let end = pos
                    .checked_add(len as usize)
                    .filter(|&e| e <= data.len())
                    .context("piece runs past the file")?;
                if let Some(piece) = parse_piece(&data[pos..end]) {
                    pieces.push(piece);
                }
                pos = end;
            }
            (field, 0) => {
                let (_, next) = varint(data, pos)
                    .with_context(|| format!("varint field {field}"))?;
                pos = next;
            }
            (_, 1) => pos += 8,
            (_, 2) => {
                let (len, next) = varint(data, pos).context("nested message length")?;
                pos = next
                    .checked_add(len as usize)
                    .filter(|&e| e <= data.len())
                    .context("nested message runs past the file")?;
            }
            (_, 5) => pos += 4,
            _ => anyhow::bail!("unsupported wire type at byte {pos}"),
        }
    }
    if pieces.is_empty() {
        anyhow::bail!("no pieces in tokenizer proto");
    }
    Ok(pieces)
}

/// A `SentencePiece` message: field 1 is the piece text.
fn parse_piece(msg: &[u8]) -> Option<String> {
    let mut pos = 0usize;
    while pos < msg.len() {
        let Ok((header, next)) = varint(msg, pos) else {
            return None;
        };
        pos = next;
        match (header >> 3, header & 7) {
            (1, 2) => {
                let (len, next) = varint(msg, pos).ok()?;
                let end = next.checked_add(len as usize)?;
                if end > msg.len() {
                    return None;
                }
                return Some(String::from_utf8_lossy(&msg[next..end]).into_owned());
            }
            (field, 0) => {
                // type (3) and score (2) are not needed: the piece set is all we use.
                let _ = field;
                let (_, next) = varint(msg, pos).ok()?;
                pos = next;
            }
            (_, 1) => pos += 8,
            (_, 2) => {
                let (len, next) = varint(msg, pos).ok()?;
                pos = next.checked_add(len as usize)?;
            }
            (_, 5) => pos += 4,
            _ => return None,
        }
    }
    None
}

fn varint(data: &[u8], start: usize) -> Result<(u64, usize)> {
    let (mut value, mut shift) = (0u64, 0u32);
    let mut pos = start;
    while pos < data.len() && pos - start < 10 {
        let byte = data[pos];
        value |= ((byte & 0x7f) as u64) << shift;
        pos += 1;
        if byte & 0x80 == 0 {
            return Ok((value, pos));
        }
        shift += 7;
    }
    anyhow::bail!("truncated varint at byte {start}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal `ModelProto`: two pieces then a nested message, as a real
    /// `tokenizer.model` lays them out.
    fn proto(pieces: &[&str]) -> Vec<u8> {
        let mut out = Vec::new();
        for p in pieces {
            let piece_msg = {
                let mut m = vec![0x0a]; // field 1, wire 2
                m.push(p.len() as u8);
                m.extend_from_slice(p.as_bytes());
                m
            };
            out.push(0x0a); // field 1, wire 2
            out.push(piece_msg.len() as u8);
            out.extend_from_slice(&piece_msg);
        }
        out
    }

    fn tokenizer() -> Tokenizer {
        Tokenizer::from_pieces([
            "\u{2581}the", "\u{2581}a", "\u{2581}about", "re", "\u{2581}c", "at", "s",
        ]
        .map(String::from))
    }

    #[test]
    fn parses_piece_list() {
        let t = Tokenizer::from_model(&write_temp(&proto(&[
            "\u{2581}the",
            "\u{2581}a",
            "re",
        ])))
        .unwrap();
        assert_eq!(t.piece_count("the"), 1);
        assert_eq!(t.piece_count("a"), 1);
    }

    fn write_temp(bytes: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("tl-tokenizer-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokenizer.model");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn known_and_unknown_words() {
        let t = tokenizer();
        // "the" and "about" are single pieces; "cat" is two (▁c + at).
        assert!(!t.unknown("the"));
        assert!(!t.unknown("about"));
        assert!(!t.unknown("cat"));
        // "castes": ▁c + at + s + uncovered characters → many pieces.
        assert!(t.unknown("castes"));
        // "careless" is many pieces; "zq" has no piece coverage at all.
        assert!(t.unknown("careless"));
        assert!(t.unknown("zqqzq"));
        // Case and short words: "THE" is known, three-letter words are skipped.
        assert!(!t.unknown("THE"));
        assert!(!t.unknown("zzz"));
    }

    #[test]
    fn real_tokenizers_when_present() {
        let root = crate::paths::models_root();
        for dir in [root.join("asr"), root.join("asr-ml")] {
            let path = dir.join("tokenizer.model");
            let Ok(data) = std::fs::read(&path) else {
                continue; // models not fetched: skip, not fail
            };
            if data.is_empty() {
                continue;
            }
            let t = Tokenizer::from_model(&path).unwrap();
            assert!(!t.unknown("about"), "{} should know common words", dir.display());
            assert!(t.unknown("huggingface"), "{} should not know jargon", dir.display());
        }
    }
}
