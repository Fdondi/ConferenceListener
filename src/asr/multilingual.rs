//! Non-English path: Nemotron 3.5 multilingual streaming ASR (one stream, no speaker
//! conditioning) plus Nemotron-3 streaming diarization, merged by timestamp. Each word is
//! held until the diarizer has covered its time span, then given the slot most active
//! during it; words spoken while a second slot was active are flagged as overlap.
//!
//! Also: language ID from the multilingual model's language tags (`<it-IT>`, …).

use std::collections::{HashMap, VecDeque};

use anyhow::{Context, Result};
use parakeet_rs::sortformer::{DiarizationConfig, Sortformer, SpeakerSegment, StreamingProfile};
use parakeet_rs::{ExecutionConfig, Nemotron, NemotronMode, TokenInfo};

use super::{Delta, SpeechEngine, Word};
use crate::audio::SAMPLE_RATE;
use crate::config::Config;

/// One encoder frame of the Nemotron ASR (8× subsampled 10 ms mel frames).
const ASR_FRAME_SECS: f64 = 0.08;
/// Sortformer's samples per 80 ms output frame (subsampling 8 × hop 160).
const DIAR_FRAME_SAMPLES: u64 = 8 * 160;
/// A word still open this long after its last piece is considered complete.
const WORD_IDLE_SECS: f64 = 1.0;
/// Silence chunks fed at end of stream so the encoder's right context drains.
const FLUSH_CHUNKS: usize = 3;

pub struct MultilingualTranscriber {
    asr: Nemotron,
    diar: Sortformer,
    lang: String,
    chunk: usize,
    /// `feed` calls so far; with exactly one chunk per call, call c decodes chunk c.
    calls: u64,
    diar_fed: u64,
    words: WordAssembler,
    aligner: SlotAligner,
}

fn exec(cfg: &Config) -> ExecutionConfig {
    ExecutionConfig::new().with_intra_threads(cfg.asr.threads)
}

fn load_asr(cfg: &Config) -> Result<Nemotron> {
    let dir = &cfg.models.multilingual_dir;
    let asr = Nemotron::from_pretrained(dir, Some(exec(cfg))).with_context(|| {
        format!(
            "loading the multilingual ASR from {} (run scripts/fetch-models.sh)",
            dir.display()
        )
    })?;
    if asr.mode() != NemotronMode::Multilingual {
        anyhow::bail!(
            "{} holds the English-only Nemotron; the multilingual 3.5 model is needed",
            dir.display()
        );
    }
    Ok(asr)
}

impl MultilingualTranscriber {
    pub fn load(cfg: &Config, lang: &str) -> Result<Self> {
        let mut asr = load_asr(cfg)?;
        asr.set_target_lang(lang)
            .with_context(|| format!("language {lang:?} is not supported by the model"))?;
        // Low thresholds and padding favour recall: a missed frame only costs a guess
        // from the neighbouring speech, while a wrong slot costs attribution.
        let post = DiarizationConfig {
            onset: 0.3,
            offset: 0.2,
            pad_onset: 0.15,
            pad_offset: 0.15,
            min_duration_on: 0.0,
            min_duration_off: 0.0,
            median_window: 1,
        };
        let mut diar = Sortformer::with_config(&cfg.models.diar_onnx, Some(exec(cfg)), post)
            .with_context(|| format!("loading diarizer {}", cfg.models.diar_onnx.display()))?;
        // The offline profile does not stream through `feed`; ~1 s latency is plenty here.
        diar.set_profile(StreamingProfile::low_latency())?;
        let chunk = asr.chunk_samples();
        Ok(Self {
            asr,
            diar,
            lang: lang.to_string(),
            chunk,
            calls: 0,
            diar_fed: 0,
            words: WordAssembler::default(),
            aligner: SlotAligner::new(cfg.asr.max_speakers),
        })
    }

    fn chunk_secs(&self) -> f64 {
        self.chunk as f64 / SAMPLE_RATE as f64
    }

    /// Seconds of audio the diarizer has emitted decisions for (see `Sortformer::feed`).
    fn diar_covered_secs(&self) -> f64 {
        let p = self.diar.profile();
        let window = (p.chunk_len + p.right_context) as u64 * DIAR_FRAME_SAMPLES;
        let stride = p.chunk_len as u64 * DIAR_FRAME_SAMPLES;
        let strides = if self.diar_fed < window {
            0
        } else {
            (self.diar_fed - window) / stride + 1
        };
        (strides * stride) as f64 / SAMPLE_RATE as f64
    }

    fn take_tokens(&mut self, tokens: Vec<TokenInfo>, chunk_index: u64) {
        let base = chunk_index as f64 * self.chunk_secs();
        for t in tokens {
            if is_lang_tag(&t.text) {
                continue;
            }
            let at = base + t.local_frame as f64 * ASR_FRAME_SECS;
            tracing::trace!("piece {:?} at {at:.2}", t.text);
            if let Some(w) = self.words.push(&t.text, at) {
                self.aligner.queue(w);
            }
        }
    }
}

impl SpeechEngine for MultilingualTranscriber {
    fn chunk_samples(&self) -> usize {
        self.chunk
    }

    fn feed(&mut self, chunk: &[f32]) -> Result<Vec<Delta>> {
        let tokens = self.asr.transcribe_chunk_with_tokens(chunk)?;
        let index = self.calls;
        self.calls += 1;
        self.take_tokens(tokens, index);
        let now = self.calls as f64 * self.chunk_secs();
        if let Some(w) = self.words.flush_idle(now) {
            self.aligner.queue(w);
        }
        let segs = self.diar.feed(chunk)?;
        self.diar_fed += chunk.len() as u64;
        self.aligner.add(&segs);
        Ok(self.aligner.release(self.diar_covered_secs()))
    }

    fn finish(&mut self) -> Result<Vec<Delta>> {
        let silence = vec![0.0f32; self.chunk];
        for _ in 0..FLUSH_CHUNKS {
            let tokens = self.asr.transcribe_chunk_with_tokens(&silence)?;
            let index = self.calls;
            self.calls += 1;
            self.take_tokens(tokens, index);
        }
        if let Some(w) = self.words.finish() {
            self.aligner.queue(w);
        }
        let segs = self.diar.flush()?;
        self.aligner.add(&segs);
        Ok(self.aligner.release(f64::INFINITY))
    }

    fn language(&self) -> String {
        self.lang.clone()
    }

    fn label(&self) -> String {
        format!(
            "nemotron-3.5-asr-streaming-0.6b ({}) + Nemotron-3 diarization",
            self.lang
        )
    }
}

/// `<it-IT>` / `<en>`-style language tag pieces.
fn is_lang_tag(piece: &str) -> bool {
    let p = piece.trim();
    p.len() >= 4 && p.starts_with('<') && p.ends_with('>') && !p.contains(' ')
}

/// Builds words from SentencePiece pieces: a piece starting with a space starts a new
/// word, anything else extends the open one.
#[derive(Debug, Default)]
struct WordAssembler {
    open: Option<(Word, bool)>,
    /// A bare `▁` piece: the next piece starts a word.
    boundary: bool,
}

impl WordAssembler {
    /// Returns the previous word when `piece` starts a new one. The bool marks a word that
    /// continues one already handed on (it is glued onto it downstream).
    fn push(&mut self, piece: &str, at: f64) -> Option<(Word, bool)> {
        let starts_word = piece.starts_with(' ') || std::mem::take(&mut self.boundary);
        let text = piece.trim_start();
        if text.is_empty() {
            self.boundary = starts_word;
            return None;
        }
        if !starts_word && let Some((w, _)) = self.open.as_mut() {
            w.text.push_str(text);
            w.t1 = at + ASR_FRAME_SECS;
            return None;
        }
        let new = Word {
            text: text.to_string(),
            t0: at,
            t1: at + ASR_FRAME_SECS,
            overlap: false,
        };
        self.open.replace((new, !starts_word))
    }

    fn flush_idle(&mut self, now: f64) -> Option<(Word, bool)> {
        if self
            .open
            .as_ref()
            .is_some_and(|(w, _)| now - w.t1 > WORD_IDLE_SECS)
        {
            self.open.take()
        } else {
            None
        }
    }

    fn finish(&mut self) -> Option<(Word, bool)> {
        self.open.take()
    }
}

/// Holds words until the diarizer has covered them, then assigns slots.
struct SlotAligner {
    max_speakers: usize,
    /// (t0, t1, slot) speech intervals, in seconds.
    intervals: Vec<(f64, f64, usize)>,
    queue: VecDeque<(Word, bool)>,
    last_slot: usize,
}

impl SlotAligner {
    fn new(max_speakers: usize) -> Self {
        Self {
            max_speakers: max_speakers.clamp(1, 8),
            intervals: Vec::new(),
            queue: VecDeque::new(),
            last_slot: 0,
        }
    }

    fn queue(&mut self, w: (Word, bool)) {
        self.queue.push_back(w);
    }

    fn add(&mut self, segs: &[SpeakerSegment]) {
        let sr = SAMPLE_RATE as f64;
        self.intervals.extend(
            segs.iter()
                .filter(|s| s.speaker_id < self.max_speakers)
                .map(|s| (s.start as f64 / sr, s.end as f64 / sr, s.speaker_id)),
        );
    }

    /// Slot for a word, and whether another slot overlapped it substantially.
    fn assign(&self, w: &Word) -> (usize, bool) {
        let (a, b) = (w.t0 - 0.05, w.t1 + 0.05);
        let mut overlap: HashMap<usize, f64> = HashMap::new();
        for &(s0, s1, slot) in &self.intervals {
            let o = s1.min(b) - s0.max(a);
            if o > 0.0 {
                *overlap.entry(slot).or_default() += o;
            }
        }
        let mut ranked: Vec<(usize, f64)> = overlap.into_iter().collect();
        ranked.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
        if let Some(&(slot, _)) = ranked.first() {
            let span = (b - a).max(0.1);
            let second = ranked.get(1).is_some_and(|&(_, o)| o > 0.3 * span);
            return (slot, second);
        }
        // Diarizer missed the word: take the nearest speech within a second, else keep
        // the previous speaker.
        let nearest = self
            .intervals
            .iter()
            .map(|&(s0, s1, slot)| {
                let d = if s1 < a { a - s1 } else { (s0 - b).max(0.0) };
                (d, slot)
            })
            .filter(|&(d, _)| d <= 1.0)
            .min_by(|x, y| x.0.total_cmp(&y.0));
        (nearest.map_or(self.last_slot, |(_, s)| s), false)
    }

    /// Release words covered by the diarizer (up to `covered` seconds) as deltas.
    fn release(&mut self, covered: f64) -> Vec<Delta> {
        let mut out: Vec<Delta> = Vec::new();
        while self.queue.front().is_some_and(|(w, _)| w.t1 <= covered) {
            let (mut w, continues) = self.queue.pop_front().unwrap();
            let (slot, overlap) = self.assign(&w);
            w.overlap = overlap;
            self.last_slot = slot;
            match out.last_mut() {
                Some(d) if d.slot == slot && !continues => {
                    d.text.push(' ');
                    d.text.push_str(&w.text);
                    d.words.push(w);
                }
                _ => out.push(Delta {
                    slot,
                    text: if continues {
                        w.text.clone()
                    } else {
                        format!(" {}", w.text)
                    },
                    words: vec![w],
                }),
            }
        }
        if covered.is_finite() {
            self.intervals.retain(|i| i.1 > covered - 30.0);
        }
        out
    }
}

/// Spoken language of `samples` (16 kHz mono) from the multilingual model's language
/// tags, as `(code, share of tags)`, e.g. `("it", 0.9)`. `None` if no tag was emitted.
pub fn detect_language(cfg: &Config, samples: &[f32]) -> Result<Option<(String, f64)>> {
    let mut asr = load_asr(cfg)?;
    asr.set_target_lang("auto")?;
    let n = asr.chunk_samples();
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut text_tokens = 0usize;
    let silence = vec![0.0f32; n];
    let chunks = samples
        .chunks(n)
        .map(|c| {
            let mut v = c.to_vec();
            v.resize(n, 0.0);
            v
        })
        .chain(std::iter::repeat_n(silence, FLUSH_CHUNKS));
    for chunk in chunks {
        for t in asr.transcribe_chunk_with_tokens(&chunk)? {
            if is_lang_tag(&t.text) {
                let code = t.text.trim().trim_matches(['<', '>']).to_string();
                *counts.entry(code).or_default() += 1;
            } else {
                text_tokens += 1;
            }
        }
    }
    let total: usize = counts.values().sum();
    tracing::debug!("language tags: {counts:?}, {text_tokens} text tokens");
    // Observed with the 3.5 export: English speech is transcribed without any tag, while
    // other languages carry one. Plenty of text and no tag therefore means English.
    if total == 0 && text_tokens >= 20 {
        return Ok(Some(("en".into(), 1.0)));
    }
    Ok(counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
        .map(|(code, c)| (base_language(&code), c as f64 / total as f64)))
}

/// `it-IT` → `it`.
pub fn base_language(code: &str) -> String {
    code.split(['-', '_']).next().unwrap_or(code).to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_words_from_pieces() {
        let mut a = WordAssembler::default();
        assert!(a.push(" Buon", 0.0).is_none());
        assert!(a.push("gior", 0.08).is_none());
        assert!(a.push("no", 0.16).is_none());
        let (w, cont) = a.push(" a", 0.4).unwrap();
        assert_eq!(w.text, "Buongiorno");
        assert!(!cont);
        assert!((w.t1 - 0.24).abs() < 1e-9);
        assert!(a.push(" tutti", 0.5).is_some());
        assert!(a.flush_idle(1.0).is_none());
        let (w, _) = a.flush_idle(1.7).unwrap();
        assert_eq!(w.text, "tutti");
        // Punctuation after an idle flush continues the handed-on word.
        assert!(a.push(".", 1.8).is_none());
        let (w, cont) = a.finish().unwrap();
        assert_eq!(w.text, ".");
        assert!(cont);
    }

    #[test]
    fn bare_space_piece_starts_a_word() {
        let mut a = WordAssembler::default();
        a.push(" alla", 2.40);
        assert!(a.push(" ", 2.64).is_none());
        let (w, _) = a.push("ra", 2.64).unwrap();
        assert_eq!(w.text, "alla");
        a.push("ccolta", 2.80);
        let (w, cont) = a.finish().unwrap();
        assert_eq!(w.text, "raccolta");
        assert!(!cont);
    }

    fn word(text: &str, t0: f64, t1: f64) -> (Word, bool) {
        (
            Word {
                text: text.into(),
                t0,
                t1,
                overlap: false,
            },
            false,
        )
    }

    #[test]
    fn aligns_words_to_diarized_slots() {
        let mut al = SlotAligner::new(8);
        al.queue(word("ciao", 0.2, 0.6));
        al.queue(word("a", 0.7, 0.8));
        al.queue(word("tutti", 2.1, 2.5));
        al.queue(word("grazie", 2.6, 3.0));
        // Not covered yet: nothing is released.
        assert!(al.release(0.5).is_empty());
        al.add(&[
            SpeakerSegment {
                start: 0,
                end: 16_000,
                speaker_id: 0,
            },
            SpeakerSegment {
                start: 32_000,
                end: 48_000,
                speaker_id: 1,
            },
            SpeakerSegment {
                start: 40_000,
                end: 48_000,
                speaker_id: 0,
            },
        ]);
        let d = al.release(2.6);
        assert_eq!(d.len(), 2);
        assert_eq!((d[0].slot, d[0].text.as_str()), (0, " ciao a"));
        assert_eq!((d[1].slot, d[1].text.as_str()), (1, " tutti"));
        let d = al.release(f64::INFINITY);
        assert_eq!(d[0].words[0].text, "grazie");
        assert!(d[0].words[0].overlap, "slot 0 also active at 2.5–3.0 s");
    }

    #[test]
    fn language_codes() {
        assert!(is_lang_tag("<it-IT>"));
        assert!(is_lang_tag(" <en>"));
        assert!(!is_lang_tag("<"));
        assert_eq!(base_language("de-DE"), "de");
        assert_eq!(base_language("it"), "it");
    }
}
