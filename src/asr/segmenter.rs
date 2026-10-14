//! Turns per-chunk, per-speaker word deltas from the streaming ASR into transcript segments.
//!
//! The multitalker ASR returns, for each 1.12 s chunk, the newly decoded tokens of every
//! active speaker grouped into words. A word can straddle two chunks; the delta text then
//! starts without a leading space and its first word must be glued onto the previous one.

use crate::config::SegmentConfig;

/// One decoded word with absolute timestamps.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub t0: f64,
    pub t1: f64,
    /// The diarizer saw another speaker active during this word (single-stream ASR only;
    /// the multitalker path detects overlap from concurrent segments instead).
    pub overlap: bool,
}

/// A speaker-attributed run of words (roughly a sentence).
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub slot: usize,
    pub t_start: f64,
    pub t_end: f64,
    pub text: String,
    pub overlap: bool,
}

/// One speaker's delta from a single ASR chunk.
#[derive(Debug, Clone)]
pub struct Delta {
    pub slot: usize,
    /// Raw delta text; a leading space marks the start of a new word.
    pub text: String,
    pub words: Vec<Word>,
}

fn is_punct(word: &str) -> bool {
    let w = word.trim();
    !w.is_empty()
        && w.chars()
            .all(|c| matches!(c, ',' | '.' | '?' | '!' | ';' | ':'))
}

#[derive(Debug, Default)]
struct SlotBuf {
    words: Vec<Word>,
}

impl SlotBuf {
    fn t_start(&self) -> f64 {
        self.words.first().map_or(0.0, |w| w.t0)
    }
    fn t_end(&self) -> f64 {
        self.words.last().map_or(0.0, |w| w.t1)
    }
}

pub struct SegmentBuilder {
    cfg: SegmentConfig,
    slots: Vec<SlotBuf>,
    /// Recently emitted segments (slot, t0, t1), used to flag overlap with later ones.
    recent: Vec<(usize, f64, f64)>,
}

impl SegmentBuilder {
    pub fn new(cfg: SegmentConfig) -> Self {
        Self {
            cfg,
            slots: Vec::new(),
            recent: Vec::new(),
        }
    }

    fn slot(&mut self, slot: usize) -> &mut SlotBuf {
        if self.slots.len() <= slot {
            self.slots.resize_with(slot + 1, SlotBuf::default);
        }
        &mut self.slots[slot]
    }

    /// Feed one chunk's deltas, with `now` the stream position (seconds) after the chunk;
    /// returns segments that closed, ordered by start time.
    pub fn push(&mut self, deltas: &[Delta], now: f64) -> Vec<Segment> {
        let mut closed = Vec::new();
        // A speaker who has gone quiet would otherwise keep a half-finished segment
        // buffered until they next speak, possibly minutes later.
        let active: Vec<usize> = deltas.iter().map(|d| d.slot).collect();
        for slot in 0..self.slots.len() {
            let idle = !self.slots[slot].words.is_empty()
                && now - self.slots[slot].t_end() > self.cfg.idle_flush_secs
                && !active.contains(&slot);
            if idle && let Some(seg) = self.flush_slot(slot) {
                closed.push(seg);
            }
        }
        for d in deltas {
            // The model often emits a word's last piece or trailing punctuation a couple of
            // seconds after its first piece, so continuations are glued onto whatever is
            // still pending for the slot (stale words were flushed above).
            let mut words = d.words.iter().cloned();
            let continues = !d.text.starts_with(' ') && !self.slot(d.slot).words.is_empty();
            if continues && let Some(first) = words.next() {
                let last = self.slot(d.slot).words.last_mut().unwrap();
                last.text.push_str(&first.text);
                last.t1 = last.t1.max(first.t1);
                last.overlap |= first.overlap;
            }
            for w in words {
                if let Some(seg) = self.push_word(d.slot, w) {
                    closed.push(seg);
                }
            }
        }
        // Sentence-final punctuation can only be judged once the word is complete, i.e.
        // after this chunk; a gluing continuation would arrive in the next delta.
        for slot in 0..self.slots.len() {
            if self.ends_sentence(slot)
                && let Some(seg) = self.flush_slot(slot)
            {
                closed.push(seg);
            }
        }
        self.finish(closed)
    }

    /// Flush everything at end of stream.
    pub fn flush(&mut self) -> Vec<Segment> {
        let closed = (0..self.slots.len())
            .filter_map(|s| self.flush_slot(s))
            .collect();
        self.finish(closed)
    }

    fn push_word(&mut self, slot: usize, w: Word) -> Option<Segment> {
        if is_punct(&w.text)
            && let Some(last) = self.slot(slot).words.last_mut()
        {
            last.text.push_str(w.text.trim());
            return None;
        }
        let (max_gap, max_secs) = (self.cfg.max_gap_secs, self.cfg.max_secs);
        let buf = self.slot(slot);
        let should_flush = !buf.words.is_empty()
            && (w.t0 - buf.t_end() > max_gap || w.t1 - buf.t_start() > max_secs)
            || self.ends_sentence(slot);
        let seg = if should_flush {
            self.flush_slot(slot)
        } else {
            None
        };
        self.slot(slot).words.push(w);
        seg
    }

    fn ends_sentence(&self, slot: usize) -> bool {
        let buf = &self.slots[slot];
        buf.words.len() >= self.cfg.min_words_sentence
            && buf
                .words
                .last()
                .is_some_and(|w| w.text.ends_with(['.', '?', '!']))
    }

    fn flush_slot(&mut self, slot: usize) -> Option<Segment> {
        let buf = self.slots.get_mut(slot)?;
        if buf.words.is_empty() {
            return None;
        }
        let words = std::mem::take(&mut buf.words);
        let mut text = String::new();
        for w in words
            .iter()
            .map(|w| w.text.trim())
            .filter(|t| !t.is_empty())
        {
            // Punctuation emitted as its own token attaches to the previous word.
            if !text.is_empty() && !is_punct(w) {
                text.push(' ');
            }
            text.push_str(w);
        }
        Some(Segment {
            slot,
            t_start: words.first().unwrap().t0,
            t_end: words.last().unwrap().t1,
            text,
            overlap: words.iter().any(|w| w.overlap),
        })
    }

    /// Sort, drop empty segments and flag overlap against other speakers' segments,
    /// both those already emitted and words still buffered.
    fn finish(&mut self, mut closed: Vec<Segment>) -> Vec<Segment> {
        // Drop segments with no words (e.g. a stray punctuation token).
        closed.retain(|s| s.text.chars().any(char::is_alphanumeric));
        closed.sort_by(|a, b| a.t_start.total_cmp(&b.t_start));
        for seg in &mut closed {
            let overlaps_recent = self
                .recent
                .iter()
                .any(|&(slot, t0, t1)| slot != seg.slot && t0 < seg.t_end && seg.t_start < t1);
            let overlaps_pending = self.slots.iter().enumerate().any(|(slot, buf)| {
                slot != seg.slot
                    && buf
                        .words
                        .iter()
                        .any(|w| w.t0 < seg.t_end && seg.t_start < w.t1)
            });
            seg.overlap |= overlaps_recent || overlaps_pending;
        }
        // Segments already emitted cannot be updated, so when two overlap, the flag lands
        // on whichever is emitted second (or on both, if they close in the same call).
        self.recent
            .extend(closed.iter().map(|s| (s.slot, s.t_start, s.t_end)));
        if let Some(latest) = self.recent.iter().map(|r| r.2).reduce(f64::max) {
            self.recent.retain(|r| r.2 > latest - 60.0);
        }
        closed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(text: &str, t0: f64, t1: f64) -> Word {
        Word {
            text: text.into(),
            t0,
            t1,
            overlap: false,
        }
    }

    fn delta(slot: usize, text: &str, words: Vec<Word>) -> Delta {
        Delta {
            slot,
            text: text.into(),
            words,
        }
    }

    fn builder() -> SegmentBuilder {
        SegmentBuilder::new(SegmentConfig::default())
    }

    impl SegmentBuilder {
        /// Push with `now` = end of the latest word in the deltas.
        fn push_at(&mut self, deltas: &[Delta]) -> Vec<Segment> {
            let now = deltas
                .iter()
                .flat_map(|d| d.words.iter().map(|w| w.t1))
                .fold(0.0, f64::max);
            self.push(deltas, now)
        }
    }

    #[test]
    fn sentence_punctuation_closes_segment() {
        let mut b = builder();
        let out = b.push_at(&[delta(
            0,
            " Hello there my friend.",
            vec![
                w("Hello", 0.0, 0.3),
                w("there", 0.3, 0.6),
                w("my", 0.6, 0.7),
                w("friend.", 0.7, 1.0),
            ],
        )]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "Hello there my friend.");
        assert_eq!((out[0].t_start, out[0].t_end), (0.0, 1.0));
        assert!(b.flush().is_empty());
    }

    #[test]
    fn split_word_is_glued_across_chunks() {
        let mut b = builder();
        assert!(
            b.push_at(&[delta(
                0,
                " We use specul",
                vec![w("We", 0.0, 0.2), w("use", 0.2, 0.4), w("specul", 0.4, 0.9),]
            )])
            .is_empty()
        );
        let out = b.push_at(&[delta(
            0,
            "ative decoding.",
            vec![w("ative", 1.12, 1.3), w("decoding.", 1.3, 1.8)],
        )]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "We use speculative decoding.");
        assert_eq!(out[0].t_end, 1.8);
    }

    #[test]
    fn continuation_with_punctuation_only() {
        let mut b = builder();
        b.push_at(&[delta(
            0,
            " one two three",
            vec![w("one", 0.0, 0.1), w("two", 0.1, 0.2), w("three", 0.2, 0.3)],
        )]);
        let out = b.push_at(&[delta(0, ".", vec![w(".", 0.3, 0.4)])]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "one two three.");
    }

    #[test]
    fn sentence_end_mid_chunk_starts_new_segment() {
        let mut b = builder();
        let out = b.push_at(&[delta(
            0,
            " It works well. Next we",
            vec![
                w("It", 0.0, 0.1),
                w("works", 0.1, 0.3),
                w("well.", 0.3, 0.5),
                w("Next", 0.6, 0.7),
                w("we", 0.7, 0.8),
            ],
        )]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "It works well.");
        assert_eq!(b.flush()[0].text, "Next we");
    }

    #[test]
    fn standalone_punctuation_attaches_to_previous_word() {
        let mut b = builder();
        b.push_at(&[delta(
            0,
            " Yeah , I've got",
            vec![
                w("Yeah", 0.0, 0.2),
                w(",", 0.2, 0.3),
                w("I've", 0.3, 0.5),
                w("got", 0.5, 0.7),
            ],
        )]);
        assert_eq!(b.flush()[0].text, "Yeah, I've got");
    }

    #[test]
    fn idle_speaker_is_flushed_and_not_glued_later() {
        let mut b = builder();
        b.push(&[delta(1, " Okay", vec![w("Okay", 72.0, 72.3)])], 72.5);
        let out = b.push(
            &[delta(
                0,
                " Next topic",
                vec![w("Next", 75.0, 75.2), w("topic", 75.2, 75.5)],
            )],
            76.0,
        );
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].slot, out[0].text.as_str()), (1, "Okay"));
        // A late punctuation delta without a leading space must not glue onto old words.
        b.push(&[delta(1, ".", vec![w(".", 258.0, 258.1)])], 258.5);
        let rest = b.flush();
        assert!(rest.iter().all(|s| s.t_end - s.t_start < 5.0), "{rest:?}");
    }

    #[test]
    fn late_punctuation_and_word_pieces_stay_attached() {
        let mut b = builder();
        b.push(
            &[delta(
                1,
                " Second, it's loyal",
                vec![
                    w("Second,", 331.8, 332.1),
                    w("it's", 332.1, 332.4),
                    w("loyal", 332.5, 332.8),
                ],
            )],
            334.5,
        );
        let out = b.push(
            &[delta(
                1,
                " . And it's got intuit",
                vec![
                    w(".", 336.0, 336.1),
                    w("And", 336.2, 336.4),
                    w("it's", 336.4, 336.6),
                    w("got", 336.6, 336.8),
                    w("intuit", 336.9, 337.2),
                ],
            )],
            338.5,
        );
        assert_eq!(out[0].text, "Second, it's loyal.");
        let out = b.push(
            &[delta(
                1,
                "ion, means dogs know.",
                vec![
                    w("ion,", 340.7, 340.9),
                    w("means", 340.9, 341.1),
                    w("dogs", 341.1, 341.3),
                    w("know.", 341.3, 341.5),
                ],
            )],
            341.9,
        );
        assert_eq!(out[0].text, "And it's got intuition, means dogs know.");
    }

    #[test]
    fn long_gap_flushes() {
        let mut b = builder();
        b.push_at(&[delta(
            1,
            " so yes",
            vec![w("so", 0.0, 0.2), w("yes", 0.2, 0.4)],
        )]);
        let out = b.push_at(&[delta(1, " anyway", vec![w("anyway", 3.0, 3.4)])]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "so yes");
        let rest = b.flush();
        assert_eq!(rest[0].text, "anyway");
        assert_eq!(rest[0].slot, 1);
    }

    #[test]
    fn short_sentence_is_not_flushed_alone() {
        let mut b = builder();
        let out = b.push_at(&[delta(0, " Yes.", vec![w("Yes.", 0.0, 0.3)])]);
        assert!(out.is_empty());
        let out = b.push_at(&[delta(
            0,
            " I agree with that.",
            vec![
                w("I", 0.4, 0.5),
                w("agree", 0.5, 0.7),
                w("with", 0.7, 0.8),
                w("that.", 0.8, 1.0),
            ],
        )]);
        assert_eq!(out[0].text, "Yes. I agree with that.");
    }

    #[test]
    fn overlapping_speakers_are_flagged() {
        let mut b = builder();
        let out = b.push_at(&[
            delta(
                0,
                " I think that is right.",
                vec![
                    w("I", 0.0, 0.2),
                    w("think", 0.2, 0.5),
                    w("that", 0.5, 0.7),
                    w("is", 0.7, 0.8),
                    w("right.", 0.8, 1.0),
                ],
            ),
            delta(1, " no wait", vec![w("no", 0.6, 0.8), w("wait", 0.8, 1.0)]),
        ]);
        assert_eq!(out.len(), 1);
        assert!(out[0].overlap, "slot 1 words pending in the same span");
        let rest = b.flush();
        assert!(rest[0].overlap, "slot 1 overlaps emitted slot 0 segment");
    }

    #[test]
    fn max_duration_flushes() {
        let mut b = SegmentBuilder::new(SegmentConfig {
            max_secs: 2.0,
            ..Default::default()
        });
        let words: Vec<Word> = (0..10)
            .map(|i| w("la", i as f64 * 0.5, i as f64 * 0.5 + 0.4))
            .collect();
        let out = b.push_at(&[delta(0, " la", words)]);
        assert!(!out.is_empty());
        assert!(out.iter().all(|s| s.t_end - s.t_start <= 2.0));
    }
}
