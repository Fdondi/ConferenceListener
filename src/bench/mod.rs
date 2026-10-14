//! M0 feasibility tooling: real-time factor, diarization error rate, ASR/LLM contention
//! and word error rate.

pub mod contention;
pub mod der;
pub mod diar;
pub mod rtf;
pub mod rttm;
pub mod wer;

use std::path::Path;
use std::time::Instant;

use anyhow::Result;

use crate::asr::{self, Segment, SegmentBuilder, Transcriber};
use crate::audio::FileSource;
use crate::config::Config;

/// Peak resident memory of this process in MiB (Linux only).
pub fn peak_rss_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}

#[derive(Debug, Clone)]
pub struct AsrRun {
    pub segments: Vec<Segment>,
    pub audio_secs: f64,
    pub wall_secs: f64,
    /// Slots whose segment text differs from the model's own full transcript.
    pub inconsistent_slots: Vec<usize>,
}

impl AsrRun {
    pub fn rtf(&self) -> f64 {
        self.wall_secs / self.audio_secs.max(1e-9)
    }
}

/// Transcribe a file without storing anything; model loading is excluded from timing.
pub fn run_asr(cfg: &Config, path: &Path, max_secs: Option<f64>) -> Result<AsrRun> {
    let mut asr = Transcriber::load(cfg)?;
    let mut source = FileSource::open_range(path, max_secs)?;
    let mut segmenter = SegmentBuilder::new(cfg.segment.clone());
    let mut segments = Vec::new();
    let mut audio_secs = 0.0;
    let started = Instant::now();
    asr::transcribe_source(
        &mut source,
        &mut asr,
        &mut segmenter,
        |s| {
            segments.push(s);
            Ok(())
        },
        |pos| audio_secs = pos,
    )?;
    let wall_secs = started.elapsed().as_secs_f64();

    // The segmenter must reproduce the model's own transcript per slot. Compare on letters
    // and digits only (word joining and stray punctuation may differ) and collapse
    // immediate word repeats: parakeet-rs drops "I'm I'm"-style duplicates from its word
    // list (which we consume) but not from its text.
    let squash = |s: &str| {
        let mut words: Vec<String> = s
            .split_whitespace()
            .map(|w| {
                w.chars()
                    .filter(|c| c.is_alphanumeric())
                    .collect::<String>()
                    .to_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect();
        words.dedup();
        words.concat()
    };
    let mut inconsistent_slots = Vec::new();
    for (slot, full) in asr.full_transcripts() {
        let ours = segments
            .iter()
            .filter(|s| s.slot == slot)
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let (a, b) = (squash(&ours), squash(&full));
        if a != b {
            let at = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
            let ctx = |t: &str| {
                t.chars()
                    .skip(at.saturating_sub(30))
                    .take(60)
                    .collect::<String>()
            };
            tracing::warn!(
                "slot {slot}: segments diverge from model transcript at char {at}\n  ours:  …{}\n  model: …{}",
                ctx(&a),
                ctx(&b)
            );
            inconsistent_slots.push(slot);
        }
    }
    Ok(AsrRun {
        segments,
        audio_secs,
        wall_secs,
        inconsistent_slots,
    })
}
