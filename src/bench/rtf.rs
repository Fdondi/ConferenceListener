//! `tl bench rtf`: speed and memory of the multitalker ASR + diarization path.

use std::path::Path;

use anyhow::Result;

use super::{peak_rss_mib, run_asr};
use crate::config::Config;
use crate::fmt_ts;

pub fn run(cfg: &Config, path: &Path, max_secs: Option<f64>) -> Result<()> {
    println!(
        "ASR threads {}, max speakers {}, latency {:?}",
        cfg.asr.threads, cfg.asr.max_speakers, cfg.asr.latency
    );
    let r = run_asr(cfg, path, max_secs)?;
    let mut slots: Vec<usize> = r.segments.iter().map(|s| s.slot).collect();
    slots.sort();
    slots.dedup();
    let overlaps = r.segments.iter().filter(|s| s.overlap).count();
    let words: usize = r
        .segments
        .iter()
        .map(|s| s.text.split_whitespace().count())
        .sum();

    println!(
        "audio          {} ({:.1} s)",
        fmt_ts(r.audio_secs),
        r.audio_secs
    );
    println!("wall           {:.1} s", r.wall_secs);
    println!(
        "RTF            {:.3}  ({:.1}x real time)",
        r.rtf(),
        1.0 / r.rtf()
    );
    println!(
        "segments       {} ({overlaps} overlapping), {words} words",
        r.segments.len()
    );
    println!("speaker slots  {slots:?}");
    if let Some(mib) = peak_rss_mib() {
        println!("peak RSS       {mib:.0} MiB");
    }
    if r.inconsistent_slots.is_empty() {
        println!("consistency    OK (segments match model transcripts)");
    } else {
        println!(
            "consistency    MISMATCH in slots {:?}",
            r.inconsistent_slots
        );
    }
    println!("\nfirst segments:");
    for s in r.segments.iter().take(8) {
        println!("  [{}] S{}: {}", fmt_ts(s.t_start), s.slot, s.text);
    }
    Ok(())
}
