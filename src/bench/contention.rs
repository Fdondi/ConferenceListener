//! `tl bench contention`: does the local LLM (iGPU, shared DDR5) slow the ASR (CPU) down?
//!
//! A: ASR alone → RTF₀.  B: LLM extraction alone → tok/s₀.
//! C: both at once → RTF₁, tok/s₁.  M0 exit criterion: RTF₁ < 0.7.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use anyhow::{Result, bail};

use super::run_asr;
use crate::config::Config;
use crate::llm::{LlamaClient, Timings, extract};
use crate::store::SegmentRow;
use crate::window::{WindowBuilder, WindowSeg};

pub const EXIT_RTF: f64 = 0.7;

#[derive(Debug, Default, Clone)]
struct LlmTally {
    requests: usize,
    predicted_n: u64,
    predicted_ms: f64,
    prompt_n: u64,
    prompt_ms: f64,
}

impl LlmTally {
    fn add(&mut self, t: &Timings) {
        self.requests += 1;
        self.predicted_n += t.predicted_n;
        self.predicted_ms += t.predicted_ms;
        self.prompt_n += t.prompt_n;
        self.prompt_ms += t.prompt_ms;
    }
    fn gen_tps(&self) -> f64 {
        self.predicted_n as f64 / (self.predicted_ms / 1000.0).max(1e-9)
    }
    fn prompt_tps(&self) -> f64 {
        self.prompt_n as f64 / (self.prompt_ms / 1000.0).max(1e-9)
    }
}

pub fn run(cfg: &Config, path: &Path, max_secs: Option<f64>, llm_requests: usize) -> Result<()> {
    let client = LlamaClient::new(&cfg.llm)?;
    if !client.healthy() {
        bail!(
            "llama-server not reachable at {} — start it first (see README)",
            cfg.llm.url
        );
    }
    let model = client.served_model().unwrap_or_else(|| "?".into());

    println!("[A] ASR alone…");
    let a = run_asr(cfg, path, max_secs)?;
    println!(
        "    RTF₀ = {:.3} over {:.0} s of audio",
        a.rtf(),
        a.audio_secs
    );

    // Real windows from this transcript serve as LLM workload.
    let rows: Vec<SegmentRow> = a
        .segments
        .iter()
        .enumerate()
        .map(|(i, s)| SegmentRow {
            id: i as i64 + 1,
            slot: s.slot,
            t_start: s.t_start,
            t_end: s.t_end,
            text: s.text.clone(),
            overlap: s.overlap,
        })
        .collect();
    let mut wb = WindowBuilder::new(cfg.window.clone());
    let mut windows: Vec<Vec<SegmentRow>> = Vec::new();
    let mut cut = |w: crate::window::ClosedWindow| {
        windows.push(
            rows.iter()
                .filter(|r| (w.seg_first..=w.seg_last).contains(&r.id))
                .cloned()
                .collect(),
        )
    };
    for r in &rows {
        if let Some(w) = wb.push(WindowSeg {
            id: r.id,
            slot: r.slot,
            t_start: r.t_start,
            t_end: r.t_end,
        }) {
            cut(w);
        }
    }
    if let Some(w) = wb.flush() {
        cut(w);
    }
    if windows.is_empty() {
        bail!("no speech transcribed; cannot build LLM workload");
    }

    println!("[B] LLM alone ({llm_requests} windows, model {model})…");
    let mut b = LlmTally::default();
    for w in windows.iter().cycle().take(llm_requests) {
        let (_, t) = extract::extract_window(&client, w, &[], &[])?;
        b.add(&t);
    }
    println!(
        "    gen {:.1} tok/s, prompt {:.0} tok/s",
        b.gen_tps(),
        b.prompt_tps()
    );

    println!("[C] ASR + LLM concurrently…");
    let stop = Arc::new(AtomicBool::new(false));
    let llm_thread = {
        let stop = stop.clone();
        let windows = windows.clone();
        let llm_cfg = cfg.llm.clone();
        thread::spawn(move || -> Result<LlmTally> {
            let client = LlamaClient::new(&llm_cfg)?;
            let mut tally = LlmTally::default();
            for w in windows.iter().cycle() {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let (_, t) = extract::extract_window(&client, w, &[], &[])?;
                tally.add(&t);
            }
            Ok(tally)
        })
    };
    let c_asr = run_asr(cfg, path, max_secs);
    stop.store(true, Ordering::Relaxed);
    let c_llm = llm_thread
        .join()
        .map_err(|_| anyhow::anyhow!("LLM thread panicked"))??;
    let c_asr = c_asr?;

    let slowdown = |x: f64, y: f64| (y / x.max(1e-9) - 1.0) * 100.0;
    println!();
    println!("| phase | ASR RTF | LLM gen tok/s | LLM prompt tok/s | LLM requests |");
    println!("|---|---|---|---|---|");
    println!(
        "| alone | {:.3} | {:.1} | {:.0} | {} |",
        a.rtf(),
        b.gen_tps(),
        b.prompt_tps(),
        b.requests
    );
    println!(
        "| concurrent | {:.3} ({:+.0}%) | {:.1} ({:+.0}%) | {:.0} | {} |",
        c_asr.rtf(),
        slowdown(a.rtf(), c_asr.rtf()),
        c_llm.gen_tps(),
        slowdown(b.gen_tps(), c_llm.gen_tps()),
        c_llm.prompt_tps(),
        c_llm.requests
    );
    println!();
    let verdict = if c_asr.rtf() < EXIT_RTF {
        "PASS"
    } else {
        "FAIL"
    };
    println!(
        "M0 exit criterion (combined RTF < {EXIT_RTF}): {verdict} — RTF₁ = {:.3}",
        c_asr.rtf()
    );
    Ok(())
}
