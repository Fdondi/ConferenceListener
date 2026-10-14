//! `tl bench diar`: standalone Nemotron-3 diarization speed and DER against a reference RTTM.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::ValueEnum;
use parakeet_rs::ExecutionConfig;
use parakeet_rs::sortformer::{DiarizationConfig, Sortformer, StreamingProfile};

use super::{der, peak_rss_mib, rttm};
use crate::audio::{FileSource, SAMPLE_RATE};
use crate::config::Config;

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum Profile {
    /// 30.4 s latency (file mode).
    Offline,
    /// 1.04 s.
    Low,
    /// 0.64 s.
    VeryLow,
    /// 0.32 s.
    Ultra,
}

impl Profile {
    fn to_parakeet(self) -> StreamingProfile {
        match self {
            Profile::Offline => StreamingProfile::offline(),
            Profile::Low => StreamingProfile::low_latency(),
            Profile::VeryLow => StreamingProfile::very_low_latency(),
            Profile::Ultra => StreamingProfile::ultra_low_latency(),
        }
    }
}

pub struct DiarArgs<'a> {
    pub audio: &'a Path,
    pub reference: Option<&'a Path>,
    pub profile: Profile,
    pub collar: f64,
    pub max_secs: Option<f64>,
    pub out: Option<PathBuf>,
    /// Binarization post-processing (parakeet-rs `DiarizationConfig`).
    pub post: DiarizationConfig,
}

pub fn run(cfg: &Config, a: &DiarArgs) -> Result<()> {
    let audio = FileSource::read_all(a.audio, a.max_secs)?;
    let audio_secs = audio.len() as f64 / SAMPLE_RATE as f64;
    let exec = ExecutionConfig::new().with_intra_threads(cfg.asr.threads);
    let mut diar = Sortformer::with_config(&cfg.models.diar_onnx, Some(exec), a.post.clone())
        .with_context(|| format!("loading {}", cfg.models.diar_onnx.display()))?;
    diar.set_profile(a.profile.to_parakeet())?;
    println!("profile {:?}, latency {:.2} s", a.profile, diar.latency());
    let p = &a.post;
    println!(
        "post: onset {} offset {} pad {}/{} min_on {} min_off {} median {}",
        p.onset,
        p.offset,
        p.pad_onset,
        p.pad_offset,
        p.min_duration_on,
        p.min_duration_off,
        p.median_window
    );

    // `diarize()` runs the same streaming state machine (chunk + right context, FIFO,
    // speaker cache) over the whole file. The incremental `feed()` API fails with the
    // offline profile in parakeet-rs 0.3.8 ("non-contiguous layout").
    let started = Instant::now();
    let segs = diar.diarize(audio, SAMPLE_RATE, 1)?;
    let wall = started.elapsed().as_secs_f64();

    let sr = SAMPLE_RATE as f64;
    let hyp: Vec<rttm::Turn> = segs
        .iter()
        .map(|s| rttm::Turn {
            start: s.start as f64 / sr,
            end: s.end as f64 / sr,
            speaker: format!("spk{}", s.speaker_id),
        })
        .collect();
    let mut speakers: Vec<&str> = hyp.iter().map(|t| t.speaker.as_str()).collect();
    speakers.sort();
    speakers.dedup();

    println!("audio      {audio_secs:.1} s");
    println!(
        "wall       {wall:.1} s  (RTF {:.3})",
        wall / audio_secs.max(1e-9)
    );
    println!("segments   {}  speakers {speakers:?}", hyp.len());
    if let Some(mib) = peak_rss_mib() {
        println!("peak RSS   {mib:.0} MiB");
    }

    let file_id = a
        .audio
        .file_stem()
        .map_or("audio".into(), |s| s.to_string_lossy().into_owned());
    let out = a
        .out
        .clone()
        .unwrap_or_else(|| a.audio.with_extension("hyp.rttm"));
    std::fs::write(&out, rttm::render(&file_id, &hyp))?;
    println!("hypothesis {}", out.display());

    if let Some(ref_path) = a.reference {
        let reference = rttm::read(ref_path)?;
        let d = der::compute(&reference, &hyp, a.collar, Some(audio_secs))?;
        println!(
            "\nDER {:.2}%  (collar {:.2} s, scored ref speech {:.1} s)",
            d.der() * 100.0,
            a.collar,
            d.ref_secs
        );
        println!(
            "  miss         {:6.1} s  {:5.2}%",
            d.miss_secs,
            d.miss_secs / d.ref_secs * 100.0
        );
        println!(
            "  false alarm  {:6.1} s  {:5.2}%",
            d.false_alarm_secs,
            d.false_alarm_secs / d.ref_secs * 100.0
        );
        println!(
            "  confusion    {:6.1} s  {:5.2}%",
            d.confusion_secs,
            d.confusion_secs / d.ref_secs * 100.0
        );
        println!("  mapping      {:?}", d.mapping);
    }
    Ok(())
}
