//! Speaker-attributed streaming ASR, routed by language:
//! - English: Nemotron-3 diarization driving the multitalker Parakeet model (`Transcriber`),
//!   one stream per speaker, so overlapping speech gets separate transcripts.
//! - Other languages: Nemotron 3.5 multilingual ASR plus a separate streaming diarizer,
//!   merged by timestamp (`multilingual::MultilingualTranscriber`).
//!
//! Both produce per-chunk word deltas that the segmenter turns into transcript segments.

pub mod multilingual;
pub mod segmenter;
pub mod tokenizer;

use anyhow::{Context, Result, bail};
use parakeet_rs::{ExecutionConfig, MultitalkerASR};

use crate::audio::AudioSource;
use crate::config::Config;
pub use multilingual::{MultilingualTranscriber, detect_language};
pub use segmenter::{Delta, Segment, SegmentBuilder, Word};

/// Silence chunks fed at end of stream so the encoder's right context drains.
const FLUSH_CHUNKS: usize = 3;

/// A streaming, speaker-attributed recognizer.
pub trait SpeechEngine: Send {
    /// Samples per `feed` call.
    fn chunk_samples(&self) -> usize;
    /// Feed exactly `chunk_samples()` samples; returns the words decoded so far.
    fn feed(&mut self, chunk: &[f32]) -> Result<Vec<Delta>>;
    /// Drain at end of stream.
    fn finish(&mut self) -> Result<Vec<Delta>>;
    /// Language code the engine transcribes (`en`, `it`, …).
    fn language(&self) -> String;
    /// Model description stored with the session.
    fn label(&self) -> String;
}

/// Is this language served by the English multitalker model?
pub fn is_english(lang: &str) -> bool {
    lang == "en" || lang.starts_with("en-")
}

/// Load the engine for `lang` (a resolved language, not `auto`).
pub fn load_engine(cfg: &Config, lang: &str) -> Result<Box<dyn SpeechEngine>> {
    if lang == "auto" {
        bail!("resolve `auto` with language ID before loading an engine");
    }
    if is_english(lang) {
        Ok(Box::new(Transcriber::load(cfg)?))
    } else {
        Ok(Box::new(MultilingualTranscriber::load(cfg, lang)?))
    }
}

pub struct Transcriber {
    model: MultitalkerASR,
}

impl Transcriber {
    pub fn load(cfg: &Config) -> Result<Self> {
        let exec = ExecutionConfig::new().with_intra_threads(cfg.asr.threads);
        let mut model =
            MultitalkerASR::from_pretrained(&cfg.models.asr_dir, &cfg.models.diar_onnx, Some(exec))
                .with_context(|| {
                    format!(
                        "loading ASR from {} and diarizer {} (run scripts/fetch-models.sh)",
                        cfg.models.asr_dir.display(),
                        cfg.models.diar_onnx.display()
                    )
                })?;
        model.set_max_speakers(cfg.asr.max_speakers.clamp(1, 8));
        model.set_latency_mode(cfg.asr.latency.to_parakeet());
        Ok(Self { model })
    }

    /// Samples per ASR chunk (17 920 = 1.12 s in normal latency mode).
    pub fn chunk_samples(&self) -> usize {
        self.model.chunk_audio_samples()
    }

    pub fn feed(&mut self, chunk: &[f32]) -> Result<Vec<Delta>> {
        let results = self.model.transcribe_chunk(chunk)?;
        Ok(results
            .into_iter()
            .map(|r| Delta {
                slot: r.speaker_id,
                text: r.text,
                words: r
                    .words
                    .into_iter()
                    .map(|w| Word {
                        text: w.word,
                        t0: w.start_secs as f64,
                        t1: w.end_secs as f64,
                        overlap: false,
                    })
                    .collect(),
            })
            .collect())
    }

    /// Drain the model with silence at end of stream.
    pub fn finish(&mut self) -> Result<Vec<Delta>> {
        let silence = vec![0.0f32; self.chunk_samples()];
        let mut out = Vec::new();
        for _ in 0..FLUSH_CHUNKS {
            out.extend(self.feed(&silence)?);
        }
        Ok(out)
    }

    /// Full per-slot transcripts as accumulated by the model (O(n); for checks only).
    pub fn full_transcripts(&self) -> Vec<(usize, String)> {
        self.model
            .get_transcripts()
            .into_iter()
            .map(|t| (t.speaker_id, t.text))
            .collect()
    }
}

impl SpeechEngine for Transcriber {
    fn chunk_samples(&self) -> usize {
        Transcriber::chunk_samples(self)
    }
    fn feed(&mut self, chunk: &[f32]) -> Result<Vec<Delta>> {
        Transcriber::feed(self, chunk)
    }
    fn finish(&mut self) -> Result<Vec<Delta>> {
        Transcriber::finish(self)
    }
    fn language(&self) -> String {
        "en".into()
    }
    fn label(&self) -> String {
        "multitalker-parakeet-streaming-0.6b (int8)".into()
    }
}

/// Stream a source through the ASR and segmenter, calling `on_segment` for every closed
/// segment and `on_progress` with the source position (seconds) after every chunk.
pub fn transcribe_source(
    source: &mut dyn AudioSource,
    asr: &mut dyn SpeechEngine,
    segmenter: &mut SegmentBuilder,
    mut on_segment: impl FnMut(Segment) -> Result<()>,
    mut on_progress: impl FnMut(f64),
) -> Result<()> {
    let n = asr.chunk_samples();
    while let Some(chunk) = source.next_chunk(n)? {
        let deltas = asr.feed(&chunk)?;
        for seg in segmenter.push(&deltas, source.position()) {
            on_segment(seg)?;
        }
        on_progress(source.position());
    }
    let tail = asr.finish()?;
    for seg in segmenter
        .push(&tail, source.position())
        .into_iter()
        .chain(segmenter.flush())
    {
        on_segment(seg)?;
    }
    Ok(())
}
