//! Runtime configuration, loaded from TOML (`config.toml` by default) with built-in defaults.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default)]
pub struct Config {
    pub models: ModelsConfig,
    pub asr: AsrConfig,
    pub segment: SegmentConfig,
    pub window: WindowConfig,
    pub digest: DigestConfig,
    pub llm: LlmConfig,
    pub embed: EmbedConfig,
    pub profile: ProfileConfig,
    pub cloud: CloudConfig,
    pub priming: PrimingConfig,
    pub live: LiveConfig,
    pub ui: UiConfig,
    pub storage: StorageConfig,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ModelsConfig {
    /// Directory with encoder(.int8).onnx, decoder_joint(.int8).onnx, tokenizer.model.
    pub asr_dir: PathBuf,
    /// Nemotron-3 Diarization (Sortformer v3) ONNX.
    pub diar_onnx: PathBuf,
    /// Nemotron 3.5 multilingual streaming ASR (encoder.onnx(.data), decoder_joint.onnx,
    /// tokenizer.model), used for non-English sessions and language ID.
    pub multilingual_dir: PathBuf,
}

impl Default for ModelsConfig {
    fn default() -> Self {
        let m = crate::paths::models_root();
        Self {
            asr_dir: m.join("asr"),
            diar_onnx: m.join("diar/nemotron3_diar_v3.onnx"),
            multilingual_dir: m.join("asr-ml"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Latency {
    /// 1.12 s chunks, best accuracy.
    Normal,
    /// 0.56 s chunks.
    Low,
    /// 0.16 s chunks.
    VeryLow,
}

impl Latency {
    pub fn to_parakeet(self) -> parakeet_rs::LatencyMode {
        match self {
            Latency::Normal => parakeet_rs::LatencyMode::Normal,
            Latency::Low => parakeet_rs::LatencyMode::Low,
            Latency::VeryLow => parakeet_rs::LatencyMode::VeryLow,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct AsrConfig {
    /// ONNX Runtime intra-op threads for ASR + diarization.
    pub threads: usize,
    /// Diarizer slots to track (1..=8).
    pub max_speakers: usize,
    pub latency: Latency,
    /// `en` (multitalker ASR), a language code such as `it` or `de-DE` (multilingual ASR +
    /// separate diarization), or `auto` (language ID on the first `lid_secs` of audio).
    pub language: String,
    /// Seconds of audio used for language ID when `language = "auto"`.
    pub lid_secs: f64,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            threads: 6,
            max_speakers: 8,
            latency: Latency::Normal,
            language: "en".into(),
            lid_secs: 20.0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct SegmentConfig {
    /// Flush a segment when the gap between consecutive words exceeds this.
    pub max_gap_secs: f64,
    /// Hard cap on segment duration.
    pub max_secs: f64,
    /// Sentence punctuation flushes a segment only once it has this many words.
    pub min_words_sentence: usize,
    /// Flush a speaker's pending words once the stream is this far past their last word
    /// (must exceed the ASR latency, ~2.3 s in normal mode).
    pub idle_flush_secs: f64,
}

impl Default for SegmentConfig {
    fn default() -> Self {
        Self {
            max_gap_secs: 0.8,
            max_secs: 20.0,
            min_words_sentence: 3,
            idle_flush_secs: 3.0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct WindowConfig {
    /// A window may close once it spans at least this long...
    pub min_secs: f64,
    /// ...and must close once it spans this long.
    pub max_secs: f64,
    /// Pause between segments that counts as a natural cut point.
    pub pause_secs: f64,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            min_secs: 60.0,
            max_secs: 120.0,
            pause_secs: 1.5,
        }
    }
}

/// Curated digests: every `secs` of audio the LLM writes a new abstract (the compact
/// summary shown on top and fed back to the model, keeping the prompt small) and appends
/// the new stretch's content in full to the running account (the full text shown to the
/// user, never fed back) — and emits at most a couple of notable quotes and claims.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct DigestConfig {
    /// Seconds of transcript per digest.
    pub secs: f64,
}

impl Default for DigestConfig {
    fn default() -> Self {
        Self { secs: 600.0 }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct LlmConfig {
    /// llama-server base URL.
    pub url: String,
    /// Label stored in session metadata (llama-server serves whatever it was started with).
    pub model: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub timeout_secs: u64,
    /// Launch settings for a llama-server `tl` starts itself; one already running (e.g.
    /// from `scripts/start-servers.sh`) keeps its own. The web UI header overrides them
    /// at runtime (`<data>/llm-server.json`), restarting the server when it is idle.
    /// Total context in tokens, shared out across `parallel` slots.
    pub ctx_size: u32,
    /// Server slots, each with its own prompt cache (digests and relevance get one each).
    pub parallel: u32,
    /// KV cache type for K and V: f16, q8_0 (half the memory, near-lossless), q4_0 (a
    /// quarter, some loss). Quantized types run with flash attention, which llama.cpp
    /// requires for them.
    pub kv_cache: String,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8080".into(),
            model: "Qwen3-4B-Instruct-2507-Q4_K_M".into(),
            max_tokens: 3000,
            temperature: 0.2,
            timeout_secs: 300,
            ctx_size: 16384,
            parallel: 2,
            kv_cache: "f16".into(),
        }
    }
}

/// Embedding server: a second llama-server started with `--embedding` (M2).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct EmbedConfig {
    pub url: String,
    pub timeout_secs: u64,
    /// Instruction prepended to query texts (Qwen3-Embedding format); documents are
    /// embedded without it. Empty for models that take no instruction.
    pub query_instruction: String,
}

impl Default for EmbedConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8081".into(),
            timeout_secs: 60,
            query_instruction:
                "Given a statement made at a talk, retrieve the parts of a personal profile it relates to"
                    .into(),
        }
    }
}

/// The "me" profile and relevance scoring (M2).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ProfileConfig {
    /// Holds `profile.toml` (curated, hand-editable) and `corpus.sqlite` (chunks + embeddings).
    pub dir: PathBuf,
    /// Target corpus chunk size in characters.
    pub chunk_chars: usize,
    /// An item is sent to the LLM for theme scoring when its best theme similarity is at
    /// least this...
    pub prefilter_sim: f64,
    /// ...and it is among the window's `prefilter_top` most similar items.
    pub prefilter_top: usize,
    /// `for_me` score from which an item counts as a hit (live pin, cloud escalation).
    pub hit_score: f64,
}

impl Default for ProfileConfig {
    fn default() -> Self {
        Self {
            dir: crate::paths::data_root().join("profile"),
            chunk_chars: 1200,
            prefilter_sim: 0.35,
            prefilter_top: 5,
            hit_score: 0.7,
        }
    }
}

/// Cloud escalation to Claude (M5). Needs `ANTHROPIC_API_KEY` (or `ANTHROPIC_AUTH_TOKEN`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct CloudConfig {
    /// Master switch; with it off nothing ever leaves the machine.
    pub enabled: bool,
    pub base_url: String,
    pub model: String,
    /// `low` | `medium` | `high` | `xhigh` | `max`.
    pub effort: String,
    pub max_tokens: u32,
    pub timeout_secs: u64,
    /// Hard cap on spend per session, in USD (estimated before each call).
    pub session_budget_usd: f64,
}

impl Default for CloudConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            base_url: "https://api.anthropic.com".into(),
            model: "claude-opus-5-5".into(),
            effort: "medium".into(),
            max_tokens: 8000,
            timeout_secs: 300,
            session_budget_usd: 2.0,
        }
    }
}

/// Event priming (M4).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct PrimingConfig {
    /// Where `tl prime` writes session.json files.
    pub dir: PathBuf,
    /// Extract event details with Claude instead of the local LLM (public web text only).
    pub use_cloud: bool,
    /// Page text sent to the local LLM is cut to this many characters (its context is small).
    pub local_max_chars: usize,
}

impl Default for PrimingConfig {
    fn default() -> Self {
        Self {
            dir: crate::paths::data_root().join("primes"),
            use_cloud: false,
            local_max_chars: 14_000,
        }
    }
}

/// Live microphone capture (M3).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct LiveConfig {
    /// `auto` | `pw-record` | `parec` | `arecord` | `ffmpeg`.
    pub backend: String,
    /// Capture device (backend-specific name); default input when unset.
    pub device: Option<String>,
    /// Warn when the ASR falls this far behind the microphone.
    pub max_lag_secs: f64,
}

impl Default for LiveConfig {
    fn default() -> Self {
        Self {
            backend: "auto".into(),
            device: None,
            max_lag_secs: 8.0,
        }
    }
}

/// Local web UI.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    /// Address to listen on; keep it on localhost.
    pub bind: String,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:7878".into(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct StorageConfig {
    pub sessions_dir: PathBuf,
    /// Course presets (`<slug>.json`), shared by the lessons of one course.
    pub courses_dir: PathBuf,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            sessions_dir: crate::paths::data_root().join("sessions"),
            courses_dir: crate::paths::data_root().join("courses"),
        }
    }
}

impl Config {
    /// Load `path` if given, else `./config.toml` or the global config
    /// (`<config_root>/config.toml`, see [`crate::paths`]) if present, else defaults.
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let path = match path {
            Some(p) => p.to_path_buf(),
            None => match crate::paths::config_file() {
                Some(p) => p,
                None => return Ok(Self::default()),
            },
        };
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading config {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing config {}", path.display()))
    }

    /// Create the standard data directories (idempotent), so a first run finds an
    /// empty data store under the global data root instead of failing on first write.
    pub fn ensure_data_dirs(&self) -> Result<()> {
        for dir in [
            &self.storage.sessions_dir,
            &self.storage.courses_dir,
            &self.profile.dir,
            &self.priming.dir,
        ] {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("creating data directory {}", dir.display()))?;
        }
        // The data root itself (cloud log, saved model choices) and the model-server
        // logs live next to the sessions dir.
        if let Some(data) = self
            .storage
            .sessions_dir
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
        {
            std::fs::create_dir_all(data.join("logs"))
                .with_context(|| format!("creating data directory {}", data.join("logs").display()))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_toml_keeps_defaults() {
        let cfg: Config = toml::from_str(
            r#"
            [asr]
            threads = 4
            latency = "low"
            [llm]
            url = "http://localhost:9999"
            "#,
        )
        .unwrap();
        assert_eq!(cfg.asr.threads, 4);
        assert_eq!(cfg.asr.latency, Latency::Low);
        assert_eq!(cfg.asr.max_speakers, 8);
        assert_eq!(cfg.llm.url, "http://localhost:9999");
        assert_eq!(cfg.window.min_secs, 60.0);
        assert_eq!(cfg.asr.language, "en");
        assert_eq!(cfg.cloud.model, "claude-opus-5-5");
    }

    #[test]
    fn example_config_parses_and_matches_defaults() {
        let cfg: Config = toml::from_str(include_str!("../config.example.toml")).unwrap();
        let d = Config::default();
        assert_eq!(cfg.profile.prefilter_sim, d.profile.prefilter_sim);
        assert_eq!(cfg.cloud.session_budget_usd, d.cloud.session_budget_usd);
        assert_eq!(cfg.embed.query_instruction, d.embed.query_instruction);
        assert_eq!(cfg.ui.bind, d.ui.bind);
    }
}
