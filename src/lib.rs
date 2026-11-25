//! Talk Listener: local-first listening to talks, panels and round tables.
//!
//! audio (file or microphone) → diarization + speaker-attributed streaming ASR (English
//! multitalker, or multilingual + timestamp merge) → SQLite (FTS5) → windows → ~10-minute
//! curated digests (running summary, ≤2 quotes / claims / questions each) on the local
//! LLM → relevance to my profile (embeddings + local LLM) → optional Claude escalation →
//! manual notes + final reconciled report → follow-up questions (`ask`) → report and web UI.

pub mod ask;
pub mod asr;
pub mod audio;
pub mod bench;
pub mod cloud;
pub mod config;
pub mod course;
pub mod embed;
pub mod escalate;
pub mod finalize;
pub mod items;
pub mod llm;
pub mod model_servers;
pub mod paths;
pub mod pipeline;
pub mod prime;
pub mod profile;
pub mod relevance;
pub mod removal;
pub mod report;
pub mod search;
pub mod server;
pub mod store;
pub mod text;
pub mod vocab;
pub mod window;

/// Crate version, from `Cargo.toml` (see `CHANGELOG.md` for the versioning convention).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// `mm:ss`, or `h:mm:ss` past one hour.
pub fn fmt_ts(secs: f64) -> String {
    let t = secs.max(0.0).round() as u64;
    let (h, m, s) = (t / 3600, (t / 60) % 60, t % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn fmt_ts() {
        assert_eq!(super::fmt_ts(0.0), "00:00");
        assert_eq!(super::fmt_ts(83.4), "01:23");
        assert_eq!(super::fmt_ts(3725.0), "1:02:05");
    }
}
