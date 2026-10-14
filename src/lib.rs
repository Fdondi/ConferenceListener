//! Talk Listener: local-first listening to talks, panels and round tables.
//!
//! audio (file or microphone) → diarization + speaker-attributed streaming ASR (English
//! multitalker, or multilingual + timestamp merge) → SQLite (FTS5) → 60–120 s windows →
//! local LLM schema extraction → relevance to my profile (embeddings + local LLM) →
//! optional Claude escalation (takeaways, hooks, questions, debrief) → report and web UI.

pub mod asr;
pub mod audio;
pub mod bench;
pub mod cloud;
pub mod config;
pub mod embed;
pub mod escalate;
pub mod items;
pub mod llm;
pub mod pipeline;
pub mod prime;
pub mod profile;
pub mod relevance;
pub mod report;
pub mod search;
pub mod server;
pub mod store;
pub mod text;
pub mod window;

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
