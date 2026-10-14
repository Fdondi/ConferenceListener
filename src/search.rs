//! Sessions on disk and search across all of them ("who talked about speculative
//! decoding this year?"). Each session is its own SQLite file; there is no separate
//! global index to keep in sync.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::Serialize;

use crate::config::Config;
use crate::fmt_ts;
use crate::store::{SearchHit, Store};

#[derive(Debug, Clone, Serialize)]
pub struct SessionInfo {
    pub id: String,
    pub title: String,
    pub path: String,
    pub started_at: String,
    pub duration_secs: Option<f64>,
    pub source_mode: String,
    pub language: Option<String>,
    pub segments: usize,
    pub windows: usize,
    pub items: usize,
}

/// Session databases in the sessions directory, newest first.
pub fn session_paths(cfg: &Config) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&cfg.storage.sessions_dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "sqlite"))
                .collect()
        })
        .unwrap_or_default();
    paths.sort();
    paths.reverse();
    paths
}

pub fn session_info(path: &Path) -> Result<SessionInfo> {
    let store = Store::open(path)?;
    let m = store.session()?;
    let (segments, windows, items) = store.counts()?;
    Ok(SessionInfo {
        id: m.id,
        title: m.title,
        path: path.display().to_string(),
        started_at: m.started_at,
        duration_secs: m.duration_secs,
        source_mode: m.source_mode,
        language: m.language,
        segments,
        windows,
        items,
    })
}

pub fn list_sessions(cfg: &Config) -> Vec<SessionInfo> {
    session_paths(cfg)
        .iter()
        .filter_map(|p| match session_info(p) {
            Ok(i) => Some(i),
            Err(e) => {
                tracing::debug!("skipping {}: {e:#}", p.display());
                None
            }
        })
        .collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct Hit {
    pub session_id: String,
    pub session_title: String,
    pub path: String,
    /// `segment` or the item type.
    pub kind: String,
    pub id: i64,
    pub t: f64,
    pub speaker: String,
    pub snippet: String,
}

/// Search one session, with speaker names resolved.
pub fn search_session(path: &Path, query: &str, limit: usize) -> Result<Vec<Hit>> {
    let store = Store::open(path)?;
    let meta = store.session()?;
    let names: HashMap<usize, String> = store
        .speakers()?
        .into_iter()
        .filter_map(|s| s.name.map(|n| (s.slot, n)))
        .collect();
    let who = |slot: Option<usize>| match slot {
        Some(s) => names.get(&s).cloned().unwrap_or_else(|| format!("S{s}")),
        None => "?".into(),
    };
    Ok(store
        .search(query, limit)?
        .into_iter()
        .map(|h| match h {
            SearchHit::Segment { row, snippet } => Hit {
                session_id: meta.id.clone(),
                session_title: meta.title.clone(),
                path: path.display().to_string(),
                kind: "segment".into(),
                id: row.id,
                t: row.t_start,
                speaker: who(Some(row.slot)),
                snippet,
            },
            SearchHit::Item { row, snippet } => Hit {
                session_id: meta.id.clone(),
                session_title: meta.title.clone(),
                path: path.display().to_string(),
                kind: row.kind.clone(),
                id: row.id,
                t: row.spans.t0,
                speaker: who(row.slot),
                snippet,
            },
        })
        .collect())
}

/// Search every session (newest first), at most `limit` hits per session.
pub fn search_all(cfg: &Config, query: &str, limit: usize) -> Vec<Hit> {
    session_paths(cfg)
        .iter()
        .flat_map(|p| search_session(p, query, limit).unwrap_or_default())
        .collect()
}

pub fn print_hits(hits: &[Hit], with_session: bool) {
    if hits.is_empty() {
        println!("no matches");
    }
    for h in hits {
        let place = if with_session {
            format!("{} ", h.session_title)
        } else {
            String::new()
        };
        if h.kind == "segment" {
            println!("{place}[{}] {}: {}", fmt_ts(h.t), h.speaker, h.snippet);
        } else {
            println!(
                "{place}[{}] ({}, {}): {}",
                fmt_ts(h.t),
                h.kind,
                h.speaker,
                h.snippet
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{SessionMeta, tests::seg};

    #[test]
    fn searches_across_session_files() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.storage.sessions_dir = dir.path().into();
        for (id, text) in [
            ("a", "speculative decoding is fast"),
            ("b", "quantization matters"),
        ] {
            let s = Store::create(
                &dir.path().join(format!("{id}.sqlite")),
                &SessionMeta {
                    id: id.into(),
                    title: format!("Session {id}"),
                    source_mode: "file".into(),
                    started_at: "2026-10-01T10:00:00Z".into(),
                    ..Default::default()
                },
            )
            .unwrap();
            s.insert_segment(&seg(0, 0.0, 1.0, text)).unwrap();
            s.set_speaker(0, "Ada").unwrap();
        }
        assert_eq!(list_sessions(&cfg).len(), 2);
        let hits = search_all(&cfg, "decoding", 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].session_title, "Session a");
        assert_eq!(hits[0].speaker, "Ada");
    }
}
