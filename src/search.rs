//! Lessons on disk and search across all of them ("who talked about speculative
//! decoding this year?"). Each lesson is its own SQLite file; there is no separate
//! global index to keep in sync. Lessons are grouped by the course they belong to, so
//! past data is browsable as course → lessons → recordings.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::Serialize;

use crate::config::Config;
use crate::course::ScheduleSlot;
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
    /// Course slug this lesson belongs to, if any.
    pub course: Option<String>,
    /// Explicitly moved out of a course ("keep unassigned" on the Courses page); a
    /// lesson that was never assigned a course is `false`.
    pub kept_unassigned: bool,
    pub segments: usize,
    pub windows: usize,
    pub items: usize,
    /// Capture runs (recordings) the lesson's transcript is made of.
    pub recordings: usize,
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
        course: m.course,
        kept_unassigned: m.kept_unassigned,
        segments,
        windows,
        items,
        recordings: store.recordings()?.len(),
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

/// A course as browsing shows it: the preset's identity and size.
#[derive(Debug, Clone, Serialize)]
pub struct CourseSummary {
    pub slug: String,
    pub title: String,
    /// Words in the shared preset (primed + confirmed online).
    pub vocabulary: usize,
}

/// One course's lessons (or every lesson that is not in a course, when `course` is
/// `None`), newest lesson first.
#[derive(Debug, Clone, Serialize)]
pub struct CourseGroup {
    pub course: Option<CourseSummary>,
    pub lessons: Vec<SessionInfo>,
}

/// All lessons grouped by course, groups newest first (by their newest lesson).
pub fn list_courses(cfg: &Config) -> Vec<CourseGroup> {
    let mut by_course: Vec<(Option<String>, Vec<SessionInfo>)> = Vec::new();
    for s in list_sessions(cfg) {
        let key = s.course.clone();
        match by_course.iter_mut().find(|(k, _)| *k == key) {
            Some((_, v)) => v.push(s),
            None => by_course.push((key, vec![s])),
        }
    }
    let mut groups: Vec<CourseGroup> = Vec::new();
    for (slug, mut lessons) in by_course {
        // RFC 3339 sorts lexically within one timezone offset; ids break ties.
        lessons.sort_by(|a, b| {
            (b.started_at.as_str(), b.id.as_str()).cmp(&(a.started_at.as_str(), a.id.as_str()))
        });
        let course = slug.map(|slug| {
            let preset = crate::course::Course::load(cfg, &slug).ok().flatten();
            CourseSummary {
                title: preset
                    .as_ref()
                    .map(|c| c.title.clone())
                    .filter(|t| !t.is_empty())
                    .unwrap_or_else(|| slug.clone()),
                slug,
                vocabulary: preset.as_ref().map(|c| c.vocabulary.len()).unwrap_or(0),
            }
        });
        groups.push(CourseGroup { course, lessons });
    }
    groups.sort_by(|a, b| b.last_at().cmp(a.last_at()));
    groups
}

impl CourseGroup {
    /// The newest lesson's `started_at` (lessons are sorted newest first).
    pub fn last_at(&self) -> &str {
        self.lessons.first().map_or("", |s| s.started_at.as_str())
    }
}

/// One prepared course as the pickers show it: the preset's identity and size, plus
/// how many lessons already belong to it. Unlike [`list_courses`] (which groups
/// lessons), this lists every course preset on disk, even before its first lesson.
#[derive(Debug, Clone, Serialize)]
pub struct CourseOverview {
    pub slug: String,
    pub title: String,
    pub languages: Vec<String>,
    pub urls: Vec<String>,
    /// The recording-rules verdict read from the pages (`allowed`, …, or empty).
    pub recording: String,
    /// Words in the shared preset (primed + confirmed online).
    pub vocabulary: usize,
    pub speakers: usize,
    pub lessons: usize,
    /// Weekly time slots; empty when the course has none set.
    pub schedule: Vec<ScheduleSlot>,
    /// Inactive courses are not auto-assigned and are hidden from the calendar.
    pub active: bool,
    /// An offline course's lessons don't go to Claude, unless one is explicitly allowed.
    pub offline: bool,
}

/// Every course preset in <courses_dir>, most lessons first.
pub fn course_overview(cfg: &Config) -> Vec<CourseOverview> {
    let lessons = list_sessions(cfg);
    let mut out: Vec<CourseOverview> = crate::course::Course::list(cfg)
        .into_iter()
        .map(|c| {
            let n = lessons
                .iter()
                .filter(|s| s.course.as_deref() == Some(c.slug.as_str()))
                .count();
            CourseOverview {
                slug: c.slug.clone(),
                title: c.title.clone(),
                languages: c.languages.clone(),
                urls: c.urls.clone(),
                recording: c.rules.recording.clone(),
                vocabulary: c.vocabulary.len(),
                speakers: c.speakers.len(),
                lessons: n,
                schedule: c.schedule.clone(),
                active: c.active,
                offline: c.offline,
            }
        })
        .collect();
    out.sort_by(|a, b| b.lessons.cmp(&a.lessons).then_with(|| a.slug.cmp(&b.slug)));
    out
}

#[derive(Debug, Clone, Serialize)]
pub struct Hit {
    pub session_id: String,
    pub session_title: String,
    /// Course slug the hit's lesson belongs to, if any.
    pub course: Option<String>,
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
                course: meta.course.clone(),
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
                course: meta.course.clone(),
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
        cfg.storage.courses_dir = dir.path().join("courses");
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

    #[test]
    fn lessons_group_by_course_recordings_counted() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.storage.sessions_dir = dir.path().into();
        cfg.storage.courses_dir = dir.path().join("courses");
        let mk = |id: &str, started: &str, course: Option<&str>| {
            let s = Store::create(
                &dir.path().join(format!("{id}.sqlite")),
                &SessionMeta {
                    id: id.into(),
                    title: format!("Lesson {id}"),
                    source_mode: "mic".into(),
                    started_at: started.into(),
                    course: course.map(str::to_string),
                    ..Default::default()
                },
            )
            .unwrap();
            s.insert_segment(&seg(0, 0.0, 1.0, "hello")).unwrap();
            s.start_recording(0.0, started).unwrap();
            s.finish_recording(1, started, 60.0).unwrap();
            s.start_recording(60.0, started).unwrap();
        };
        mk("l1", "2026-10-01T10:00:00Z", Some("rust-async"));
        mk("l2", "2026-10-08T10:00:00Z", Some("rust-async"));
        mk("l3", "2026-10-15T10:00:00Z", None);
        let groups = list_courses(&cfg);
        assert_eq!(groups.len(), 2, "one course group plus the ungrouped lessons");
        // Newest group first: the ungrouped lesson (Oct 15) leads.
        assert!(groups[0].course.is_none());
        assert_eq!(groups[0].lessons[0].id, "l3");
        let g = &groups[1];
        let c = g.course.as_ref().unwrap();
        assert_eq!(c.slug, "rust-async");
        assert_eq!(c.title, "rust-async", "no preset file: the slug stands in");
        assert_eq!(c.vocabulary, 0);
        assert_eq!(g.lessons.len(), 2);
        assert_eq!(g.lessons[0].id, "l2", "newest lesson first");
        assert_eq!(g.lessons[0].recordings, 2, "one row per capture run");
        assert_eq!(g.lessons[0].course.as_deref(), Some("rust-async"));
        // A preset file on disk fills in the title and the vocabulary size.
        let course = crate::course::Course {
            slug: "rust-async".into(),
            title: "Rust async seminar".into(),
            vocabulary: vec![crate::course::CourseWord {
                word: "Tokio".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        course.save(&cfg).unwrap();
        let g = &list_courses(&cfg)[1];
        let c = g.course.as_ref().unwrap();
        assert_eq!(c.title, "Rust async seminar");
        assert_eq!(c.vocabulary, 1);
        // The overview lists every preset on disk, with its lesson count — even a
        // course whose preset exists but has no lessons yet.
        let ov = course_overview(&cfg);
        assert_eq!(ov.len(), 1);
        assert_eq!(ov[0].slug, "rust-async");
        assert_eq!(ov[0].title, "Rust async seminar");
        assert_eq!(ov[0].lessons, 2);
        assert_eq!(ov[0].vocabulary, 1);
        assert_eq!(ov[0].speakers, 0);
    }
}
