//! Courses: a high-level topic whose lessons share one offline preset.
//!
//! The data model has three levels: a **course** groups **lessons** (one database each),
//! and a lesson groups **recordings** (continuous capture runs). The course holds
//! everything that is per-course, not per-session: the event/code-of-conduct pages it
//! was prepared from, the recording rules read off them, the vocabulary the
//! transcription model likely does not know, the expected speakers and the
//! language(s) — so a new lesson reuses all of it without re-priming the same pages.
//! A session (lesson) adds only the date (automatic), an optional title, notes and the
//! speakers actually present (see [`Course::prime_for_lesson`]).
//!
//! `tl prime --course <slug>` (or the web UI's "Prepare course") opens or extends a
//! course from an event's pages; `tl live --course <slug>` starts a new lesson in it.
//! The loop closes online: when the digest model is confident that a word was
//! mistranscribed, the correction is saved into the preset, and future lessons in the
//! course bias their transcription toward it ([`crate::vocab::VocabBias`]).

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use chrono::{Datelike, Timelike};
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::prime::{ExpectedSpeaker, Prime, RecordingRules, ShortlistEntry};
use crate::store::now_rfc3339;

/// Only corrections the model is at least this confident about reach the preset.
pub const CORRECTION_CONFIDENCE: f64 = 0.8;
/// The preset vocabulary never grows past this many words.
pub const VOCAB_MAX: usize = 200;
/// How far before a slot starts a course still counts as "now" for auto-assignment.
pub const AUTO_ASSIGN_SOON_MINUTES: u32 = 30;
/// A slot with no end time lasts this long when checking whether now is inside it.
pub const SLOT_DEFAULT_MINUTES: u32 = 60;

/// One weekly time slot of a course, e.g. Monday 14:00–16:00.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScheduleSlot {
    /// Day of the week, ISO 8601: 1 = Monday … 7 = Sunday.
    pub day: u8,
    /// Start, "HH:MM" 24-hour local time.
    pub start: String,
    /// End, "HH:MM" 24-hour local time; empty means [`SLOT_DEFAULT_MINUTES`] long.
    pub end: String,
}

pub const DAY_NAMES: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

/// Parse a day of the week: ISO number (1=Mon…7=Sun) or an English name/prefix
/// ("mon", "monday", case-insensitive).
pub fn parse_day(s: &str) -> Option<u8> {
    let t = s.trim().to_ascii_lowercase();
    if let Ok(n) = t.parse::<u8>() {
        return (1..=7).contains(&n).then_some(n);
    }
    DAY_NAMES
        .iter()
        .position(|d| {
            let full = format!("{}day", d.to_ascii_lowercase());
            t == d.to_ascii_lowercase() || t == full
        })
        .map(|i| i as u8 + 1)
}

/// Parse "HH:MM" into minutes since midnight.
pub fn parse_hhmm(s: &str) -> Option<u32> {
    let (h, m) = s.trim().split_once(':')?;
    let h: u32 = h.trim().parse().ok()?;
    let m: u32 = m.trim().parse().ok()?;
    (h < 24 && m < 60).then_some(h * 60 + m)
}

/// Parse a schedule as entered by the user: slots separated by `,` or `;`,
/// each `Day HH:MM-HH:MM` (the end is optional, as is the dash).
pub fn parse_schedule(text: &str) -> Result<Vec<ScheduleSlot>> {
    let mut slots = Vec::new();
    for part in text.split([',', ';']) {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (day_s, rest) = part
            .split_once(char::is_whitespace)
            .with_context(|| format!("bad slot {part:?} (expected `Mon 14:00-16:00`)"))?;
        let day = parse_day(day_s)
            .with_context(|| format!("bad day {day_s:?} in {part:?} (Mon…Sun or 1…7)"))?;
        let rest = rest.trim();
        let (start, end) = match rest.split_once(['-', '–', '—']) {
            Some((a, b)) => (a.trim(), b.trim()),
            None => (rest, ""),
        };
        let start_min = parse_hhmm(start)
            .with_context(|| format!("bad start time {start:?} in {part:?} (expected HH:MM)"))?;
        let end_min = if end.is_empty() {
            None
        } else {
            Some(
                parse_hhmm(end)
                    .with_context(|| format!("bad end time {end:?} in {part:?} (expected HH:MM)"))?,
            )
        };
        if let Some(e) = end_min
            && e <= start_min
        {
            bail!("slot {part:?} ends before it starts");
        }
        slots.push(ScheduleSlot {
            day,
            start: start.to_string(),
            end: end.to_string(),
        });
    }
    Ok(slots)
}

impl ScheduleSlot {
    fn start_min(&self) -> u32 {
        parse_hhmm(&self.start).unwrap_or(0)
    }
    fn end_min(&self) -> u32 {
        parse_hhmm(&self.end).unwrap_or(self.start_min() + SLOT_DEFAULT_MINUTES)
    }
    /// "Mon 14:00–16:00" (an open slot shows just the start).
    pub fn text(&self) -> String {
        let day = DAY_NAMES[self.day.clamp(1, 7) as usize - 1];
        if self.end.is_empty() {
            format!("{day} {}", self.start)
        } else {
            format!("{day} {}–{}", self.start, self.end)
        }
    }
    /// Whether `now` (ISO weekday 1–7, minutes since midnight) is inside the slot
    /// or starts within `soon` minutes.
    pub fn matches(&self, day: u8, minutes: u32, soon: u32) -> bool {
        self.day == day && minutes >= self.start_min().saturating_sub(soon) && minutes <= self.end_min()
    }
    /// Whether `now` is strictly inside the slot (not just before it).
    pub fn contains(&self, day: u8, minutes: u32) -> bool {
        self.day == day && minutes >= self.start_min() && minutes <= self.end_min()
    }
}

fn default_active() -> bool {
    true
}

/// The course scheduled at `now`, if exactly the auto-assignment should pick one:
/// an active course with a slot that contains now (or starts within
/// [`AUTO_ASSIGN_SOON_MINUTES`]). Courses in progress win over upcoming ones; ties
/// go to the earliest start. Returns the course, whether it is in progress, and
/// the slot's text.
pub fn course_for_now(cfg: &Config, now: &chrono::DateTime<chrono::Local>) -> Option<(Course, bool, String)> {
    let day = now.weekday().num_days_from_monday() as u8 + 1;
    let minutes = now.hour() * 60 + now.minute();
    let mut best: Option<(Course, bool, String, u32)> = None;
    for c in Course::list(cfg) {
        if !c.active {
            continue;
        }
        for slot in &c.schedule {
            if !slot.matches(day, minutes, AUTO_ASSIGN_SOON_MINUTES) {
                continue;
            }
            let in_progress = slot.contains(day, minutes);
            let rank = (in_progress, std::cmp::Reverse(slot.start_min()));
            let better = match &best {
                None => true,
                Some((_, b_in, _, b_start)) => rank > (*b_in, std::cmp::Reverse(*b_start)),
            };
            if better {
                best = Some((c.clone(), in_progress, slot.text(), slot.start_min()));
            }
        }
    }
    best.map(|(c, in_progress, text, _)| (c, in_progress, text))
}

/// One preset word and where it came from.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CourseWord {
    /// Display spelling, as it should be transcribed (`Kubernetes`).
    pub word: String,
    /// `primed` (from event pages) or `online` (a confirmed mistranscription).
    pub source: String,
    /// 1.0 for primed words; the model's confidence for online ones.
    pub confidence: f64,
    /// Times the word occurred in transcripts or was confirmed.
    pub times: usize,
}

/// A course's shared offline preset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Course {
    pub slug: String,
    pub title: String,
    /// Expected languages, ISO 639-1, most likely first.
    pub languages: Vec<String>,
    /// Event / code-of-conduct pages the course was prepared from (the union over
    /// all preparations; they are fetched again when the course is re-prepared).
    pub urls: Vec<String>,
    #[serde(rename = "abstract")]
    pub abstract_text: String,
    pub date: String,
    pub venue: String,
    /// Recording rules read from the pages — per course, not per session.
    pub rules: RecordingRules,
    /// Expected speakers seen across the course's lessons.
    pub speakers: Vec<ExpectedSpeaker>,
    /// "Worth talking to" hooks from the last preparation.
    pub shortlist: Vec<ShortlistEntry>,
    /// Words the transcription model likely does not know, best first.
    pub vocabulary: Vec<CourseWord>,
    /// Weekly time slots when the course usually takes place (optional, but
    /// recommended): `tl live` and the web UI auto-assign the course when now is
    /// in or shortly before one of its slots.
    pub schedule: Vec<ScheduleSlot>,
    /// Inactive courses are not auto-assigned and are hidden from the calendar.
    #[serde(default = "default_active")]
    pub active: bool,
    /// Lessons in this course never go to Claude, unless a lesson explicitly allows it
    /// (`session.cloud_override`).
    pub offline: bool,
    pub created_at: String,
    pub updated_at: String,
}

// Manual Default so new courses start active (a derived bool would default to false).
impl Default for Course {
    fn default() -> Self {
        Self {
            slug: String::new(),
            title: String::new(),
            languages: Vec::new(),
            urls: Vec::new(),
            abstract_text: String::new(),
            date: String::new(),
            venue: String::new(),
            rules: RecordingRules::default(),
            speakers: Vec::new(),
            shortlist: Vec::new(),
            vocabulary: Vec::new(),
            schedule: Vec::new(),
            active: true,
            offline: false,
            created_at: String::new(),
            updated_at: String::new(),
        }
    }
}

/// A slug becomes a file name: keep it to path-safe characters.
pub fn valid_slug(slug: &str) -> bool {
    !slug.is_empty()
        && slug.len() <= 60
        && slug
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
}

impl Course {
    pub fn dir(cfg: &Config) -> PathBuf {
        cfg.storage.courses_dir.clone()
    }

    pub fn path(cfg: &Config, slug: &str) -> PathBuf {
        Self::dir(cfg).join(format!("{slug}.json"))
    }

    /// The course with this slug, or `None` when it was never opened.
    pub fn load(cfg: &Config, slug: &str) -> Result<Option<Course>> {
        if !valid_slug(slug) {
            bail!("bad course slug {slug:?}");
        }
        let path = Self::path(cfg, slug);
        if !path.exists() {
            return Ok(None);
        }
        let text =
            std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text)
            .with_context(|| format!("parsing {}", path.display()))
            .map(Some)
    }

    pub fn save(&self, cfg: &Config) -> Result<()> {
        let path = Self::path(cfg, &self.slug);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    /// Every course preset on disk, by slug.
    pub fn list(cfg: &Config) -> Vec<Course> {
        let mut out = Vec::new();
        if let Ok(rd) = std::fs::read_dir(Self::dir(cfg)) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "json")
                    && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                    && valid_slug(stem)
                    && let Ok(Some(c)) = Self::load(cfg, stem)
                {
                    out.push(c);
                }
            }
        }
        out.sort_by(|a, b| a.slug.cmp(&b.slug));
        out
    }

    /// The preset's display words, for `VocabBias`.
    pub fn words(&self) -> Vec<String> {
        self.vocabulary.iter().map(|w| w.word.clone()).collect()
    }

    /// The schedule as one line, e.g. "Mon 14:00–16:00, Wed 14:00–16:00" ("—" when empty).
    pub fn schedule_text(&self) -> String {
        if self.schedule.is_empty() {
            "—".into()
        } else {
            self.schedule.iter().map(|s| s.text()).collect::<Vec<_>>().join(", ")
        }
    }

    /// Replace the weekly schedule (empty text clears it).
    pub fn set_schedule(&mut self, cfg: &Config, text: &str) -> Result<()> {
        self.schedule = parse_schedule(text)?;
        self.touch();
        self.save(cfg)
    }

    /// Mark the course active (used for auto-assignment and shown in the
    /// calendar) or inactive (neither).
    pub fn set_active(&mut self, cfg: &Config, active: bool) -> Result<()> {
        self.active = active;
        self.touch();
        self.save(cfg)
    }

    /// Keep this course's lessons away from Claude (or stop doing so). Applies to its past
    /// lessons too: the flag is read when a call is about to be made.
    pub fn set_offline(&mut self, cfg: &Config, offline: bool) -> Result<()> {
        self.offline = offline;
        self.touch();
        self.save(cfg)
    }

    /// Create an empty course preset (no pages read yet): sessions can be assigned
    /// to it right away, and a later preparation ([`Course::open_for_prime`]) extends
    /// it — an existing title is kept, the pages, rules, vocabulary and speakers are
    /// folded in.
    pub fn create(cfg: &Config, slug: &str, title: &str) -> Result<Course> {
        if !valid_slug(slug) {
            bail!("bad course slug {slug:?} (letters, digits, '-' and '_', at most 60 chars)");
        }
        if Self::load(cfg, slug)?.is_some() {
            bail!("course {slug:?} already exists");
        }
        let c = Course {
            slug: slug.to_string(),
            title: title.trim().to_string(),
            created_at: now_rfc3339(),
            updated_at: now_rfc3339(),
            ..Default::default()
        };
        c.save(cfg)?;
        Ok(c)
    }

    /// Rename the course: a new title and/or a new slug. A slug change moves the
    /// preset file; re-pointing the lessons that belong to the course is the caller's
    /// job (they live in the session databases, see `Store::set_course`).
    pub fn rename(&mut self, cfg: &Config, new_slug: Option<&str>, title: Option<&str>) -> Result<()> {
        let old_slug = self.slug.clone();
        if let Some(ns) = new_slug.filter(|ns| *ns != old_slug) {
            if !valid_slug(ns) {
                bail!("bad course slug {ns:?} (letters, digits, '-' and '_', at most 60 chars)");
            }
            if Self::load(cfg, ns)?.is_some() {
                bail!("course {ns:?} already exists");
            }
            self.slug = ns.to_string();
        }
        if let Some(t) = title.filter(|t| !t.trim().is_empty()) {
            self.title = t.trim().to_string();
        }
        self.touch();
        self.save(cfg)?;
        if self.slug != old_slug {
            let old_path = Self::path(cfg, &old_slug);
            std::fs::remove_file(&old_path)
                .with_context(|| format!("removing the old preset {}", old_path.display()))?;
        }
        Ok(())
    }

    /// Open (or create) the course `slug` and fold `p`'s priming into its preset.
    pub fn open_for_prime(cfg: &Config, slug: &str, p: &Prime) -> Result<Course> {
        if !valid_slug(slug) {
            bail!("bad course slug {slug:?}");
        }
        let mut c = Self::load(cfg, slug)?.unwrap_or_else(|| Course {
            slug: slug.to_string(),
            title: p.title.clone(),
            created_at: now_rfc3339(),
            ..Default::default()
        });
        c.absorb_prime(p);
        c.save(cfg)?;
        Ok(c)
    }

    /// Merge an event's priming into the preset: languages, speakers and the primed
    /// vocabulary (existing entries win; nothing is removed), the page URLs (union),
    /// and the descriptive fields of the latest preparation (abstract, date, venue,
    /// recording rules, shortlist).
    pub fn absorb_prime(&mut self, p: &Prime) {
        if self.title.is_empty() {
            self.title = p.title.clone();
        }
        for u in &p.urls {
            if !self.urls.contains(u) {
                self.urls.push(u.clone());
            }
        }
        if !p.abstract_text.is_empty() {
            self.abstract_text = p.abstract_text.clone();
        }
        if !p.date.is_empty() {
            self.date = p.date.clone();
        }
        if !p.venue.is_empty() {
            self.venue = p.venue.clone();
        }
        // A rules verdict backed by excerpts (or any explicit verdict) replaces the
        // stored one; an unclear re-reading keeps the stricter earlier verdict.
        if !p.rules.excerpts.is_empty()
            || (!p.rules.recording.is_empty() && p.rules.recording != "unclear")
        {
            self.rules = p.rules.clone();
        }
        if !p.shortlist.is_empty() {
            self.shortlist = p.shortlist.clone();
        }
        for l in &p.languages {
            if !self.languages.contains(l) {
                self.languages.push(l.clone());
            }
        }
        for s in &p.speakers {
            if !self.speakers.iter().any(|e| e.name.eq_ignore_ascii_case(&s.name)) {
                self.speakers.push(s.clone());
            }
        }
        for w in &p.vocabulary {
            let key = w.to_lowercase();
            if self.vocabulary.iter().any(|e| e.word.to_lowercase() == key) {
                continue;
            }
            if self.vocabulary.len() >= VOCAB_MAX {
                break;
            }
            self.vocabulary.push(CourseWord {
                word: w.clone(),
                source: "primed".into(),
                confidence: 1.0,
                times: 0,
            });
        }
        self.touch();
    }

    /// Record an online-confirmed mistranscription. `heard` must actually occur as a
    /// word in `transcript_text` (lowercase it first) — the model's confidence is not
    /// enough on its own. Returns whether a new word was added to the preset.
    pub fn record_correction(
        &mut self,
        heard: &str,
        intended: &str,
        confidence: f64,
        transcript_text: &str,
    ) -> bool {
        if confidence < CORRECTION_CONFIDENCE {
            return false;
        }
        let heard = heard
            .trim()
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase();
        let intended = intended.trim();
        let sane = !heard.is_empty()
            && !intended.is_empty()
            && intended.chars().count() <= 40
            && intended.chars().any(|c| c.is_alphanumeric());
        if !sane {
            return false;
        }
        let occurs = transcript_text
            .split(|c: char| !c.is_alphanumeric())
            .any(|w| w == heard);
        if !occurs {
            return false;
        }
        let key = intended.to_lowercase();
        if let Some(w) = self
            .vocabulary
            .iter_mut()
            .find(|w| w.word.to_lowercase() == key)
        {
            w.times += 1;
            if w.confidence < confidence {
                w.confidence = confidence;
            }
            self.touch();
            return false; // already in the preset
        }
        if self.vocabulary.len() >= VOCAB_MAX {
            // Make room by dropping the oldest online-sourced word; primed words stay.
            match self.vocabulary.iter().position(|w| w.source == "online") {
                Some(pos) => {
                    self.vocabulary.remove(pos);
                }
                None => return false,
            }
        }
        self.vocabulary.push(CourseWord {
            word: intended.to_string(),
            source: "online".into(),
            confidence,
            times: 1,
        });
        self.touch();
        true
    }

    /// The priming a lesson in this course starts with: the course's pages, rules,
    /// vocabulary and languages, plus the speakers expected in *this* session.
    /// `session_speakers` are "Name" or "Name, Affiliation" lines — usually a
    /// selection from the course's speaker list, but ad-hoc (per-session) names are
    /// allowed; they become bare expected speakers. The session's own title wins
    /// over the course title.
    pub fn prime_for_lesson(&self, title: Option<String>, session_speakers: &[String]) -> Prime {
        let mut speakers: Vec<ExpectedSpeaker> = Vec::new();
        for line in session_speakers {
            let (name, aff) = line.split_once(',').unwrap_or((line.as_str(), ""));
            let name = name.trim();
            if name.is_empty() {
                continue;
            }
            match self
                .speakers
                .iter()
                .find(|s| s.name.eq_ignore_ascii_case(name))
            {
                Some(s) => speakers.push(s.clone()),
                None => speakers.push(ExpectedSpeaker {
                    name: name.into(),
                    affiliation: aff.trim().into(),
                    ..Default::default()
                }),
            }
        }
        Prime {
            title: title
                .filter(|t| !t.trim().is_empty())
                .unwrap_or_else(|| self.title.clone()),
            urls: self.urls.clone(),
            fetched_at: now_rfc3339(),
            abstract_text: self.abstract_text.clone(),
            date: self.date.clone(),
            venue: self.venue.clone(),
            languages: self.languages.clone(),
            speakers,
            rules: self.rules.clone(),
            shortlist: self.shortlist.clone(),
            topic_tag: self.slug.clone(),
            vocabulary: self.words(),
            course: Some(self.slug.clone()),
            extracted_by: format!("course preset {}", self.slug),
        }
    }

    fn touch(&mut self) {
        self.updated_at = now_rfc3339();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(test: &str) -> (Config, PathBuf) {
        // One directory per test: tests run in parallel and must not see each
        // other's files.
        let dir = std::env::temp_dir().join(format!("tl-course-test-{test}"));
        let _ = std::fs::remove_dir_all(&dir);
        let mut cfg = Config::default();
        cfg.storage.courses_dir = dir.clone();
        (cfg, dir)
    }

    fn prime() -> Prime {
        Prime {
            title: "Rust async workshop".into(),
            urls: vec!["https://conf.example/rust-async".into()],
            languages: vec!["en".into()],
            rules: RecordingRules {
                recording: "not_allowed".into(),
                summary: "No recording.".into(),
                excerpts: vec!["Audio recording is not permitted.".into()],
            },
            speakers: vec![ExpectedSpeaker {
                name: "Alice".into(),
                affiliation: "ACME".into(),
                ..Default::default()
            }],
            vocabulary: vec!["Kubernetes".into()],
            topic_tag: "rust-async".into(),
            ..Default::default()
        }
    }

    #[test]
    fn open_for_prime_creates_and_extends_the_preset() {
        let (cfg, _) = cfg("open_for_prime");
        let c = Course::open_for_prime(&cfg, "rust-async", &prime()).unwrap();
        assert_eq!(c.title, "Rust async workshop");
        assert_eq!(c.words(), vec!["Kubernetes".to_string()]);
        // A second lesson's prime merges in without duplicating.
        let mut p2 = prime();
        p2.title = "Rust async workshop, part 2".into();
        p2.speakers.push(ExpectedSpeaker {
            name: "Bob".into(),
            ..Default::default()
        });
        p2.vocabulary.push("Kubernetes".into());
        p2.vocabulary.push("WebGraph".into());
        p2.urls.push("https://conf.example/rust-async-2".into());
        // An unclear re-reading keeps the stricter earlier rules verdict.
        p2.rules = RecordingRules {
            recording: "unclear".into(),
            ..Default::default()
        };
        let c = Course::open_for_prime(&cfg, "rust-async", &p2).unwrap();
        assert_eq!(c.title, "Rust async workshop", "the first title stays");
        assert_eq!(c.speakers.len(), 2);
        assert_eq!(c.words().len(), 2);
        assert_eq!(
            c.urls,
            vec![
                "https://conf.example/rust-async".to_string(),
                "https://conf.example/rust-async-2".to_string()
            ],
            "page URLs accumulate"
        );
        assert_eq!(c.rules.recording, "not_allowed", "unclear does not override");
        // An explicit verdict backed by excerpts replaces the stored one.
        let mut p3 = prime();
        p3.rules = RecordingRules {
            recording: "allowed".into(),
            excerpts: vec!["You may record.".into()],
            ..Default::default()
        };
        let c = Course::open_for_prime(&cfg, "rust-async", &p3).unwrap();
        assert_eq!(c.rules.recording, "allowed");
        assert_eq!(Course::load(&cfg, "rust-async").unwrap().unwrap(), c);
        assert!(Course::load(&cfg, "nope").unwrap().is_none());
        assert!(Course::load(&cfg, "../evil").is_err(), "slug must be path-safe");
    }

    #[test]
    fn prime_for_lesson_selects_course_speakers_and_allows_temporary_ones() {
        let (cfg, _) = cfg("prime_for_lesson");
        let c = Course::open_for_prime(&cfg, "rust-async", &prime()).unwrap();
        let p = c.prime_for_lesson(
            Some("Lesson 2".into()),
            &["alice".into(), "Bob, Initech".into()],
        );
        assert_eq!(p.title, "Lesson 2", "the session title wins");
        assert_eq!(p.course.as_deref(), Some("rust-async"));
        assert_eq!(p.topic_tag, "rust-async");
        assert_eq!(p.vocabulary, vec!["Kubernetes".to_string()]);
        assert_eq!(p.rules.recording, "not_allowed");
        assert_eq!(p.speakers.len(), 2);
        assert_eq!(p.speakers[0].name, "Alice", "matched case-insensitively…");
        assert_eq!(p.speakers[0].affiliation, "ACME", "…keeping the course entry");
        assert_eq!(p.speakers[1].name, "Bob");
        assert_eq!(p.speakers[1].affiliation, "Initech", "a temporary per-session speaker");
        // No session title: the course title; no selection: no expected speakers.
        let p = c.prime_for_lesson(None, &[]);
        assert_eq!(p.title, "Rust async workshop");
        assert!(p.speakers.is_empty());
    }

    #[test]
    fn record_correction_needs_confidence_grounding_and_adds_once() {
        let (cfg, _) = cfg("record_correction");
        let mut c = Course::open_for_prime(&cfg, "rust-async", &prime()).unwrap();
        let text = "we deploy kubernetis with tokyo drift daily".to_string();
        // Too unsure: rejected.
        assert!(!c.record_correction("kubernetis", "Kubernetes", 0.5, &text));
        // Not in the transcript: rejected (the model may be inventing).
        assert!(!c.record_correction("docker", "Docker", 0.95, &text));
        // Already in the preset: counted, not added again.
        assert!(!c.record_correction("kubernetis", "Kubernetes", 0.9, &text));
        let k = c.vocabulary.iter().find(|w| w.word == "Kubernetes").unwrap();
        assert_eq!(k.source, "primed", "the primed entry is kept, not duplicated");
        assert_eq!(k.times, 1);
        // A new word the model is confident about: added, then only counted.
        assert!(c.record_correction("tokyo", "Tokio", 0.85, &text));
        assert!(!c.record_correction("tokyo", "Tokio", 0.85, &text));
        let t = c.vocabulary.iter().find(|w| w.word == "Tokio").unwrap();
        assert_eq!(t.source, "online");
        assert_eq!(t.times, 2);
        assert!(!c.updated_at.is_empty());
    }

    #[test]
    fn preset_vocabulary_is_capped_by_evicting_online_words() {
        let word = |w: &str, source: &str| CourseWord {
            word: w.into(),
            source: source.into(),
            confidence: 1.0,
            times: 0,
        };
        let mut c = Course {
            slug: "big".into(),
            vocabulary: (0..VOCAB_MAX).map(|i| word(&format!("Primed{i}"), "primed")).collect(),
            ..Default::default()
        };
        let text = "aaaa bbbb".to_string();
        assert!(
            !c.record_correction("aaaa", "NewWord", 0.9, &text),
            "full of primed words: no room"
        );
        // Swap one primed word for an online one: now there is something to evict.
        c.vocabulary[0] = word("OldOnline", "online");
        assert!(c.record_correction("aaaa", "NewWord", 0.9, &text));
        assert!(!c.vocabulary.iter().any(|w| w.word == "OldOnline"));
        assert!(c.vocabulary.iter().any(|w| w.word == "NewWord"));
        assert!(c.vocabulary.len() <= VOCAB_MAX);
    }

    #[test]
    fn create_makes_an_empty_preset_once_and_prepare_extends_it() {
        let (cfg, _) = cfg("create");
        let c = Course::create(&cfg, "probabilistic-ai", "Probabilistic AI").unwrap();
        assert_eq!(c.slug, "probabilistic-ai");
        assert_eq!(c.title, "Probabilistic AI");
        assert!(c.vocabulary.is_empty());
        assert!(c.urls.is_empty());
        assert!(Course::create(&cfg, "probabilistic-ai", "again").is_err(), "duplicate slug");
        assert!(Course::create(&cfg, "../evil", "x").is_err(), "slug must be path-safe");
        // A later preparation extends the empty preset and keeps its title.
        let c = Course::open_for_prime(&cfg, "probabilistic-ai", &prime()).unwrap();
        assert_eq!(c.title, "Probabilistic AI", "the title given at creation stays");
        assert_eq!(c.words(), vec!["Kubernetes".to_string()]);
        assert_eq!(c.urls, vec!["https://conf.example/rust-async".to_string()]);
    }

    #[test]
    fn rename_changes_title_and_moves_the_preset_file() {
        let (cfg, dir) = cfg("rename");
        let mut c = Course::create(&cfg, "rust-async", "Rust async").unwrap();
        c.rename(&cfg, Some("async-rust"), Some("Async Rust seminar")).unwrap();
        assert_eq!(c.slug, "async-rust");
        assert_eq!(c.title, "Async Rust seminar");
        assert!(dir.join("async-rust.json").exists());
        assert!(!dir.join("rust-async.json").exists(), "the old preset file is gone");
        assert_eq!(Course::load(&cfg, "async-rust").unwrap().unwrap().title, "Async Rust seminar");
        assert!(Course::load(&cfg, "rust-async").unwrap().is_none());
        // Same slug / empty title: no-ops. A taken or unsafe slug: rejected.
        c.rename(&cfg, Some("async-rust"), Some("  ")).unwrap();
        assert_eq!(c.title, "Async Rust seminar");
        assert!(c.rename(&cfg, Some("../evil"), None).is_err());
        Course::create(&cfg, "taken", "Taken").unwrap();
        assert!(c.rename(&cfg, Some("taken"), None).is_err());
    }

    #[test]
    fn course_json_roundtrip() {
        let (cfg, _) = cfg("roundtrip");
        let mut c = Course::open_for_prime(&cfg, "rust-async", &prime()).unwrap();
        assert!(c.record_correction("tokyo", "Tokio", 0.9, "we run tokyo"));
        c.save(&cfg).unwrap();
        let back = Course::load(&cfg, "rust-async").unwrap().unwrap();
        assert_eq!(back, c);
        assert_eq!(Course::list(&cfg).len(), 1);
    }

    #[test]
    fn schedule_parsing_and_matching() {
        let slots = parse_schedule("Mon 14:00-16:00, wed 9:30, 3 18:00-19:30").unwrap();
        assert_eq!(slots.len(), 3);
        assert_eq!(slots[0].day, 1);
        assert_eq!(slots[1].day, 3);
        assert_eq!(slots[2].day, 3);
        assert_eq!(slots[0].text(), "Mon 14:00–16:00");
        assert_eq!(slots[1].text(), "Wed 9:30");
        // Inside, before (within the soon window), and outside the slot.
        assert!(slots[0].contains(1, 15 * 60));
        assert!(!slots[0].contains(1, 13 * 60));
        assert!(slots[0].matches(1, 13 * 60 + 30, AUTO_ASSIGN_SOON_MINUTES));
        assert!(!slots[0].matches(1, 13 * 60, AUTO_ASSIGN_SOON_MINUTES));
        assert!(!slots[0].matches(2, 15 * 60, AUTO_ASSIGN_SOON_MINUTES));
        // An open slot lasts SLOT_DEFAULT_MINUTES.
        assert!(slots[1].contains(3, 9 * 60 + 59));
        assert!(!slots[1].contains(3, 10 * 60 + 31));
        // Bad input is rejected.
        assert!(parse_schedule("Funday 14:00").is_err());
        assert!(parse_schedule("Mon 25:00").is_err());
        assert!(parse_schedule("Mon 16:00-14:00").is_err());
        assert!(parse_schedule("").unwrap().is_empty());
    }

    #[test]
    fn course_for_now_picks_active_in_progress_first() {
        use chrono::TimeZone;
        let (cfg, _) = cfg("for-now");
        let mut a = Course::create(&cfg, "aaa", "AAA").unwrap();
        a.set_schedule(&cfg, "Mon 14:00-16:00").unwrap();
        let mut b = Course::create(&cfg, "bbb", "BBB").unwrap();
        b.set_schedule(&cfg, "Mon 14:30-15:30").unwrap();
        // Monday 14:45 local: both match, both in progress — earlier start wins.
        let monday_1445 = chrono::Local
            .with_ymd_and_hms(2026, 11, 2, 14, 45, 0)
            .single()
            .unwrap();
        let (c, in_progress, slot) = course_for_now(&cfg, &monday_1445).unwrap();
        assert_eq!(c.slug, "aaa");
        assert!(in_progress);
        assert_eq!(slot, "Mon 14:00–16:00");
        // 13:45: both start within the soon window, neither in progress.
        let monday_1345 = chrono::Local
            .with_ymd_and_hms(2026, 11, 2, 13, 45, 0)
            .single()
            .unwrap();
        let (c, in_progress, _) = course_for_now(&cfg, &monday_1345).unwrap();
        assert_eq!(c.slug, "aaa");
        assert!(!in_progress);
        // Inactive courses are never picked; no slot, no match.
        a.set_active(&cfg, false).unwrap();
        b.set_active(&cfg, false).unwrap();
        assert!(course_for_now(&cfg, &monday_1445).is_none());
        let tuesday = chrono::Local
            .with_ymd_and_hms(2026, 11, 3, 14, 45, 0)
            .single()
            .unwrap();
        a.set_active(&cfg, true).unwrap();
        assert!(course_for_now(&cfg, &tuesday).is_none());
    }
}
