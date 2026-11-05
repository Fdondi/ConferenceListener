//! Session orchestration, the same for files and the microphone.
//!
//! ```text
//!  ASR thread:  AudioSource → SpeechEngine → SegmentBuilder ──segments──┐
//!  main thread: store segments → WindowBuilder → store windows ──ids────┼─► LLM thread, every
//!                                                                      │   ~10 minutes: if Claude
//!                                                                      │   can be used, nothing;
//!                                                                      │   otherwise (Analyzer)
//!                                                                      │   digest what is pending:
//!                                                                      │   last summary + new
//!                                                                      │   stretch → updated
//!                                                                      │   summary + ≤2 each of
//!                                                                      │   quotes / claims
//!                                                                      │   → relevance (M2)
//! ```
//! The LLM worker may fall behind; the ASR thread never waits for it. A live source is
//! paced by the microphone; a file runs as fast as the hardware allows.
//!
//! The local LLM is only the fallback for when Claude can't be used: while [`cloud::route`]
//! says Claude, it isn't started and windows stay pending until the user finalizes.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use crossbeam_channel::{Receiver, unbounded};

use crate::asr::{self, Segment, SegmentBuilder};
use crate::audio::{AudioSource, FileSource, MicSource, MicStats, PrefixedSource, probe_duration};
use crate::cloud::{self, CloudClient, Route};
use crate::config::Config;
use crate::course::Course;
use crate::escalate::Escalator;
use crate::fmt_ts;
use crate::items;
use crate::llm::{LlamaClient, Timings, digest};
use crate::prime::Prime;
use crate::profile::Profile;
use crate::relevance::RelevanceCtx;
use crate::report;
use crate::store::{SessionMeta, Store, WindowRow, now_rfc3339};
use crate::text::slug;
use crate::vocab::{VocabBias, VocabTally};
use crate::window::{ClosedWindow, WindowBuilder, WindowSeg};

/// Confidence of a name from an introduction that matches an expected (primed) speaker.
const PRIMED_INTRO_CONFIDENCE: f64 = 0.75;
/// How long finalize waits for a session's tail to be digested before going ahead.
const WORKER_WAIT: Duration = Duration::from_secs(15 * 60);

/// The session whose digest worker is running (one pipeline per process).
static DIGESTING: Mutex<Option<String>> = Mutex::new(None);

fn session_stem(db: &Path) -> String {
    db.file_stem()
        .map_or_else(String::new, |s| s.to_string_lossy().into_owned())
}

/// Marks a session's digest worker as running, for as long as this lives.
struct WorkerRunning;

impl WorkerRunning {
    fn begin(db: &Path) -> Self {
        *DIGESTING.lock().unwrap_or_else(|e| e.into_inner()) = Some(session_stem(db));
        Self
    }
}

impl Drop for WorkerRunning {
    fn drop(&mut self) {
        *DIGESTING.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// Wait for this session's digest worker to finish, so a local catch-up can't digest the
/// same windows at the same time. Returns at once if it isn't running.
pub fn wait_for_worker(db: &Path) {
    let stem = session_stem(db);
    let deadline = Instant::now() + WORKER_WAIT;
    while Instant::now() < deadline {
        if DIGESTING.lock().unwrap_or_else(|e| e.into_inner()).as_deref() != Some(stem.as_str()) {
            return;
        }
        thread::sleep(Duration::from_secs(1));
    }
    tracing::warn!("the session's digest worker is still running; going ahead anyway");
}

#[derive(Debug, Clone, Default)]
pub struct ProcessOptions {
    pub input: PathBuf,
    pub title: Option<String>,
    /// Transcribe only; windows stay pending for a later `tl extract`.
    pub no_llm: bool,
    /// Only process the first N seconds.
    pub max_secs: Option<f64>,
    /// Database path (default: `<sessions_dir>/<session id>.sqlite`).
    pub db: Option<PathBuf>,
    pub prime: Option<Prime>,
    /// Course slug: this lesson joins the course and reuses its shared preset.
    pub course: Option<String>,
    /// Language override (`en`, `it`, `auto`, …); default from config / priming.
    pub language: Option<String>,
    /// Mark this lesson offline: it never goes to Claude until you say otherwise.
    pub no_cloud: bool,
    /// Allow Claude for this lesson even if its course is offline.
    pub allow_cloud: bool,
}

#[derive(Debug, Clone, Default)]
pub struct LiveOptions {
    pub title: Option<String>,
    /// Manual notes for this session, stored at creation (the After tab's notes box).
    pub notes: Option<String>,
    pub db: Option<PathBuf>,
    pub prime: Option<Prime>,
    /// Course slug: this lesson joins the course and reuses its shared preset.
    pub course: Option<String>,
    pub language: Option<String>,
    pub no_llm: bool,
    /// Mark this lesson offline: it never goes to Claude until you say otherwise.
    pub no_cloud: bool,
    /// Allow Claude for this lesson even if its course is offline.
    pub allow_cloud: bool,
    /// Keep the captured audio as a WAV next to the database (off by default).
    pub keep_audio: bool,
    /// Print segments to stdout as they are transcribed.
    pub echo: bool,
    /// Continue the session in `db` (id from a previous Ctrl-C) instead of starting one.
    pub resume: bool,
}

#[derive(Debug, Clone)]
pub struct ProcessOutcome {
    pub db_path: PathBuf,
    pub report_path: PathBuf,
    pub audio_secs: f64,
    pub asr_wall_secs: f64,
    pub segments: usize,
    pub windows: usize,
    pub language: String,
    pub llm: ExtractStats,
}

#[derive(Debug, Clone, Default)]
pub struct ExtractStats {
    pub done: usize,
    pub failed: usize,
    pub predicted_tokens: u64,
    pub predicted_ms: f64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub relevance_hits: usize,
}

impl ExtractStats {
    fn add(&mut self, t: &Timings) {
        self.done += 1;
        self.predicted_tokens += t.predicted_n;
        self.predicted_ms += t.predicted_ms;
        self.prompt_tokens += t.prompt_n;
        self.cached_tokens += t.cache_n;
    }

    pub fn tokens_per_sec(&self) -> f64 {
        if self.predicted_ms > 0.0 {
            self.predicted_tokens as f64 / (self.predicted_ms / 1000.0)
        } else {
            0.0
        }
    }
}

/// State a running session shares with the UI and the Ctrl-C handler.
#[derive(Default)]
pub struct LiveState {
    pub stop: Arc<AtomicBool>,
    pub running: AtomicBool,
    inner: Mutex<LiveInner>,
}

#[derive(Default, Clone, serde::Serialize)]
pub struct LiveSnapshot {
    pub running: bool,
    /// Stop requested but the pipeline is still draining: audio captured but not
    /// yet transcribed (then digested) is still on its way into the session.
    pub stopping: bool,
    pub session_id: Option<String>,
    pub db_path: Option<String>,
    pub title: String,
    pub phase: String,
    pub position: f64,
    pub lag_secs: f64,
    pub level: f32,
    pub is_live: bool,
    pub error: Option<String>,
    pub rules: Option<String>,
}

#[derive(Default)]
struct LiveInner {
    snap: LiveSnapshot,
    mic: Option<Arc<MicStats>>,
}

impl LiveState {
    pub fn snapshot(&self) -> LiveSnapshot {
        let inner = self.inner.lock().unwrap();
        let mut s = inner.snap.clone();
        s.running = self.running.load(Ordering::Relaxed);
        s.stopping = self.stop.load(Ordering::Relaxed);
        if let Some(m) = &inner.mic {
            s.lag_secs = m.lag_secs();
            s.level = m.level();
        }
        s
    }

    fn update(&self, f: impl FnOnce(&mut LiveSnapshot)) {
        f(&mut self.inner.lock().unwrap().snap);
    }

    fn set_mic(&self, m: Arc<MicStats>) {
        self.inner.lock().unwrap().mic = Some(m);
    }

    pub fn set_error(&self, e: String) {
        self.update(|s| {
            s.error = Some(e);
            s.phase = "failed".into();
        });
    }

    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Everything after transcription: digests and relevance on the local LLM, plus the Claude
/// client for the steps a user asks for by name (`tl escalate`, `tl debrief`).
pub struct Analyzer {
    pub cfg: Config,
    pub llm: Option<LlamaClient>,
    pub rel: Option<RelevanceCtx>,
    pub profile: Option<Profile>,
    pub cloud: Option<CloudClient>,
    expected: Vec<String>,
    prime: Option<Prime>,
    /// The lesson's course: its preset feeds the digest prompt and collects the
    /// model's confident mistranscription corrections.
    pub course: Option<Course>,
}

impl Analyzer {
    /// `use_llm`: connect to llama-server (skipped if unreachable). A session run calls
    /// `model_servers::prepare_for_session` first, which starts a local server in the
    /// background; the client is kept while that start is in flight. `use_cloud`: allow
    /// cloud calls if credentials exist. `course`: the lesson's course preset, when the
    /// lesson belongs to one.
    pub fn new(
        cfg: &Config,
        use_llm: bool,
        use_cloud: bool,
        prime: Option<Prime>,
        course: Option<Course>,
    ) -> Result<Self> {
        let llm = if use_llm {
            let c = LlamaClient::new(&cfg.llm)?;
            if c.healthy() || crate::model_servers::llm_starting() {
                Some(c)
            } else if crate::model_servers::llm_boot_failed() {
                None
            } else {
                tracing::warn!(
                    "llama-server not reachable at {}; transcribing only (run `tl extract` later)",
                    cfg.llm.url
                );
                None
            }
        } else {
            None
        };
        let profile = Profile::load(cfg)?;
        if profile.is_none() && llm.is_some() {
            tracing::warn!(
                "no profile at {}: nothing will be matched to your interests. \
                 Run `tl profile interview` (or use the Profile tab in the web UI).",
                Profile::path(cfg).display()
            );
        }
        let rel = if llm.is_some() {
            RelevanceCtx::load(cfg)?
        } else {
            None
        };
        let cloud = if use_cloud {
            CloudClient::from_config(cfg)?
        } else {
            None
        };
        let expected = prime
            .as_ref()
            .map(|p| p.speakers.iter().map(|s| s.name.clone()).collect())
            .unwrap_or_default();
        Ok(Self {
            cfg: cfg.clone(),
            llm,
            rel,
            profile,
            cloud,
            expected,
            prime,
            course,
        })
    }

    /// A local-LLM analyzer for a stored lesson, with its priming and course preset (digests
    /// write confident mistranscription corrections back into the preset).
    pub fn for_session(cfg: &Config, store: &Store) -> Result<Self> {
        let meta = store.session()?;
        let prime: Option<Prime> = serde_json::from_value(meta.event_meta).ok();
        let course = meta
            .course
            .as_deref()
            .and_then(|slug| Course::load(cfg, slug).ok().flatten());
        Self::new(cfg, true, false, prime, course)
    }

    pub fn escalator(&self) -> Option<Escalator<'_>> {
        self.cloud
            .as_ref()
            .map(|c| Escalator::new(c, self.profile.as_ref(), self.rel.as_ref()))
    }

    /// Digest one span of windows: update the running summary — usually by appending the
    /// new material plus a few exact edits — and keep at most two claims and quotes. LLM
    /// failures leave the span's windows pending and are not fatal; storage errors are.
    pub fn digest(
        &self,
        store: &mut Store,
        span: &[WindowRow],
        stats: &mut ExtractStats,
    ) -> Result<()> {
        let Some(llm) = &self.llm else {
            return Ok(());
        };
        let (first, last) = (span.first().unwrap(), span.last().unwrap());
        let segments = store.segments_in_range(first.seg_first, last.seg_last)?;
        let speakers = store.speakers()?;
        // The course preset joins the prompt: its speakers to spell-check names against,
        // its vocabulary so the model can spot (and report) mistranscribed topic words.
        let mut expected = self.expected.clone();
        let vocabulary = match &self.course {
            Some(c) => {
                for s in &c.speakers {
                    if !expected.iter().any(|e| e.eq_ignore_ascii_case(&s.name)) {
                        expected.push(s.name.clone());
                    }
                }
                c.words()
            }
            None => Vec::new(),
        };
        let prev = store.latest_summary()?.unwrap_or_default();
        let rewrite =
            prev.trim().is_empty() || digest::word_count(&prev) > digest::SUMMARY_REWRITE_WORDS;
        match digest::run_digest(
            llm,
            &prev,
            &segments,
            &speakers,
            &expected,
            &vocabulary,
            rewrite,
        ) {
            Ok((d, applied, timings)) => {
                let built = items::build_digest(first, &segments, &applied.summary, &d);
                for p in &built.speakers {
                    let (name, confidence) =
                        match self.prime.as_ref().and_then(|pr| pr.match_speaker(&p.name)) {
                            Some(e) => (e.name.clone(), PRIMED_INTRO_CONFIDENCE),
                            None => (p.name.clone(), p.confidence),
                        };
                    if store.propose_speaker(p.slot, &name, confidence, p.source)? {
                        tracing::info!("speaker S{} = {name} ({})", p.slot, p.source);
                    }
                }
                let ids: Vec<i64> = span.iter().map(|w| w.id).collect();
                store.store_digest_result(
                    first.t_start,
                    last.t_end,
                    first.id,
                    &ids,
                    &applied.summary,
                    &built.items,
                )?;
                // The online half of the course loop: mistranscriptions the model is
                // confident about are saved to the preset, so future lessons in the
                // course transcribe them right.
                if let Some(mut course) = self.course.clone() {
                    let text = segments
                        .iter()
                        .map(|s| s.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                        .to_lowercase();
                    let mut n = 0;
                    for c in &d.corrections {
                        if course.record_correction(&c.heard, &c.intended, c.confidence, &text) {
                            n += 1;
                        }
                    }
                    if n > 0 {
                        match course.save(&self.cfg) {
                            Ok(()) => tracing::info!(
                                "course {}: {n} confirmed mistranscription(s) added to the preset",
                                course.slug
                            ),
                            Err(e) => tracing::warn!("course preset not saved: {e:#}"),
                        }
                    }
                }
                stats.add(&timings);
                tracing::info!(
                    "digest [{}–{}]: {} items, {} (+{} appends, {} edits, {} misses), \
                     {:.1} tok/s, prompt {} (cached {})",
                    fmt_ts(first.t_start),
                    fmt_ts(last.t_end),
                    built.items.len(),
                    if d.rewrite { "rewrite" } else { "update" },
                    d.appends.len(),
                    applied.edits_applied,
                    applied.edits_skipped,
                    timings.predicted_per_second,
                    timings.prompt_n,
                    timings.cache_n
                );
            }
            Err(e) => {
                tracing::error!("digest [{}–{}] failed: {e:#}", fmt_ts(first.t_start), fmt_ts(last.t_end));
                stats.failed += 1;
                return Ok(());
            }
        }
        self.after_extraction(store, first.id, stats);
        Ok(())
    }

    /// Relevance scoring (errors are logged, not fatal).
    pub fn after_extraction(&self, store: &Store, window_id: i64, stats: &mut ExtractStats) {
        if let (Some(rel), Some(llm)) = (&self.rel, &self.llm) {
            match rel.score_window(llm, store, window_id) {
                Ok(r) => {
                    stats.relevance_hits += r.hits;
                    if r.llm_scored > 0 {
                        tracing::info!("relevance: {} items scored, {} hits", r.llm_scored, r.hits);
                    }
                }
                Err(e) => tracing::warn!("relevance scoring failed: {e:#}"),
            }
        }
    }

    /// End of session: name a lone expected speaker. The reconciled final report is
    /// written later by `tl finalize`, once the user's manual notes are in.
    pub fn finish_session(&self, store: &Store) {
        if let Some(p) = &self.prime
            && p.speakers.len() == 1
            && let Err(e) = name_main_speaker(store, &p.speakers[0].name)
        {
            tracing::warn!("{e:#}");
        }
    }
}

/// A talk with one expected speaker: the slot with most of the talk time is them.
fn name_main_speaker(store: &Store, name: &str) -> Result<()> {
    let mut talk: std::collections::HashMap<usize, f64> = Default::default();
    let segs = store.segments()?;
    let total: f64 = segs.iter().map(|s| s.t_end - s.t_start).sum();
    for s in &segs {
        *talk.entry(s.slot).or_default() += s.t_end - s.t_start;
    }
    if let Some((slot, t)) = talk.into_iter().max_by(|a, b| a.1.total_cmp(&b.1))
        && t > 0.6 * total
        && store.propose_speaker(slot, name, 0.5, "priming")?
    {
        tracing::info!("speaker S{slot} = {name} (priming: main speaker)");
    }
    Ok(())
}

enum AsrMsg {
    Segment(Segment),
    Progress(f64),
}

struct SessionSpec {
    title: String,
    source_mode: &'static str,
    source_path: Option<String>,
    /// Manual notes given at start; stored on a newly created session only.
    notes: Option<String>,
    db: Option<PathBuf>,
    total_secs: Option<f64>,
    prime: Option<Prime>,
    /// Course slug: this lesson joins the course and reuses its shared preset.
    course: Option<String>,
    language: Option<String>,
    use_llm: bool,
    /// The lesson's Claude setting to save: `None` leaves it as it is, so a resume can't
    /// lose it.
    cloud_override: Option<bool>,
    echo: bool,
    /// Continue the session in `db` (which must exist) instead of creating a new one.
    resume: bool,
}

/// What the start options say about Claude; refusing wins if both were given.
fn cloud_choice(no_cloud: bool, allow_cloud: bool) -> Option<bool> {
    if no_cloud {
        Some(false)
    } else if allow_cloud {
        Some(true)
    } else {
        None
    }
}

pub fn process_file(cfg: &Config, opts: &ProcessOptions) -> Result<ProcessOutcome> {
    let title = opts.title.clone().unwrap_or_else(|| {
        opts.input
            .file_stem()
            .map_or("session".into(), |s| s.to_string_lossy().into_owned())
    });
    let total_secs = probe_duration(&opts.input).map(|d| opts.max_secs.map_or(d, |m| d.min(m)));
    let source = FileSource::open_range(&opts.input, opts.max_secs)?;
    run_session(
        cfg,
        SessionSpec {
            title,
            source_mode: "file",
            source_path: Some(opts.input.display().to_string()),
            notes: None,
            db: opts.db.clone(),
            total_secs,
            prime: opts.prime.clone(),
            course: opts.course.clone(),
            language: opts.language.clone(),
            use_llm: !opts.no_llm,
            cloud_override: cloud_choice(opts.no_cloud, opts.allow_cloud),
            echo: false,
            resume: false,
        },
        Box::new(source),
        None,
    )
}

/// Capture from the microphone until `live.stop` is set.
pub fn live_session(
    cfg: &Config,
    opts: &LiveOptions,
    live: Arc<LiveState>,
) -> Result<ProcessOutcome> {
    let title = opts
        .title
        .clone()
        .or_else(|| opts.prime.as_ref().map(|p| p.title.clone()))
        .unwrap_or_else(|| "live session".into());
    let db = match (&opts.resume, &opts.db) {
        (_, Some(db)) => db.clone(),
        (true, None) => anyhow::bail!("resuming needs a session database (`tl live --resume <id>`)"),
        (false, None) => default_db(cfg, &title),
    };
    let keep = opts
        .keep_audio
        .then(|| crate::audio::mic::retained_audio_path(&db));
    let mic = MicSource::open(&cfg.live, live.stop.clone(), keep.as_deref())?;
    live.set_mic(mic.stats());
    run_session(
        cfg,
        SessionSpec {
            title,
            source_mode: "mic",
            source_path: keep.map(|p| p.display().to_string()),
            notes: opts.notes.clone(),
            db: Some(db),
            total_secs: None,
            prime: opts.prime.clone(),
            course: opts.course.clone(),
            language: opts.language.clone(),
            use_llm: !opts.no_llm,
            cloud_override: cloud_choice(opts.no_cloud, opts.allow_cloud),
            echo: opts.echo,
            resume: opts.resume,
        },
        Box::new(mic),
        Some(live),
    )
}

fn default_db(cfg: &Config, title: &str) -> PathBuf {
    let now = chrono::Local::now();
    cfg.storage.sessions_dir.join(format!(
        "{}-{}.sqlite",
        now.format("%Y%m%d-%H%M%S"),
        slug(title)
    ))
}

/// Pick the transcription language: explicit, else config, `auto` → priming or course
/// hint, else language ID on the first seconds of audio.
fn resolve_language(
    cfg: &Config,
    spec: &SessionSpec,
    course: Option<&Course>,
    source: Box<dyn AudioSource>,
) -> Result<(String, Box<dyn AudioSource>)> {
    let wanted = spec
        .language
        .clone()
        .unwrap_or_else(|| cfg.asr.language.clone());
    if wanted != "auto" {
        return Ok((wanted, source));
    }
    let hint = spec
        .prime
        .as_ref()
        .and_then(|p| p.languages.first())
        .or_else(|| course.and_then(|c| c.languages.first()));
    if let Some(l) = hint {
        tracing::info!("language {l} (from priming)");
        return Ok((l.clone(), source));
    }
    tracing::info!("language ID on the first {:.0} s…", cfg.asr.lid_secs);
    let pre = PrefixedSource::read_ahead(source, cfg.asr.lid_secs)?;
    let lang = match asr::detect_language(cfg, pre.prefix()) {
        Ok(Some((l, share))) if share >= 0.5 => {
            tracing::info!("detected language {l} ({:.0}% of tags)", share * 100.0);
            l
        }
        Ok(other) => {
            tracing::warn!("language ID inconclusive ({other:?}); using English");
            "en".into()
        }
        Err(e) => {
            tracing::warn!("language ID failed ({e:#}); using English");
            "en".into()
        }
    };
    Ok((lang, Box::new(pre)))
}

fn run_session(
    cfg: &Config,
    mut spec: SessionSpec,
    source: Box<dyn AudioSource>,
    live: Option<Arc<LiveState>>,
) -> Result<ProcessOutcome> {
    let db_path = spec
        .db
        .clone()
        .unwrap_or_else(|| default_db(cfg, &spec.title));
    let session_id = db_path
        .file_stem()
        .map_or("session".into(), |s| s.to_string_lossy().into_owned());
    // Resuming: continue the stored session — its title, language, course and priming
    // win unless given explicitly, and new audio continues the existing transcript
    // timeline.
    let course_was_given = spec.course.is_some();
    let (resumed, time_offset) = if spec.resume {
        let store = Store::open(&db_path)?;
        let meta = store.session()?;
        if meta.source_mode != "mic" {
            anyhow::bail!("only live sessions can be resumed");
        }
        spec.title = meta.title;
        if spec.language.is_none() {
            spec.language = meta.language.clone();
        }
        if spec.prime.is_none() {
            spec.prime = serde_json::from_value(meta.event_meta).ok();
        }
        // The stored course wins: a resumed lesson stays in the course it belongs to.
        match (&spec.course, &meta.course) {
            (None, _) => spec.course = meta.course.clone(),
            (Some(given), Some(stored)) if given != stored => {
                tracing::warn!("resuming a lesson of course {stored}; the --course {given} is ignored");
                spec.course = meta.course.clone();
            }
            _ => {}
        }
        let end = store.transcript_end()?;
        (Some(store), end)
    } else {
        (None, 0.0)
    };
    // The lesson's course preset: shared vocabulary, speakers and language across the
    // course's lessons. A resumed lesson keeps the course it was started in.
    let course = match &spec.course {
        Some(slug) => match Course::load(cfg, slug)? {
            Some(c) => Some(c),
            None if course_was_given => anyhow::bail!(
                "no course {slug:?} in {} (open one with `tl prime --course {slug}`)",
                cfg.storage.courses_dir.display()
            ),
            None => {
                tracing::warn!("course {slug}'s preset file is gone; continuing without it");
                None
            }
        },
        None => None,
    };
    let fresh = resumed.is_none();
    let store = match resumed {
        Some(s) => s,
        None => Store::create(
            &db_path,
            &SessionMeta {
                id: session_id.clone(),
                title: spec.title.clone(),
                source_mode: spec.source_mode.into(),
                source_path: spec.source_path.clone(),
                started_at: chrono::Local::now().to_rfc3339(),
                duration_secs: spec.total_secs,
                language: None,
                asr_model: None,
                diar_model: Some(model_label(&cfg.models.diar_onnx)),
                llm_model: None,
                course: spec.course.clone(),
                kept_unassigned: false,
                event_meta: spec
                    .prime
                    .as_ref()
                    .map(serde_json::to_value)
                    .transpose()?
                    .unwrap_or_default(),
            },
        )?,
    };
    if spec.cloud_override.is_some() {
        store.set_cloud_override(spec.cloud_override)?;
    }
    // The local LLM starts only when Claude can't do the work. The worker asks again at
    // every digest, so a network lost mid-lecture is caught there.
    let local_now = spec.use_llm
        && match cloud::route(cfg, &store)? {
            Route::Claude => {
                tracing::info!("Claude can be used: the local LLM stays off");
                false
            }
            Route::Local(why) => {
                tracing::info!("using the local LLM: {why}");
                if let Some(l) = &live {
                    l.update(|s| s.phase = "starting models".into());
                }
                crate::model_servers::prepare_for_session();
                true
            }
        };
    // Claude is never called from here: only when the user asks.
    let analyzer = Arc::new(Analyzer::new(
        cfg,
        local_now,
        false,
        spec.prime.clone(),
        course.clone(),
    )?);
    if let Some(c) = &analyzer.llm {
        store.set_llm_model(&c.served_model().unwrap_or_else(|| cfg.llm.model.clone()))?;
    }
    // Notes given at the start of the session land in the manual notes the final
    // pass reconciles with the transcript (a resumed session keeps its own).
    if fresh
        && let Some(notes) = &spec.notes
        && !notes.trim().is_empty()
    {
        store.set_manual_notes(notes)?;
    }
    // One recording row per capture run: the wall-clock times it was recorded and the
    // transcript range its audio covers (a resume starts at `time_offset`).
    let recording_id = store.start_recording(time_offset, &now_rfc3339())?;
    tracing::info!("session {session_id} → {}", db_path.display());
    if let Some(l) = &live {
        l.update(|s| {
            s.session_id = Some(session_id.clone());
            s.db_path = Some(db_path.display().to_string());
            s.title = spec.title.clone();
            s.is_live = spec.source_mode == "mic";
            s.phase = "loading models".into();
            s.rules = spec.prime.as_ref().map(|p| p.rules_text());
            s.error = None;
        });
    }

    if time_offset > 0.0 {
        tracing::info!(
            "resuming at {} (new audio continues the transcript)",
            fmt_ts(time_offset)
        );
    }
    let (language, mut source) = resolve_language(cfg, &spec, course.as_ref(), source)?;
    tracing::info!("loading ASR + diarization models ({language})…");
    let mut engine = asr::load_engine(cfg, &language)?;
    store.set_asr(
        &language,
        &engine.label(),
        &model_label(&cfg.models.diar_onnx),
    )?;
    let mut segmenter = SegmentBuilder::new(cfg.segment.clone());
    // The lesson's vocabulary → post-ASR correction: the course preset's words first
    // (accumulated across the course's lessons), then this event's primed words.
    // None when neither has words for this language's model.
    let mut bias_words: Vec<String> = course.as_ref().map(|c| c.words()).unwrap_or_default();
    if let Some(p) = &spec.prime {
        for w in &p.vocabulary {
            if !bias_words.iter().any(|b| b.eq_ignore_ascii_case(w)) {
                bias_words.push(w.clone());
            }
        }
    }
    let mut bias = VocabBias::build(cfg, &language, &bias_words);
    if let Some(l) = &live {
        l.update(|s| s.phase = "transcribing".into());
    }

    let (seg_tx, seg_rx) = unbounded::<AsrMsg>();
    let started = Instant::now();
    let asr_handle = thread::Builder::new().name("asr".into()).spawn(move || {
        let tx = seg_tx;
        asr::transcribe_source(
            source.as_mut(),
            engine.as_mut(),
            &mut segmenter,
            |seg| {
                tx.send(AsrMsg::Segment(seg))
                    .map_err(|_| anyhow!("pipeline closed"))
            },
            |pos| {
                let _ = tx.send(AsrMsg::Progress(pos));
            },
        )
    })?;

    let (win_tx, win_rx) = unbounded::<i64>();
    let llm_handle = if spec.use_llm {
        let db = db_path.clone();
        let a = analyzer.clone();
        Some(
            thread::Builder::new()
                .name("llm".into())
                .spawn(move || llm_worker(&db, &a, win_rx))?,
        )
    } else {
        None
    };

    // Main thread: persist segments and cut windows.
    let mut windows = WindowBuilder::new(cfg.window.clone());
    let (mut n_segments, mut n_windows) = (0usize, 0usize);
    let mut audio_secs = 0.0f64;
    let mut next_log = 30.0;
    let mut lag_warned = false;
    let emit_window = |w: ClosedWindow| -> Result<()> {
        let id = store.insert_window(w.t_start, w.t_end, w.seg_first, w.seg_last)?;
        // If the LLM worker is disabled the window simply stays pending.
        let _ = win_tx.send(id);
        Ok(())
    };
    for msg in seg_rx {
        match msg {
            AsrMsg::Segment(mut seg) => {
                // A resumed session continues the stored transcript timeline: the ASR
                // engine's own word times restart at 0, so shift them past its end.
                seg.t_start += time_offset;
                seg.t_end += time_offset;
                if let Some(b) = bias.as_mut() {
                    b.apply(&mut seg);
                }
                let id = store.insert_segment(&seg)?;
                n_segments += 1;
                if spec.echo {
                    println!("[{}] S{}: {}", fmt_ts(seg.t_start), seg.slot, seg.text);
                } else {
                    tracing::debug!("[{}] S{}: {}", fmt_ts(seg.t_start), seg.slot, seg.text);
                }
                let ws = WindowSeg {
                    id,
                    slot: seg.slot,
                    t_start: seg.t_start,
                    t_end: seg.t_end,
                };
                if let Some(w) = windows.push(ws) {
                    emit_window(w)?;
                    n_windows += 1;
                }
            }
            AsrMsg::Progress(pos) => {
                let pos = pos + time_offset;
                audio_secs = pos;
                if let Some(l) = &live {
                    l.update(|s| s.position = pos);
                    let lag = l.snapshot().lag_secs;
                    if lag > cfg.live.max_lag_secs && !lag_warned {
                        tracing::warn!("ASR is {lag:.1} s behind the microphone");
                        lag_warned = true;
                    } else if lag < cfg.live.max_lag_secs / 2.0 {
                        lag_warned = false;
                    }
                }
                if pos >= next_log {
                    next_log += if spec.source_mode == "mic" {
                        60.0
                    } else {
                        30.0
                    };
                    let wall = started.elapsed().as_secs_f64();
                    let pace = match &live {
                        Some(l) if spec.source_mode == "mic" => {
                            format!("{:.1} s behind", l.snapshot().lag_secs)
                        }
                        _ => format!("RTF {:.2}", wall / pos),
                    };
                    tracing::info!(
                        "{} / {}  {pace}  segments {n_segments}  windows {n_windows}",
                        fmt_ts(pos),
                        spec.total_secs.map_or("live".into(), fmt_ts),
                    );
                }
            }
        }
    }
    let asr_result = asr_handle
        .join()
        .map_err(|_| anyhow!("ASR thread panicked"))?;
    let asr_wall_secs = started.elapsed().as_secs_f64();
    store.finish_recording(recording_id, &now_rfc3339(), audio_secs)?;
    if let Some(w) = windows.flush() {
        emit_window(w)?;
        n_windows += 1;
    }
    drop(win_tx);
    if let Err(e) = &asr_result
        && let Some(l) = &live
    {
        l.update(|s| s.error = Some(format!("{e:#}")));
    }
    asr_result.context("transcription failed")?;
    store.set_duration(audio_secs)?;
    tracing::info!(
        "transcribed {} in {:.1}s (RTF {:.2}); {n_segments} segments, {n_windows} windows",
        fmt_ts(audio_secs),
        asr_wall_secs,
        asr_wall_secs / audio_secs.max(1e-9)
    );
    // Keep score of which preset words the session actually used, under the course slug
    // (or the prime's topic tag), so future primes for the same topic can favour them.
    let tally_tag = spec
        .course
        .clone()
        .or_else(|| spec.prime.as_ref().map(|p| p.topic_tag.clone()))
        .filter(|t| !t.is_empty());
    if let Some(b) = bias
        && let Some(tag) = tally_tag
    {
        let distinct = b.used().len();
        tracing::info!(
            "vocabulary: {} corrections, {distinct} of the preset words occurred",
            b.corrections()
        );
        let mut tally = VocabTally::load(cfg);
        if let Err(e) = tally.record(cfg, &tag, b.used()) {
            tracing::warn!("vocabulary tally not written: {e:#}");
        }
    }

    if let Some(l) = &live {
        l.update(|s| s.phase = "finishing extraction".into());
    }
    let llm = match llm_handle {
        Some(h) => {
            if n_windows > 0 {
                tracing::debug!("waiting for the LLM worker to finish…");
            }
            h.join().map_err(|_| anyhow!("LLM thread panicked"))??
        }
        None => ExtractStats::default(),
    };
    analyzer.finish_session(&store);

    let report_path = db_path.with_extension("md");
    std::fs::write(&report_path, report::render(&store)?)?;
    // Finalize can run while the tail is still being digested. It stops the servers
    // it owns, and a digest still in flight may start them again; once that work has
    // finished, stop them if the final report is already stored.
    if store.final_report()?.is_some() {
        if let Err(e) = crate::model_servers::stop_if_autostarted() {
            tracing::warn!("model servers stayed up after finalize: {e:#}");
        }
    }
    if let Some(l) = &live {
        l.update(|s| s.phase = "done".into());
    }
    Ok(ProcessOutcome {
        db_path,
        report_path,
        audio_secs,
        asr_wall_secs,
        segments: n_segments,
        windows: n_windows,
        language,
        llm,
    })
}

fn llm_worker(db: &Path, analyzer: &Analyzer, windows: Receiver<i64>) -> Result<ExtractStats> {
    let _running = WorkerRunning::begin(db);
    let mut store = Store::open(db)?;
    let mut stats = ExtractStats::default();
    let mut local = None;
    let mut tick_from: Option<f64> = None;
    for id in windows {
        let w = store.window(id)?;
        // Consumed by a manual digest from the UI while this span was open.
        if w.status == "done" {
            continue;
        }
        let from = *tick_from.get_or_insert(w.t_start);
        if w.t_end - from >= analyzer.cfg.digest.secs {
            digest_if_local(&mut store, analyzer, &mut local, false, &mut stats)?;
            tick_from = None;
        }
    }
    // The tail of the session is digested too, so the summary covers everything.
    digest_if_local(&mut store, analyzer, &mut local, true, &mut stats)?;
    Ok(stats)
}

/// One tick of the worker: while Claude can be used the windows stay pending; otherwise
/// the local LLM digests them, however many piled up. `local` keeps the analyzer built
/// for a session that started without one; a failed start is logged and tried again at
/// the next tick.
fn digest_if_local(
    store: &mut Store,
    analyzer: &Analyzer,
    local: &mut Option<Analyzer>,
    with_tail: bool,
    stats: &mut ExtractStats,
) -> Result<()> {
    let why = match cloud::route(&analyzer.cfg, store)? {
        Route::Claude => return Ok(()),
        Route::Local(why) => why,
    };
    if analyzer.llm.is_some() {
        return digest_pending(store, analyzer, with_tail, stats);
    }
    if local.is_none() {
        tracing::info!("starting the local LLM: {why}");
        *local = start_local(&analyzer.cfg, analyzer.prime.clone(), analyzer.course.clone());
        if let Some(c) = local.as_ref().and_then(|a| a.llm.as_ref()) {
            store.set_llm_model(&c.served_model().unwrap_or_else(|| analyzer.cfg.llm.model.clone()))?;
        }
    }
    match local.as_ref() {
        Some(a) => digest_pending(store, a, with_tail, stats),
        None => Ok(()),
    }
}

/// Start the local servers and connect to them; `None` (logged) when that fails.
fn start_local(cfg: &Config, prime: Option<Prime>, course: Option<Course>) -> Option<Analyzer> {
    if let Err(e) = crate::model_servers::ensure_for_work() {
        tracing::warn!("the local LLM could not be started: {e:#}");
        return None;
    }
    match Analyzer::new(cfg, true, false, prime, course) {
        Ok(a) if a.llm.is_some() => Some(a),
        Ok(_) => None,
        Err(e) => {
            tracing::warn!("the local LLM could not be used: {e:#}");
            None
        }
    }
}

/// Group windows into digest spans of at least `secs` of audio (the last span may be
/// shorter: it is the session's tail). Same boundary as the live `llm_worker`.
pub fn cut_spans(windows: Vec<WindowRow>, secs: f64) -> Vec<Vec<WindowRow>> {
    let mut spans = Vec::new();
    let mut span: Vec<WindowRow> = Vec::new();
    for w in windows {
        span.push(w);
        if span.last().unwrap().t_end - span.first().unwrap().t_start >= secs {
            spans.push(std::mem::take(&mut span));
        }
    }
    if !span.is_empty() {
        spans.push(span);
    }
    spans
}

/// Run digests over every window not yet consumed (resume / retry).
pub fn extract_pending(store: &mut Store, analyzer: &Analyzer) -> Result<ExtractStats> {
    let mut stats = ExtractStats::default();
    digest_pending(store, analyzer, true, &mut stats)?;
    Ok(stats)
}

/// Digest the windows not yet consumed. Without `with_tail`, a last span shorter than a
/// digest stays pending for the next tick, so a recording in progress keeps its ~10-minute
/// stretches.
fn digest_pending(
    store: &mut Store,
    analyzer: &Analyzer,
    with_tail: bool,
    stats: &mut ExtractStats,
) -> Result<()> {
    let secs = analyzer.cfg.digest.secs;
    let pending = store.unfinished_windows()?;
    let mut spans = cut_spans(pending, secs);
    if !with_tail
        && spans
            .last()
            .is_some_and(|s| s.last().unwrap().t_end - s.first().unwrap().t_start < secs)
    {
        spans.pop();
    }
    let n = spans.len();
    for (i, span) in spans.iter().enumerate() {
        let first = span.first().unwrap();
        let last = span.last().unwrap();
        tracing::info!(
            "digest {i}/{n} [{}–{}] ({} windows)",
            fmt_ts(first.t_start),
            fmt_ts(last.t_end),
            span.len()
        );
        analyzer.digest(store, span, stats)?;
    }
    Ok(())
}

/// Re-score every extracted window against the current profile (no escalation).
pub fn rescore(store: &Store, analyzer: &Analyzer) -> Result<(usize, usize)> {
    let (Some(rel), Some(llm)) = (&analyzer.rel, &analyzer.llm) else {
        anyhow::bail!(
            "relevance needs a profile ({}), the embedding server and llama-server",
            Profile::path(&analyzer.cfg).display()
        );
    };
    let (mut scored, mut hits) = (0, 0);
    for w in store.windows()?.iter().filter(|w| w.status == "done") {
        let r = rel.score_window(llm, store, w.id)?;
        scored += r.llm_scored;
        hits += r.hits;
    }
    Ok((scored, hits))
}

fn model_label(path: &Path) -> String {
    path.display().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn win(id: i64, t0: f64, t1: f64) -> WindowRow {
        WindowRow {
            id,
            t_start: t0,
            t_end: t1,
            seg_first: id,
            seg_last: id,
            summary_line: None,
            status: "pending".into(),
        }
    }

    #[test]
    fn spans_are_cut_at_the_digest_boundary() {
        // Windows of ~120 s; 10-minute digests take five of them.
        let ws: Vec<WindowRow> = (0..12)
            .map(|i| win(i, i as f64 * 120.0, (i + 1) as f64 * 120.0))
            .collect();
        let spans = cut_spans(ws, 600.0);
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0].len(), 5);
        assert_eq!(spans[1].len(), 5);
        assert_eq!(spans[2].len(), 2, "the tail is shorter, still digested");
        // Windows partition across spans.
        let ids: Vec<i64> = spans.iter().flatten().map(|w| w.id).collect();
        assert_eq!(ids, (0..12).collect::<Vec<_>>());
    }

    #[test]
    fn fewer_windows_than_one_digest_is_a_single_span() {
        let spans = cut_spans(vec![win(0, 0.0, 90.0)], 600.0);
        assert_eq!(spans.len(), 1);
        assert!(cut_spans(Vec::new(), 600.0).is_empty());
    }
}
