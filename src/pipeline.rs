//! Session orchestration, the same for files and the microphone.
//!
//! ```text
//!  ASR thread:  AudioSource → SpeechEngine → SegmentBuilder ──segments──┐
//!  main thread: store segments → WindowBuilder → store windows ──ids────┼─► LLM thread (Analyzer):
//!                                                                      │   extract → items
//!                                                                      │   → relevance (M2)
//!                                                                      │   → cloud escalation (M5)
//! ```
//! The LLM worker may fall behind; the ASR thread never waits for it. A live source is
//! paced by the microphone; a file runs as fast as the hardware allows.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use crossbeam_channel::{Receiver, unbounded};

use crate::asr::{self, Segment, SegmentBuilder};
use crate::audio::{AudioSource, FileSource, MicSource, MicStats, PrefixedSource, probe_duration};
use crate::cloud::CloudClient;
use crate::config::Config;
use crate::escalate::Escalator;
use crate::fmt_ts;
use crate::items;
use crate::llm::{LlamaClient, Timings, extract};
use crate::prime::Prime;
use crate::profile::Profile;
use crate::relevance::RelevanceCtx;
use crate::report;
use crate::store::{SessionMeta, Store, WindowRow};
use crate::text::slug;
use crate::window::{ClosedWindow, WindowBuilder, WindowSeg};

/// Confidence of a name from an introduction that matches an expected (primed) speaker.
const PRIMED_INTRO_CONFIDENCE: f64 = 0.75;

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
    /// Language override (`en`, `it`, `auto`, …); default from config / priming.
    pub language: Option<String>,
    /// Never call the cloud during this session.
    pub no_cloud: bool,
}

#[derive(Debug, Clone, Default)]
pub struct LiveOptions {
    pub title: Option<String>,
    pub db: Option<PathBuf>,
    pub prime: Option<Prime>,
    pub language: Option<String>,
    pub no_llm: bool,
    pub no_cloud: bool,
    /// Keep the captured audio as a WAV next to the database (off by default).
    pub keep_audio: bool,
    /// Print segments to stdout as they are transcribed.
    pub echo: bool,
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
    pub escalated: usize,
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

/// Everything after transcription: extraction, relevance and escalation per window.
pub struct Analyzer {
    pub cfg: Config,
    pub llm: Option<LlamaClient>,
    pub rel: Option<RelevanceCtx>,
    pub profile: Option<Profile>,
    pub cloud: Option<CloudClient>,
    expected: Vec<String>,
    prime: Option<Prime>,
}

impl Analyzer {
    /// `use_llm`: connect to llama-server (skipped if unreachable). `use_cloud`: allow
    /// cloud calls if credentials exist.
    pub fn new(cfg: &Config, use_llm: bool, use_cloud: bool, prime: Option<Prime>) -> Result<Self> {
        let llm = if use_llm {
            let c = LlamaClient::new(&cfg.llm)?;
            if c.healthy() {
                Some(c)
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
        if let Some(c) = &cloud {
            tracing::info!(
                "cloud escalation on ({}; budget ${:.2}/session{})",
                c.model(),
                cfg.cloud.session_budget_usd,
                if cfg.cloud.auto_escalate {
                    ", automatic"
                } else {
                    ", manual only"
                }
            );
        }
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
        })
    }

    pub fn escalator(&self) -> Option<Escalator<'_>> {
        self.cloud
            .as_ref()
            .map(|c| Escalator::new(c, self.profile.as_ref(), self.rel.as_ref()))
    }

    /// Extract one window, then score and escalate it. LLM failures mark the window
    /// `failed` and are not fatal; storage errors are.
    pub fn window(
        &self,
        store: &mut Store,
        window: &WindowRow,
        stats: &mut ExtractStats,
    ) -> Result<()> {
        let Some(llm) = &self.llm else {
            return Ok(());
        };
        let segments = store.segments_in_range(window.seg_first, window.seg_last)?;
        let speakers = store.speakers()?;
        match extract::extract_window(llm, &segments, &speakers, &self.expected) {
            Ok((ex, timings)) => {
                let built = items::build(window, &segments, &ex);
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
                store.store_window_result(window.id, &built.summary, &built.items)?;
                stats.add(&timings);
                tracing::info!(
                    "window [{}–{}]: {} items, {:.1} tok/s, prompt {} (cached {})",
                    fmt_ts(window.t_start),
                    fmt_ts(window.t_end),
                    built.items.len(),
                    timings.predicted_per_second,
                    timings.prompt_n,
                    timings.cache_n
                );
            }
            Err(e) => {
                tracing::error!("window {} extraction failed: {e:#}", window.id);
                store.set_window_status(window.id, "failed")?;
                stats.failed += 1;
                return Ok(());
            }
        }
        self.after_extraction(store, window.id, stats);
        Ok(())
    }

    /// Relevance scoring and automatic escalation (errors are logged, not fatal).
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
        if self.cfg.cloud.auto_escalate
            && self.rel.is_some()
            && let Some(esc) = self.escalator()
        {
            match esc.auto_window(
                store,
                window_id,
                self.cfg.profile.hit_score,
                self.cfg.cloud.max_auto_per_session,
            ) {
                Ok(n) => stats.escalated += n,
                Err(e) => tracing::warn!("escalation failed: {e:#}"),
            }
        }
    }

    /// End of session: name a lone expected speaker, write the cloud debrief.
    pub fn finish_session(&self, store: &Store) {
        if let Some(p) = &self.prime
            && p.speakers.len() == 1
            && let Err(e) = name_main_speaker(store, &p.speakers[0].name)
        {
            tracing::warn!("{e:#}");
        }
        if self.cfg.cloud.debrief
            && let Some(esc) = self.escalator()
            && store.items().map(|i| !i.is_empty()).unwrap_or(false)
        {
            tracing::info!("writing the end-of-session debrief…");
            if let Err(e) = esc.debrief(store) {
                tracing::warn!("debrief failed: {e:#}");
            }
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
    db: Option<PathBuf>,
    total_secs: Option<f64>,
    prime: Option<Prime>,
    language: Option<String>,
    use_llm: bool,
    use_cloud: bool,
    echo: bool,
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
            db: opts.db.clone(),
            total_secs,
            prime: opts.prime.clone(),
            language: opts.language.clone(),
            use_llm: !opts.no_llm,
            use_cloud: !opts.no_cloud,
            echo: false,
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
    let db = opts.db.clone().unwrap_or_else(|| default_db(cfg, &title));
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
            db: Some(db),
            total_secs: None,
            prime: opts.prime.clone(),
            language: opts.language.clone(),
            use_llm: !opts.no_llm,
            use_cloud: !opts.no_cloud,
            echo: opts.echo,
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

/// Pick the transcription language: explicit, else config, `auto` → priming hint, else
/// language ID on the first seconds of audio.
fn resolve_language(
    cfg: &Config,
    spec: &SessionSpec,
    source: Box<dyn AudioSource>,
) -> Result<(String, Box<dyn AudioSource>)> {
    let wanted = spec
        .language
        .clone()
        .unwrap_or_else(|| cfg.asr.language.clone());
    if wanted != "auto" {
        return Ok((wanted, source));
    }
    if let Some(l) = spec.prime.as_ref().and_then(|p| p.languages.first()) {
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
    spec: SessionSpec,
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
    let analyzer = Arc::new(Analyzer::new(
        cfg,
        spec.use_llm,
        spec.use_cloud,
        spec.prime.clone(),
    )?);
    let llm_model = analyzer
        .llm
        .as_ref()
        .map(|c| c.served_model().unwrap_or_else(|| cfg.llm.model.clone()));
    let store = Store::create(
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
            llm_model,
            event_meta: spec
                .prime
                .as_ref()
                .map(serde_json::to_value)
                .transpose()?
                .unwrap_or_default(),
        },
    )?;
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

    let (language, mut source) = resolve_language(cfg, &spec, source)?;
    tracing::info!("loading ASR + diarization models ({language})…");
    let mut engine = asr::load_engine(cfg, &language)?;
    store.set_asr(
        &language,
        &engine.label(),
        &model_label(&cfg.models.diar_onnx),
    )?;
    let mut segmenter = SegmentBuilder::new(cfg.segment.clone());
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
    let llm_handle = if analyzer.llm.is_some() {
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
            AsrMsg::Segment(seg) => {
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

    if let Some(l) = &live {
        l.update(|s| s.phase = "finishing extraction".into());
    }
    let llm = match llm_handle {
        Some(h) => {
            if n_windows > 0 {
                tracing::info!("waiting for LLM extraction to finish…");
            }
            h.join().map_err(|_| anyhow!("LLM thread panicked"))??
        }
        None => ExtractStats::default(),
    };
    analyzer.finish_session(&store);

    let report_path = db_path.with_extension("md");
    std::fs::write(&report_path, report::render(&store)?)?;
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
    let mut store = Store::open(db)?;
    let mut stats = ExtractStats::default();
    for id in windows {
        let window = store.window(id)?;
        analyzer.window(&mut store, &window, &mut stats)?;
    }
    Ok(stats)
}

/// Run extraction over every window not yet done (resume / retry).
pub fn extract_pending(store: &mut Store, analyzer: &Analyzer) -> Result<ExtractStats> {
    let mut stats = ExtractStats::default();
    let pending = store.unfinished_windows()?;
    let n = pending.len();
    for (i, w) in pending.iter().enumerate() {
        tracing::info!(
            "window {}/{n} [{}–{}]",
            i + 1,
            fmt_ts(w.t_start),
            fmt_ts(w.t_end)
        );
        analyzer.window(store, w, &mut stats)?;
    }
    Ok(stats)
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
