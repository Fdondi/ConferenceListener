use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

use parakeet_rs::sortformer::DiarizationConfig;
use talk_listener::bench::{self, diar::Profile as DiarProfile};
use talk_listener::cloud::CloudClient;
use talk_listener::config::{Config, Latency};
use talk_listener::course::{self, Course};
use talk_listener::finalize;
use talk_listener::llm::{JsonModel, LlamaClient};
use talk_listener::pipeline::{self, Analyzer, LiveOptions, LiveState, ProcessOptions};
use talk_listener::prime::{self, Prime, PrimeRequest};
use talk_listener::profile::{self, Corpus, Profile};
use talk_listener::store::Store;
use talk_listener::{fmt_ts, relevance, report, search, server, text};

#[derive(Parser)]
#[command(
    name = "tl",
    version,
    about = "Talk Listener: local speaker-attributed transcription and extraction"
)]
struct Cli {
    /// Config file (default: ./config.toml or ~/.config/talk-listener/config.toml if
    /// present, else built-in defaults).
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// ASR threads (overrides config).
    #[arg(long, global = true)]
    threads: Option<usize>,
    /// Diarizer speaker slots to track, 1–8 (overrides config).
    #[arg(long, global = true)]
    max_speakers: Option<usize>,
    /// ASR latency mode (overrides config).
    #[arg(long, global = true, value_enum)]
    latency: Option<Latency>,
    /// llama-server URL (overrides config).
    #[arg(long, global = true)]
    llm_url: Option<String>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Transcribe a recording, extract items per window and write a Markdown report.
    Process {
        input: PathBuf,
        #[arg(long)]
        title: Option<String>,
        /// Transcribe only (run `tl extract` later).
        #[arg(long)]
        no_llm: bool,
        /// Only process the first N seconds.
        #[arg(long)]
        max_secs: Option<f64>,
        /// Session database path (default: <sessions_dir>/<id>.sqlite).
        #[arg(long)]
        db: Option<PathBuf>,
        /// Priming file from `tl prime`, or a course slug (the preset file name
        /// shown by `tl courses`).
        #[arg(long)]
        prime: Option<PathBuf>,
        /// Course slug: this lesson joins the course and reuses its shared preset.
        #[arg(long)]
        course: Option<String>,
        /// Language: en, it, de, … or auto (default from config).
        #[arg(long)]
        lang: Option<String>,
        /// Mark this lesson offline: it never goes to Claude until you say otherwise.
        #[arg(long)]
        no_cloud: bool,
        /// Allow Claude for this lesson even if its course is offline.
        #[arg(long)]
        allow_cloud: bool,
    },
    /// Listen to the microphone, with the web UI. Ctrl-C stops and writes the report.
    Live {
        #[arg(long)]
        title: Option<String>,
        /// Priming file from `tl prime`, or a course slug (the preset file name
        /// shown by `tl courses`): seeds speaker names, language, recording rules
        /// shown before capture, and topic vocabulary for ASR correction.
        #[arg(long)]
        prime: Option<PathBuf>,
        /// Course slug: this lesson joins the course and reuses its shared preset.
        #[arg(long)]
        course: Option<String>,
        #[arg(long)]
        lang: Option<String>,
        /// Keep the captured audio as a WAV next to the session (off by default).
        #[arg(long)]
        keep_audio: bool,
        /// Mark this lesson offline: it never goes to Claude until you say otherwise.
        #[arg(long)]
        no_cloud: bool,
        /// Allow Claude for this lesson even if its course is offline.
        #[arg(long)]
        allow_cloud: bool,
        #[arg(long)]
        no_llm: bool,
        /// Terminal only: no web UI.
        #[arg(long)]
        no_ui: bool,
        /// Skip the recording-rules confirmation.
        #[arg(long)]
        yes: bool,
        #[arg(long)]
        db: Option<PathBuf>,
        /// Resume an interrupted session: its id (printed at Ctrl-C), a database
        /// path, or no argument to continue the last lecture.
        #[arg(long, num_args = 0..=1, default_missing_value = "")]
        resume: Option<String>,
    },
    /// Web UI only: prepare sessions, start live capture from the browser, browse results.
    Serve,
    /// List the sessions in <sessions_dir>, grouped by course: which lessons belong
    /// to which topic, and which ones `tl live --resume` can continue.
    Sessions,
    /// List the courses in <courses_dir>: the shared presets and their lessons.
    Courses,
    /// Edit one course's weekly schedule, active flag and offline flag.
    Course {
        /// Course slug.
        slug: String,
        /// Weekly time slots, e.g. "Mon 14:00-16:00, Wed 14:00-16:00" (empty clears).
        #[arg(long)]
        schedule: Option<String>,
        /// Mark the course active (auto-assigned and shown in the calendar).
        #[arg(long)]
        activate: bool,
        /// Mark the course inactive (not auto-assigned, hidden from the calendar).
        #[arg(long)]
        deactivate: bool,
        /// Mark the course offline: its lessons never go to Claude, unless one is
        /// explicitly allowed.
        #[arg(long)]
        offline: bool,
        /// Let the course's lessons go to Claude again.
        #[arg(long)]
        online: bool,
    },
    /// Run the local LLM on windows that are pending or failed, then rewrite the report.
    Extract { db: PathBuf },
    /// Finalize a session: paste your manual notes and write the final report (Claude
    /// when allowed and reachable, else the local LLM).
    Finalize {
        db: PathBuf,
        /// Your manual notes (default: read from stdin when the terminal is a TTY).
        #[arg(long)]
        notes: Option<String>,
        /// Read the manual notes from this file.
        #[arg(long)]
        notes_file: Option<PathBuf>,
        /// Never use Claude for the final pass.
        #[arg(long)]
        no_cloud: bool,
    },
    /// Ask about a session (Claude reads the whole transcript; the local LLM the parts
    /// that match). `tl finalize` folds the answers in.
    Ask {
        db: PathBuf,
        question: Vec<String>,
        /// Answer with the local LLM.
        #[arg(long)]
        no_cloud: bool,
    },
    /// Score a session's items against the current profile (after `tl profile add`).
    Relevance { db: PathBuf },
    /// Prepare a session from the event page(s): speakers, recording rules, shortlist.
    Prime {
        /// Event / session page; repeat for several.
        #[arg(long = "url")]
        urls: Vec<String>,
        /// Page with the recording rules or code of conduct.
        #[arg(long = "rules-url")]
        rules_urls: Vec<String>,
        #[arg(long)]
        title: Option<String>,
        /// Expected speaker, "Name" or "Name, Affiliation"; repeat for several.
        #[arg(long = "speaker")]
        speakers: Vec<String>,
        /// Session language(s), e.g. --lang it.
        #[arg(long = "lang")]
        languages: Vec<String>,
        /// Topic tag the vocabulary tally is kept under (default: the title's slug).
        #[arg(long)]
        tag: Option<String>,
        /// Open or extend this course's shared preset (vocabulary, speakers, language)
        /// with this preparation; the course's lessons reuse it.
        #[arg(long)]
        course: Option<String>,
        /// Read the pages with Claude instead of the local LLM (public page text only).
        #[arg(long)]
        cloud: bool,
        /// Draft "talk to X about Y" hooks with Claude (sends bios and your profile).
        #[arg(long)]
        hooks: bool,
        /// Output file (default: <priming.dir>/<title>.json).
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// The "me" profile: corpus documents and curated themes.
    Profile {
        #[command(subcommand)]
        cmd: ProfileCmd,
    },
    /// Takeaway (and hook) from Claude for one item.
    Escalate { db: PathBuf, item: i64 },
    /// End-of-session debrief from Claude, then rewrite the report.
    Debrief { db: PathBuf },
    /// What was sent to the cloud for a session, and what it cost.
    CloudLog {
        db: PathBuf,
        /// Print the full requests.
        #[arg(long)]
        full: bool,
    },
    /// Write the Markdown report for a session.
    Report {
        db: PathBuf,
        /// Output file (default: next to the database; `-` for stdout).
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Full-text search over a session (or `all` sessions): transcript and items.
    Search {
        /// Session database, or `all`.
        db: PathBuf,
        query: Vec<String>,
        #[arg(short, long, default_value_t = 20)]
        limit: usize,
    },
    /// Name a diarizer slot (manual mapping wins over automatic ones).
    Speaker {
        db: PathBuf,
        slot: usize,
        name: String,
    },
    /// M0 feasibility benchmarks.
    Bench {
        #[command(subcommand)]
        bench: BenchCmd,
    },
    /// Evaluation metrics.
    Eval {
        #[command(subcommand)]
        eval: EvalCmd,
    },
}

#[derive(Subcommand)]
enum ProfileCmd {
    /// Add documents (files or directories: md, txt, pdf, html, tex, …) to the corpus.
    Add { paths: Vec<PathBuf> },
    /// Remove documents (by path or directory prefix).
    Remove { path: PathBuf },
    /// List corpus documents and profile themes.
    List,
    /// Print the profile as the models see it.
    Show,
    /// Propose a profile from the corpus, show the diff, and save it if you accept.
    Distill {
        /// Distil with Claude (sends the corpus text) instead of the local LLM.
        #[arg(long)]
        cloud: bool,
        /// Save without asking.
        #[arg(long)]
        yes: bool,
    },
    /// Answer a few questions about yourself; each answer becomes a theme.
    Interview {
        /// Keep your exact wording (don't let the local LLM write fuller descriptions).
        #[arg(long)]
        no_llm: bool,
        /// Save without asking.
        #[arg(long)]
        yes: bool,
    },
    /// Write a starter profile.toml to edit by hand.
    Init {
        #[arg(long)]
        force: bool,
    },
}

#[derive(Subcommand)]
enum BenchCmd {
    /// Real-time factor of multitalker ASR + diarization.
    Rtf {
        input: PathBuf,
        #[arg(long)]
        max_secs: Option<f64>,
    },
    /// Standalone diarization speed and DER against a reference RTTM.
    Diar {
        input: PathBuf,
        /// Reference RTTM.
        #[arg(long = "ref")]
        reference: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "offline")]
        profile: DiarProfile,
        #[arg(long, default_value_t = 0.25)]
        collar: f64,
        #[arg(long)]
        max_secs: Option<f64>,
        /// Hypothesis RTTM output (default: <input>.hyp.rttm).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Speech-start probability threshold.
        #[arg(long, default_value_t = 0.5)]
        onset: f32,
        /// Speech-end probability threshold.
        #[arg(long, default_value_t = 0.5)]
        offset: f32,
        /// Seconds added before and after each segment.
        #[arg(long, default_value_t = 0.0)]
        pad: f32,
        /// Drop segments shorter than this (seconds).
        #[arg(long, default_value_t = 0.0)]
        min_on: f32,
        /// Fill gaps within a speaker shorter than this (seconds).
        #[arg(long, default_value_t = 0.0)]
        min_off: f32,
        /// Median filter width in 10 ms frames (1 = off).
        #[arg(long, default_value_t = 1)]
        median: usize,
    },
    /// Language ID on the first seconds of a recording.
    Lid {
        input: PathBuf,
        #[arg(long, default_value_t = 20.0)]
        secs: f64,
    },
    /// ASR speed with and without the local LLM running (M0 exit criterion).
    Contention {
        input: PathBuf,
        #[arg(long, default_value_t = 300.0)]
        max_secs: f64,
        /// LLM requests in the LLM-only phase.
        #[arg(long, default_value_t = 4)]
        llm_requests: usize,
    },
}

#[derive(Subcommand)]
enum EvalCmd {
    /// Precision@k of the "for me" ranking against your labels (from the UI).
    Relevance {
        db: PathBuf,
        #[arg(short, default_value_t = 10)]
        k: usize,
    },
    /// Word error rate between a reference and a hypothesis text file.
    Wer {
        #[arg(long = "ref")]
        reference: PathBuf,
        #[arg(long)]
        hyp: PathBuf,
    },
}

fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--model-server-watchdog") {
        return talk_listener::model_servers::watchdog();
    }
    // Load the global .env, then ./.env (both if present) before anything reads the
    // environment (RUST_LOG, ANTHROPIC_API_KEY, …). Never overrides existing vars, so
    // the working directory's .env wins over the global one.
    let _ = dotenvy::from_filename(talk_listener::paths::config_root().join(".env"));
    let _ = dotenvy::dotenv();

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,ort=warn")),
        )
        .with_target(false)
        .init();
    let cli = Cli::parse();
    let mut cfg = Config::load(cli.config.as_deref())?;
    if let Some(t) = cli.threads {
        cfg.asr.threads = t;
    }
    if let Some(m) = cli.max_speakers {
        cfg.asr.max_speakers = m;
    }
    if let Some(l) = cli.latency {
        cfg.asr.latency = l;
    }
    if let Some(u) = cli.llm_url {
        cfg.llm.url = u;
    }
    cfg.ensure_data_dirs()?;
    talk_listener::model_servers::install(&cfg);

    match cli.cmd {
        Cmd::Process {
            input,
            title,
            no_llm,
            max_secs,
            db,
            prime,
            course,
            lang,
            no_cloud,
            allow_cloud,
        } => {
            let prime = resolve_prime(&cfg, prime.as_deref())?;
            // A prime that belongs to a course (`tl prime --course`, or `--prime
            // <slug>`) makes the lesson join that course unless --course says otherwise.
            let course = course.or_else(|| prime.as_ref().and_then(|p| p.course.clone()));
            let out = pipeline::process_file(
                &cfg,
                &ProcessOptions {
                    input,
                    title,
                    no_llm,
                    max_secs,
                    db,
                    prime,
                    course,
                    language: lang,
                    no_cloud,
                    allow_cloud,
                },
            )?;
            print_outcome(&out);
        }
        Cmd::Live {
            title,
            prime,
            course,
            lang,
            keep_audio,
            no_cloud,
            allow_cloud,
            no_llm,
            no_ui,
            yes,
            db,
            resume,
        } => {
            let prime = resolve_prime(&cfg, prime.as_deref())?;
            // A prime that belongs to a course (`tl prime --course`, or `--prime
            // <slug>`) makes the lesson join that course unless --course says otherwise.
            let mut course = course.or_else(|| prime.as_ref().and_then(|p| p.course.clone()));
            let mut prime = prime;
            // No course or prime given: auto-assign the course scheduled now (or
            // starting within AUTO_ASSIGN_SOON_MINUTES), so a regular weekly
            // lesson needs no flags at all.
            if course.is_none() && prime.is_none()
                && let Some((c, in_progress, slot)) =
                    course::course_for_now(&cfg, &chrono::Local::now())
            {
                println!(
                    "course    {} (auto-assigned: {} {})",
                    c.slug,
                    if in_progress { "in progress" } else { "starting soon" },
                    slot
                );
                course = Some(c.slug.clone());
                prime = Some(c.prime_for_lesson(title.clone(), &[]));
            }
            if let Some(p) = &prime {
                println!("{}\n", p.rules_text());
                if p.rules.recording != "allowed" && !yes && !confirm("Start listening?")? {
                    return Ok(());
                }
            }
            if db.is_some() && resume.is_some() {
                bail!("--db and --resume are mutually exclusive");
            }
            let db = match resume.as_deref() {
                Some("") => Some(latest_session_db(&cfg)?),
                Some(r) => Some(resolve_session_db(&cfg, r)?),
                None => db,
            };
            let live = Arc::new(LiveState::default());
            ctrlc::set_handler({
                let live = live.clone();
                move || {
                    // With a session running, Ctrl-C stops it (the pipeline drains and
                    // saves). Once it has ended, Ctrl-C quits — the server stays up
                    // after Stop so the UI's finalize pass can still reach it.
                    if live.running.load(std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("\nstopping… (finishing transcription and extraction)");
                        let snap = live.snapshot();
                        if let Some(id) = snap.session_id {
                            print_resume(&id);
                        }
                        live.stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        std::process::exit(0);
                    }
                }
            })?;
            let opts = LiveOptions {
                title,
                notes: None,
                db,
                prime,
                course,
                language: lang,
                no_llm,
                no_cloud,
                allow_cloud,
                keep_audio,
                echo: no_ui,
                resume: resume.is_some(),
            };
            if no_ui {
                live.running
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                let out = pipeline::live_session(&cfg, &opts, live)?;
                print_outcome(&out);
            } else {
                let app = server::App::new(&cfg, live);
                let url = server::spawn(app.clone())?;
                println!("web UI: {url}   (Ctrl-C to stop)");
                server::start_live(&app, opts)?;
                server::join_live(&app);
                if let Some(e) = app.live.snapshot().error {
                    bail!(e);
                }
                let snap = app.live.snapshot();
                if let Some(db) = snap.db_path {
                    println!("database  {db}");
                    println!(
                        "report    {}",
                        Path::new(&db).with_extension("md").display()
                    );
                }
                // The session is saved but the process must not exit yet: the web
                // UI's After tab finalizes it over this still-running server. Ctrl-C
                // (no session running) quits, and the UI can start another session.
                println!("web UI still up: {url}   (Ctrl-C to quit)");
                loop {
                    std::thread::park();
                }
            }
        }
        Cmd::Serve => {
            let live = Arc::new(LiveState::default());
            let stop = live.stop.clone();
            let running = live.clone();
            ctrlc::set_handler(move || {
                if running.running.load(std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("\nstopping the live session… (Ctrl-C again to quit)");
                    let snap = running.snapshot();
                    if let Some(id) = snap.session_id {
                        print_resume(&id);
                    }
                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                } else {
                    std::process::exit(0);
                }
            })?;
            let app = server::App::new(&cfg, live);
            let url = server::spawn(app)?;
            println!("web UI: {url}   (Ctrl-C to quit)");
            loop {
                std::thread::park();
            }
        }
        Cmd::Sessions => {
            let groups = search::list_courses(&cfg);
            if groups.iter().all(|g| g.lessons.is_empty()) {
                println!("no sessions in {}", cfg.storage.sessions_dir.display());
                return Ok(());
            }
            let last = groups
                .iter()
                .flat_map(|g| g.lessons.iter())
                .find(|s| s.source_mode == "mic")
                .map(|s| s.id.clone());
            for g in &groups {
                match &g.course {
                    Some(c) => println!(
                        "\n{}  ·  course {}  ({} lessons, {} preset words)",
                        c.title, c.slug, g.lessons.len(), c.vocabulary
                    ),
                    None => println!("\nnot in a course"),
                }
                for s in &g.lessons {
                    let started = s.started_at.get(..16).map_or_else(
                        || s.started_at.clone(),
                        |x| x.replace('T', " "),
                    );
                    let duration = s
                        .duration_secs
                        .map(fmt_ts)
                        .unwrap_or_else(|| "—".into());
                    println!(
                        "  {:<40}  {}  {:>8}  {:>4} segs  {:>2} runs  {:<4}  {}",
                        s.id,
                        started,
                        duration,
                        s.segments,
                        s.recordings,
                        s.source_mode,
                        if last.as_deref() == Some(s.id.as_str()) {
                            "← tl live --resume"
                        } else {
                            ""
                        }
                    );
                }
            }
            println!(
                "\nresume    tl live --resume <id>   (no id: the live session marked above)"
            );
        }
        Cmd::Courses => {
            let files = Course::list(&cfg);
            if files.is_empty() {
                println!(
                    "no courses in {} (open one with `tl prime --course <slug>`)",
                    cfg.storage.courses_dir.display()
                );
                return Ok(());
            }
            let groups = search::list_courses(&cfg);
            for c in &files {
                let lessons = groups
                    .iter()
                    .find(|g| g.course.as_ref().is_some_and(|x| x.slug == c.slug))
                    .map_or(0, |g| g.lessons.len());
                let primed = c.vocabulary.iter().filter(|w| w.source == "primed").count();
                let online = c.vocabulary.len() - primed;
                println!(
                    "{}  ·  {}{}",
                    c.slug,
                    c.title,
                    if c.active { "" } else { "   (inactive)" }
                );
                println!(
                    "  {} lessons   {} preset words ({primed} primed, {online} confirmed online)   {} speakers   languages: {}",
                    lessons,
                    c.vocabulary.len(),
                    c.speakers.len(),
                    if c.languages.is_empty() {
                        "—".into()
                    } else {
                        c.languages.join(", ")
                    }
                );
                println!("  schedule  {}", c.schedule_text());
                println!("  preset    {}", Course::path(&cfg, &c.slug).display());
            }
            println!("\nlessons   tl sessions   (grouped by course)");
            println!("edit      tl course <slug> --schedule \"Mon 14:00-16:00, Wed 14:00-16:00\"  --activate/--deactivate");
        }
        Cmd::Course {
            slug,
            schedule,
            activate,
            deactivate,
            offline,
            online,
        } => {
            if activate && deactivate {
                bail!("--activate and --deactivate are mutually exclusive");
            }
            if offline && online {
                bail!("--offline and --online are mutually exclusive");
            }
            let mut c = Course::load(&cfg, &slug)?
                .with_context(|| format!("no course {slug:?} in {}", cfg.storage.courses_dir.display()))?;
            if let Some(text) = &schedule {
                c.set_schedule(&cfg, text)?;
                println!("schedule  {}", c.schedule_text());
            }
            if activate {
                c.set_active(&cfg, true)?;
                println!("active    yes");
            }
            if deactivate {
                c.set_active(&cfg, false)?;
                println!("active    no (not auto-assigned, hidden from the calendar)");
            }
            if offline {
                c.set_offline(&cfg, true)?;
                println!("offline   yes (its lessons never go to Claude, unless one is allowed)");
            }
            if online {
                c.set_offline(&cfg, false)?;
                println!("offline   no");
            }
            if schedule.is_none() && !activate && !deactivate && !offline && !online {
                println!(
                    "{}  ·  {}  {}{}",
                    c.slug,
                    c.title,
                    if c.active { "active" } else { "inactive" },
                    if c.offline { ", offline" } else { "" }
                );
                println!("  schedule  {}", c.schedule_text());
            }
        }
        Cmd::Extract { db } => {
            talk_listener::model_servers::ensure_for_work()?;
            let mut store = Store::open(&db)?;
            let analyzer = Analyzer::for_session(&cfg, &store)?;
            let Some(llm) = &analyzer.llm else {
                bail!("llama-server not reachable at {}", cfg.llm.url);
            };
            if let Some(m) = llm.served_model() {
                store.set_llm_model(&m)?;
            }
            let stats = pipeline::extract_pending(&mut store, &analyzer)?;
            println!(
                "{} digests written, {} failed, {:.1} tok/s",
                stats.done,
                stats.failed,
                stats.tokens_per_sec()
            );
            write_report(&db, &store)?;
        }
        Cmd::Finalize {
            db,
            notes,
            notes_file,
            no_cloud,
        } => {
            let notes = match (notes, notes_file) {
                (Some(n), _) => Some(n),
                (None, Some(f)) => Some(std::fs::read_to_string(&f)?),
                (None, None) => {
                    if std::io::stdin().is_terminal() {
                        println!(
                            "Paste your manual notes (from memory; accuracy optional), finish with Ctrl-D:"
                        );
                    }
                    let mut buf = String::new();
                    std::io::stdin().read_to_string(&mut buf)?;
                    Some(buf).filter(|b| !b.trim().is_empty())
                }
            };
            let f = finalize::finalize(&cfg, &db, notes.as_deref(), !no_cloud)?;
            // The cloud pass writes the organized talk (too long for the terminal);
            // show a short preview. The local fallback writes a summary.
            if let Some(o) = f["organized"].as_str() {
                let preview: String = o.chars().take(300).collect();
                let ellipsis = if o.len() > 300 { "…" } else { "" };
                println!("\n{preview}{ellipsis}\n");
            } else {
                println!("\n{}\n", f["summary"].as_str().unwrap_or(""));
            }
            if let Some(w) = f["warning"].as_str() {
                println!("warning: {w}");
            }
            println!(
                "final report written by {}: {}",
                f["written_by"].as_str().unwrap_or("?"),
                db.with_extension("md").display()
            );
        }
        Cmd::Ask {
            db,
            question,
            no_cloud,
        } => {
            let a = talk_listener::ask::ask(&cfg, &db, &question.join(" "), None, None, !no_cloud)?;
            if let Some(w) = a["warning"].as_str() {
                println!("warning: {w}");
            }
            println!("{}\n\n— {}", a["answer"].as_str().unwrap_or(""), a["model"].as_str().unwrap_or("?"));
        }
        Cmd::Relevance { db } => {
            talk_listener::model_servers::ensure_for_work()?;
            let store = Store::open(&db)?;
            let analyzer = Analyzer::new(&cfg, true, false, None, None)?;
            let (scored, hits) = pipeline::rescore(&store, &analyzer)?;
            println!(
                "{scored} items scored by the LLM, {hits} hits (for me ≥ {})",
                cfg.profile.hit_score
            );
            write_report(&db, &store)?;
        }
        Cmd::Prime {
            urls,
            rules_urls,
            title,
            speakers,
            languages,
            tag,
            course,
            cloud,
            hooks,
            out,
        } => {
            // An offline course stays off Claude here too.
            let offline = match &course {
                Some(slug) => Course::load(&cfg, slug)?.is_some_and(|c| c.offline),
                None => false,
            };
            if offline && (cloud || hooks) {
                println!("course is offline: reading with the local LLM, no Claude hooks");
            }
            let hooks = hooks && !offline;
            let req = PrimeRequest {
                title,
                urls,
                rules_urls,
                speakers,
                languages,
                tag,
                course: course.clone(),
                cloud_hooks: hooks,
            };
            let use_cloud = !offline && (cloud || cfg.priming.use_cloud);
            let model: Box<dyn JsonModel> = if use_cloud {
                Box::new(CloudClient::require(&cfg)?)
            } else {
                if !req.urls.is_empty() {
                    talk_listener::model_servers::ensure_llm()?;
                }
                let c = LlamaClient::new(&cfg.llm)?;
                if !c.healthy() && !req.urls.is_empty() {
                    bail!(
                        "llama-server not reachable at {} (scripts/start-servers.sh)",
                        cfg.llm.url
                    );
                }
                Box::new(c)
            };
            let mut p = prime::prime(&cfg, model.as_ref(), &req)?;
            match Profile::load(&cfg)? {
                Some(profile) => {
                    let cloud = if hooks {
                        Some(CloudClient::require(&cfg)?)
                    } else {
                        None
                    };
                    if let Err(e) = prime::shortlist(&cfg, &mut p, &profile, cloud.as_ref()) {
                        tracing::warn!("shortlist skipped: {e:#}");
                    }
                }
                None => tracing::info!("no profile yet: skipping the speaker shortlist"),
            }
            // Open or extend the course's shared preset; the prime file records it, so
            // lessons started with this prime join the course.
            if let Some(slug) = &course {
                let c = Course::open_for_prime(&cfg, slug, &p)?;
                p.course = Some(slug.clone());
                println!(
                    "\ncourse    {} ({} words in the shared preset)",
                    c.title,
                    c.vocabulary.len()
                );
                println!("preset    {}", Course::path(&cfg, slug).display());
            }
            let path = out.unwrap_or_else(|| p.default_path(&cfg));
            p.save(&path)?;
            print_prime(&p);
            println!("\nsaved     {}", path.display());
        }
        Cmd::Profile { cmd } => profile_cmd(&cfg, cmd)?,
        Cmd::Escalate { db, item } => {
            let store = Store::open(&db)?;
            let analyzer = Analyzer::new(&cfg, false, true, None, None)?;
            let esc = analyzer
                .escalator()
                .context("no Anthropic credentials (ANTHROPIC_API_KEY)")?;
            for id in esc.escalate_item(&store, item, "you asked for it")? {
                let it = store.item(id)?;
                println!("{}: {}", it.kind, it.text);
                if let Some(o) = it.rel_str("opener") {
                    println!("  opener: {o}");
                }
            }
            write_report(&db, &store)?;
        }
        Cmd::Debrief { db } => {
            let store = Store::open(&db)?;
            let analyzer = Analyzer::new(&cfg, false, true, None, None)?;
            let esc = analyzer
                .escalator()
                .context("no Anthropic credentials (ANTHROPIC_API_KEY)")?;
            let d = esc.debrief(&store)?;
            println!("{}", d["summary"].as_str().unwrap_or(""));
            write_report(&db, &store)?;
        }
        Cmd::CloudLog { db, full } => {
            let store = Store::open(&db)?;
            let calls = store.cloud_calls()?;
            if calls.is_empty() {
                println!("no cloud calls in this session");
            }
            let mut total = 0.0;
            for c in &calls {
                total += c.cost_usd;
                println!(
                    "{}  {:<14} {:<18} {:>5}  in {:>6} (cache read {:>6}, write {:>6})  out {:>5}  ${:.4}{}",
                    &c.at[..19.min(c.at.len())],
                    c.purpose,
                    c.model,
                    c.duration_secs
                        .map(|s| format!("{s:.0} s"))
                        .unwrap_or_else(|| "-".into()),
                    c.input_tokens,
                    c.cache_read,
                    c.cache_write,
                    c.output_tokens,
                    c.cost_usd,
                    c.error
                        .as_deref()
                        .map(|e| format!("  ERROR {e}"))
                        .unwrap_or_default()
                );
                if full {
                    println!("{}\n", c.request_json);
                }
            }
            if !calls.is_empty() {
                println!("total ${total:.4} over {} calls", calls.len());
            }
        }
        Cmd::Report { db, out } => {
            let md = report::render(&Store::open(&db)?)?;
            match out {
                Some(p) if p.as_os_str() == "-" => print!("{md}"),
                Some(p) => std::fs::write(&p, md)?,
                None => std::fs::write(db.with_extension("md"), md)?,
            }
        }
        Cmd::Search { db, query, limit } => {
            let q = query.join(" ");
            if db.as_os_str() == "all" {
                search::print_hits(&search::search_all(&cfg, &q, limit), true);
            } else {
                search::print_hits(&search::search_session(&db, &q, limit)?, false);
            }
        }
        Cmd::Speaker { db, slot, name } => {
            let store = Store::open(&db)?;
            store.set_speaker(slot, &name)?;
            write_report(&db, &store)?;
            println!("S{slot} = {name}");
        }
        Cmd::Bench { bench } => match bench {
            BenchCmd::Rtf { input, max_secs } => bench::rtf::run(&cfg, &input, max_secs)?,
            BenchCmd::Diar {
                input,
                reference,
                profile,
                collar,
                max_secs,
                out,
                onset,
                offset,
                pad,
                min_on,
                min_off,
                median,
            } => bench::diar::run(
                &cfg,
                &bench::diar::DiarArgs {
                    audio: &input,
                    reference: reference.as_deref(),
                    profile,
                    collar,
                    max_secs,
                    out,
                    post: DiarizationConfig {
                        onset,
                        offset,
                        pad_onset: pad,
                        pad_offset: pad,
                        min_duration_on: min_on,
                        min_duration_off: min_off,
                        median_window: median,
                    },
                },
            )?,
            BenchCmd::Lid { input, secs } => {
                let audio = talk_listener::audio::FileSource::read_all(&input, Some(secs))?;
                let t = std::time::Instant::now();
                match talk_listener::asr::detect_language(&cfg, &audio)? {
                    Some((l, share)) => println!(
                        "language {l} ({:.0}% of tags) in {:.1} s",
                        share * 100.0,
                        t.elapsed().as_secs_f64()
                    ),
                    None => println!("no language tags emitted"),
                }
            }
            BenchCmd::Contention {
                input,
                max_secs,
                llm_requests,
            } => bench::contention::run(&cfg, &input, Some(max_secs), llm_requests)?,
        },
        Cmd::Eval {
            eval: EvalCmd::Relevance { db, k },
        } => {
            let store = Store::open(&db)?;
            let labels = store.labels()?;
            let items = store.items()?;
            let (p, n) = relevance::precision_at_k(&items, &labels, k);
            println!(
                "precision@{k} {:.2} over {n} labelled items ({} labels in total)",
                p,
                labels.len()
            );
            let used = labels.values().filter(|l| *l == "used").count();
            println!("hooks/questions marked used: {used}");
        }
        Cmd::Eval {
            eval: EvalCmd::Wer { reference, hyp },
        } => {
            let r = bench::wer::compute(
                &std::fs::read_to_string(reference)?,
                &std::fs::read_to_string(hyp)?,
            );
            println!(
                "WER {:.2}%  (ref {} words: {} sub, {} del, {} ins)",
                r.wer() * 100.0,
                r.ref_words,
                r.substitutions,
                r.deletions,
                r.insertions
            );
        }
    }
    Ok(())
}

/// `--prime` takes a priming file from `tl prime` or a course slug (the preset
/// file name shown by `tl courses`); an existing file always wins over a slug.
fn resolve_prime(cfg: &Config, prime: Option<&Path>) -> Result<Option<Prime>> {
    let Some(p) = prime else { return Ok(None) };
    let slug = p.to_str().filter(|s| course::valid_slug(s));
    if !p.exists() && let Some(slug) = slug {
        let course = Course::load(cfg, slug)?
            .with_context(|| format!("--prime {slug:?}: no such file, and no course with that slug"))?;
        return Ok(Some(course.prime_for_lesson(None, &[])));
    }
    Prime::load(p).map(Some)
}

/// `--resume` takes a session id (the database file stem, printed at Ctrl-C) or a
/// database path.
fn resolve_session_db(cfg: &Config, id: &str) -> Result<PathBuf> {
    let direct = PathBuf::from(id);
    if direct.is_file() {
        return Ok(direct);
    }
    let by_id = cfg.storage.sessions_dir.join(format!("{id}.sqlite"));
    if by_id.is_file() {
        return Ok(by_id);
    }
    bail!("no session database for {id:?} (also tried {})", by_id.display());
}

/// The most recent live (mic) lesson — what a bare `tl live --resume` continues.
fn latest_session_db(cfg: &Config) -> Result<PathBuf> {
    search::list_sessions(cfg)
        .into_iter()
        .find(|s| s.source_mode == "mic")
        .map(|s| PathBuf::from(s.path))
        .with_context(|| {
            format!(
                "no live session to resume in {}",
                cfg.storage.sessions_dir.display()
            )
        })
}

/// On a Ctrl-C quit: the session id and the command that resumes the lecture.
fn print_resume(id: &str) {
    eprintln!("session   {id}");
    eprintln!("resume    tl live --resume {id}");
}

fn print_outcome(out: &pipeline::ProcessOutcome) {
    println!(
        "audio     {} (ASR RTF {:.2}, language {})",
        fmt_ts(out.audio_secs),
        out.asr_wall_secs / out.audio_secs.max(1e-9),
        out.language
    );
    println!("segments  {}   windows {}", out.segments, out.windows);
    if out.llm.done + out.llm.failed > 0 {
        println!(
            "LLM       {} windows extracted, {} failed, {:.1} tok/s",
            out.llm.done,
            out.llm.failed,
            out.llm.tokens_per_sec()
        );
    }
    if out.llm.relevance_hits > 0 {
        println!("for me    {} hits", out.llm.relevance_hits);
    }
    println!("database  {}", out.db_path.display());
    println!("report    {}", out.report_path.display());
}

fn write_report(db: &Path, store: &Store) -> Result<()> {
    let path = db.with_extension("md");
    std::fs::write(&path, report::render(store)?)?;
    println!("report    {}", path.display());
    Ok(())
}

fn confirm(question: &str) -> Result<bool> {
    print!("{question} [y/N] ");
    std::io::stdout().flush()?;
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    Ok(matches!(line.trim(), "y" | "Y" | "yes"))
}

fn print_prime(p: &Prime) {
    println!("{}", p.title);
    if !p.date.is_empty() || !p.venue.is_empty() {
        println!("{} {}", p.date, p.venue);
    }
    if !p.languages.is_empty() {
        println!("language  {}", p.languages.join(", "));
    }
    if let Some(c) = &p.course {
        println!("course    {c} (the preset is shared with the course's other lessons)");
    }
    println!("\n{}", p.rules_text());
    if !p.speakers.is_empty() {
        println!("\nspeakers");
        for s in &p.speakers {
            println!(
                "  {}{}",
                s.name,
                if s.affiliation.is_empty() {
                    String::new()
                } else {
                    format!(", {}", s.affiliation)
                }
            );
        }
    }
    if !p.shortlist.is_empty() {
        println!("\nworth talking to");
        for e in &p.shortlist {
            let themes: Vec<String> = e
                .themes
                .iter()
                .map(|t| format!("{} ({:.2})", t.1, t.2))
                .collect();
            println!("  {}: {}", e.speaker, themes.join(", "));
            if !e.hook.is_empty() {
                println!("    {}", e.hook);
            }
            if !e.opener.is_empty() {
                println!("    “{}”", e.opener);
            }
        }
    }
    if !p.vocabulary.is_empty() {
        println!(
            "\nvocabulary: {} words the transcription model likely does not know (tag {})",
            p.vocabulary.len(),
            p.topic_tag
        );
        println!("  {}", wrapped_words(&p.vocabulary, 96));
    }
}

/// Words comma-joined and wrapped into lines of at most `width` characters.
fn wrapped_words(words: &[String], width: usize) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut line = String::new();
    for w in words {
        let extra = w.chars().count() + if line.is_empty() { 0 } else { 2 };
        if !line.is_empty() && line.chars().count() + extra > width {
            lines.push(std::mem::take(&mut line));
        }
        if !line.is_empty() {
            line.push_str(", ");
        }
        line.push_str(w);
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines.join("\n  ")
}

fn profile_cmd(cfg: &Config, cmd: ProfileCmd) -> Result<()> {
    match cmd {
        ProfileCmd::Add { paths } => {
            let embed = talk_listener::embed::EmbedClient::connect(&cfg.embed)?;
            let (docs, chunks) = profile::add_documents(cfg, &embed, &paths)?;
            println!("added {docs} documents ({chunks} chunks)");
            if Profile::load(cfg)?.is_none() {
                println!(
                    "next: `tl profile distill` to propose themes, or `tl profile init` to write them by hand"
                );
            }
        }
        ProfileCmd::Remove { path } => {
            let key = std::fs::canonicalize(&path).unwrap_or(path);
            let n = Corpus::open(cfg)?.remove(&key.display().to_string())?;
            println!("removed {n} documents");
        }
        ProfileCmd::List => {
            let docs = Corpus::open(cfg)?.docs()?;
            println!("corpus ({} documents)", docs.len());
            for d in docs {
                println!("  {:>4} chunks  {}", d.chunks, d.path);
            }
            match Profile::load(cfg)? {
                Some(p) => {
                    println!(
                        "\nprofile {} ({} themes)",
                        Profile::path(cfg).display(),
                        p.themes.len()
                    );
                    for t in &p.themes {
                        println!(
                            "  [{}] {:<10} w{:.1}  {}",
                            t.id,
                            t.kind.as_str(),
                            t.weight,
                            t.title
                        );
                    }
                }
                None => println!("\nno profile yet ({})", Profile::path(cfg).display()),
            }
        }
        ProfileCmd::Show => {
            let p = Profile::load(cfg)?
                .context("no profile yet: `tl profile init` or `tl profile distill`")?;
            let r = p.render();
            println!("{r}\n(~{} tokens)", r.len() / 4);
        }
        ProfileCmd::Interview { no_llm, yes } => {
            let current = Profile::load(cfg)?;
            println!(
                "Talk Listener matches what speakers say against your themes. Answer in your own words;\n\
                 for lists, write one item per line and finish with an empty line.\n"
            );
            let mut a = profile::InterviewAnswers::default();
            if let Some(p) = &current {
                println!("Your current themes (kept; new answers are added):");
                for t in &p.themes {
                    println!("  [{}] {}", t.kind.as_str(), t.title);
                }
                println!();
            }
            let cur_name = current.as_ref().map(|p| p.name.clone()).unwrap_or_default();
            let cur_about = current
                .as_ref()
                .map(|p| p.summary.clone())
                .unwrap_or_default();
            a.name = ask_line("Your name", &cur_name)?;
            a.about = ask_line(
                "Who are you, professionally, in a sentence or two",
                &cur_about,
            )?;
            for (kind, question) in profile::INTERVIEW {
                println!("\n{question}");
                *a.list_mut(kind) = ask_list()?;
            }
            let llm = if no_llm {
                None
            } else {
                match talk_listener::model_servers::ensure_llm() {
                    Ok(()) => {
                        let c = LlamaClient::new(&cfg.llm)?;
                        c.healthy().then_some(c)
                    }
                    Err(e) => {
                        tracing::warn!("llama-server: {e:#}");
                        None
                    }
                }
            };
            if llm.is_some() {
                println!("\nwriting fuller theme descriptions with the local LLM…");
            }
            let proposed = profile::from_answers(
                &a,
                current.as_ref(),
                llm.as_ref().map(|c| c as &dyn JsonModel),
            )?;
            if proposed.themes.is_empty() {
                println!("no themes given; nothing saved");
                return Ok(());
            }
            let old_text = current
                .as_ref()
                .map(|p| p.to_toml())
                .transpose()?
                .unwrap_or_default();
            let diff = text::line_diff(&old_text, &proposed.to_toml()?);
            if diff.is_empty() {
                println!("no changes");
                return Ok(());
            }
            println!("\n{diff}");
            if yes || confirm(&format!("Save to {}?", Profile::path(cfg).display()))? {
                let path = proposed.save(cfg)?;
                println!(
                    "saved {}. Edit it any time; weights scale a theme (0 switches it off).",
                    path.display()
                );
                println!("Re-score earlier sessions with `tl relevance <session.sqlite>`.");
            }
        }
        ProfileCmd::Init { force } => {
            let path = Profile::path(cfg);
            if path.exists() && !force {
                bail!("{} exists (use --force to overwrite)", path.display());
            }
            std::fs::create_dir_all(&cfg.profile.dir)?;
            std::fs::write(&path, include_str!("../profile.example.toml"))?;
            println!("wrote {}; edit it to describe yourself", path.display());
        }
        ProfileCmd::Distill { cloud, yes } => {
            let current = Profile::load(cfg)?;
            let model: Box<dyn JsonModel> = if cloud {
                Box::new(CloudClient::require(cfg)?)
            } else {
                talk_listener::model_servers::ensure_llm()?;
                let c = LlamaClient::new(&cfg.llm)?;
                if !c.healthy() {
                    bail!("llama-server not reachable at {}", cfg.llm.url);
                }
                Box::new(c)
            };
            println!("distilling with {}…", model.describe());
            let proposed = profile::distill(cfg, model.as_ref(), current.as_ref())?;
            let new_text = proposed.to_toml()?;
            let old_text = current
                .as_ref()
                .map(|p| p.to_toml())
                .transpose()?
                .unwrap_or_default();
            let diff = text::line_diff(&old_text, &new_text);
            if diff.is_empty() {
                println!("no changes");
                return Ok(());
            }
            println!("{diff}");
            if yes || confirm(&format!("Save to {}?", Profile::path(cfg).display()))? {
                let path = proposed.save(cfg)?;
                println!("saved {}", path.display());
            }
        }
    }
    Ok(())
}

fn ask_line(question: &str, default: &str) -> Result<String> {
    if default.is_empty() {
        print!("{question}: ");
    } else {
        print!("{question} [{default}]: ");
    }
    std::io::stdout().flush()?;
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    let line = line.trim();
    Ok(if line.is_empty() {
        default.to_string()
    } else {
        line.to_string()
    })
}

fn ask_list() -> Result<Vec<String>> {
    let mut out = Vec::new();
    loop {
        print!("  - ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line)? == 0 || line.trim().is_empty() {
            return Ok(out);
        }
        out.push(line.trim().to_string());
    }
}
