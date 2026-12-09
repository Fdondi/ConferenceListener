//! Local llama-server processes (the LLM on :8080 and, when the model is present, the
//! embedding server on :8081).
//!
//! `tl` starts a server that is not already listening. A server this program started is
//! stopped after a successful finalize, and also after [`IDLE`] with no completion or
//! embedding request. A server that was already up — typically via
//! `scripts/start-servers.sh` — is left alone.
//!
//! The same flags and pid files as that script are used (`<data>/logs/llm.pid`,
//! `<data>/logs/embed.pid`), plus `model-servers.owned` listing only the processes we
//! spawned and `<name>.args` with the flags each was started with.
//!
//! The LLM's context and KV cache type come from `[llm]`, overridden at runtime from the
//! web UI header (`<data>/llm-server.json`). A server we started with other settings is
//! restarted with the new ones as soon as no request is running on it.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::os::unix::io::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::config::{Config, LlmConfig};

const START_TIMEOUT: Duration = Duration::from_secs(120);
const IDLE: Duration = Duration::from_secs(30 * 60);
const WATCH_EVERY: Duration = Duration::from_secs(15);

const LOCK_EX: i32 = 2;
const LOCK_UN: i32 = 8;
const SIGTERM: i32 = 15;
const SIGKILL: i32 = 9;

static CONFIG: OnceLock<Config> = OnceLock::new();
/// Background LLM start has been requested for this process (a session is about to
/// need it). The client is kept even if the server is not accepting requests yet.
static LLM_STARTING: AtomicBool = AtomicBool::new(false);
/// The local LLM cannot be started (binary or model missing). Logged by the caller.
static LLM_BOOT_FAILED: AtomicBool = AtomicBool::new(false);
/// Local LLM requests this process has in flight; a settings restart waits for none.
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// KV cache types llama.cpp accepts for `-ctk` / `-ctv`.
pub const KV_TYPES: &[&str] = &[
    "f16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl", "bf16", "f32",
];
/// Per-slot context a digest needs: system prompt, summary, a stretch of transcript and
/// the output.
const MIN_SLOT_TOKENS: u32 = 6100;
/// Qwen3-4B-2507 is trained for far more; past this the KV cache alone is gigabytes.
const MAX_CTX: u32 = 131_072;

/// Context and KV cache of the local LLM server: `[llm]` in the config, or what was
/// last saved from the web UI header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmSettings {
    pub ctx_size: u32,
    pub parallel: u32,
    pub kv_cache: String,
}

impl LlmSettings {
    fn from_config(cfg: &LlmConfig) -> Self {
        Self {
            ctx_size: cfg.ctx_size,
            parallel: cfg.parallel,
            kv_cache: cfg.kv_cache.clone(),
        }
    }

    /// llama-server flags after `-m <model>`. f16 adds nothing to what earlier versions
    /// passed; a quantized cache needs flash attention (llama.cpp refuses a quantized V
    /// cache without it).
    fn args(&self) -> Vec<String> {
        let mut a: Vec<String> = vec![
            "-ngl".into(),
            "99".into(),
            "-c".into(),
            self.ctx_size.to_string(),
            "-np".into(),
            self.parallel.to_string(),
            "-t".into(),
            "2".into(),
        ];
        if self.kv_cache != "f16" {
            let kv = self.kv_cache.as_str();
            for s in ["-fa", "on", "-ctk", kv, "-ctv", kv] {
                a.push(s.to_string());
            }
        }
        a
    }

    fn validate(&self) -> Result<()> {
        if !KV_TYPES.contains(&self.kv_cache.as_str()) {
            bail!(
                "unknown KV cache type {:?} ({})",
                self.kv_cache,
                KV_TYPES.join(" | ")
            );
        }
        if !(1..=8).contains(&self.parallel) {
            bail!("parallel slots must be 1 to 8, not {}", self.parallel);
        }
        if self.ctx_size > MAX_CTX {
            bail!("context {} is over the {MAX_CTX}-token limit", self.ctx_size);
        }
        let slot = self.ctx_size / self.parallel;
        if slot < MIN_SLOT_TOKENS {
            bail!(
                "{} tokens per slot ({} over {} slots) is less than a digest needs \
                 ({MIN_SLOT_TOKENS}); raise the context or use fewer slots",
                slot,
                self.ctx_size,
                self.parallel
            );
        }
        Ok(())
    }
}

/// What applying the local LLM settings did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Applied {
    /// The running server already uses them.
    Current,
    /// The server was restarted with them.
    Restarted,
    /// A request is running; they apply before the next call that finds the server idle.
    Pending,
    /// No server is running; they apply when `tl` next starts one.
    NotRunning,
    /// The server was not started by `tl` (or is not local): it keeps its own flags.
    External,
}

impl Applied {
    pub fn code(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Restarted => "restarted",
            Self::Pending => "pending",
            Self::NotRunning => "not_running",
            Self::External => "external",
        }
    }

    pub fn message(self) -> &'static str {
        match self {
            Self::Current => "the local LLM already runs with these settings",
            Self::Restarted => "the local LLM restarted with these settings",
            Self::Pending => {
                "the local LLM is busy: it restarts with these settings as soon as it is idle"
            }
            Self::NotRunning => "saved: used the next time tl starts the local LLM",
            Self::External => {
                "saved, but this llama-server was not started by tl and keeps its own flags: \
                 stop it (scripts/start-servers.sh stop) and tl starts one with these settings"
            }
        }
    }
}

/// Held for the duration of one local LLM request (see [`request`]).
pub struct InFlight;

/// Mark a local LLM request as running until the guard is dropped, so a settings restart
/// does not cut it off.
pub fn request() -> InFlight {
    IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
    InFlight
}

impl Drop for InFlight {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(1, Ordering::SeqCst);
    }
}

mod ffi {
    unsafe extern "C" {
        pub fn flock(fd: i32, op: i32) -> i32;
        pub fn kill(pid: i32, sig: i32) -> i32;
    }
}

struct ServerKind {
    name: &'static str,
    model_env: &'static str,
    /// Model file under the models root (see [`crate::paths::models_root`]), used when
    /// `model_env` is unset.
    model_default: &'static str,
    /// Flags after `-m <model>`.
    args: fn() -> Vec<String>,
}

const LLM: ServerKind = ServerKind {
    name: "llm",
    model_env: "LLM_MODEL",
    model_default: "llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    args: llm_args,
};

const EMBED: ServerKind = ServerKind {
    name: "embed",
    model_env: "EMB_MODEL",
    model_default: "embed/Qwen3-Embedding-0.6B-Q8_0.gguf",
    args: embed_args,
};

/// `<data>/logs`: pid files, lock and server logs — from the installed config when there
/// is one, else the default global data root (see [`crate::paths`]).
fn log_dir() -> PathBuf {
    match CONFIG.get() {
        Some(cfg) => crate::cloud::data_dir(cfg).join("logs"),
        None => crate::paths::data_root().join("logs"),
    }
}

/// The llama-server binary: `$TL_LLAMA_BIN`, next to the `tl` binary, in the global
/// llama root (see [`crate::paths`]), in a repo checkout (under the `tl` binary or the
/// working directory), or `llama-server` on `PATH`.
fn llama_bin() -> PathBuf {
    if let Some(p) = std::env::var_os("TL_LLAMA_BIN").filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let next_to_tl = dir.join("llama-server");
        if next_to_tl.is_file() {
            return next_to_tl;
        }
        // A repo checkout runs target/<profile>/tl; the tools sit at the repo root.
        let repo_next_to_tl = dir.join("tools/llama/llama-server");
        if repo_next_to_tl.is_file() {
            return repo_next_to_tl;
        }
    }
    let global = crate::paths::llama_root().join("llama-server");
    if global.is_file() {
        return global;
    }
    let in_repo = PathBuf::from("tools/llama/llama-server");
    if in_repo.is_file() {
        return in_repo;
    }
    on_path().unwrap_or_else(|| PathBuf::from("llama-server"))
}

/// `llama-server` found on `PATH`, if anywhere.
fn on_path() -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    std::env::split_paths(&paths)
        .map(|d| d.join("llama-server"))
        .find(|p| p.is_file())
}

fn llm_args() -> Vec<String> {
    match CONFIG.get() {
        Some(cfg) => llm_settings(cfg).args(),
        None => LlmSettings::from_config(&LlmConfig::default()).args(),
    }
}

fn embed_args() -> Vec<String> {
    [
        "--embedding", "-ngl", "0", "-t", "2", "-c", "8192", "-b", "2048", "-ub", "2048",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

struct Owned {
    kind: String,
    pid: u32,
    base: String,
}

struct Endpoint {
    host: String,
    port: u16,
    local: bool,
}

struct Lock {
    file: File,
}

impl Lock {
    fn acquire() -> Result<Self> {
        let dir = log_dir();
        fs::create_dir_all(&dir)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(dir.join("model-servers.lock"))?;
        let rc = unsafe { ffi::flock(file.as_raw_fd(), LOCK_EX) };
        if rc != 0 {
            bail!(
                "locking model servers: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(Self { file })
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        unsafe { ffi::flock(self.file.as_raw_fd(), LOCK_UN) };
    }
}

/// Remember `cfg` so later LLM and embedding calls can start the local servers.
pub fn install(cfg: &Config) {
    if let Err(e) = llm_settings(cfg).validate() {
        tracing::warn!("local LLM settings: {e:#}");
    }
    let _ = CONFIG.set(cfg.clone());
}

fn settings_path(cfg: &Config) -> PathBuf {
    crate::cloud::data_dir(cfg).join("llm-server.json")
}

/// The current local LLM settings: the ones saved from the web UI, or `[llm]`.
pub fn llm_settings(cfg: &Config) -> LlmSettings {
    fs::read_to_string(settings_path(cfg))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_else(|| LlmSettings::from_config(&cfg.llm))
}

/// Save new local LLM settings and apply them (see [`apply_llm_settings`]).
pub fn set_llm_settings(cfg: &Config, s: &LlmSettings) -> Result<Applied> {
    s.validate()?;
    let path = settings_path(cfg);
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        fs::create_dir_all(dir)?;
    }
    fs::write(&path, serde_json::to_string_pretty(s)?)?;
    tracing::info!(
        "local LLM settings: context {} over {} slots, KV cache {}",
        s.ctx_size,
        s.parallel,
        s.kv_cache
    );
    apply_llm_settings(cfg)
}

/// True while a server `tl` started still runs with other settings than the current ones.
pub fn llm_settings_pending(cfg: &Config) -> bool {
    owned_pid(LLM.name).is_some() && running_args(&LLM) != llm_settings(cfg).args()
}

/// Restart the LLM server with the current settings when `tl` started it with other
/// ones and no request is running on it. Called before every local LLM request, so a
/// change made while it was busy lands before the next one.
pub fn apply_llm_settings(cfg: &Config) -> Result<Applied> {
    let base = &cfg.llm.url;
    if !endpoint(base)?.local {
        return Ok(Applied::External);
    }
    let want = llm_settings(cfg).args();
    if owned_pid(LLM.name).is_none() {
        return Ok(if health(base) {
            Applied::External
        } else {
            Applied::NotRunning
        });
    }
    if running_args(&LLM) == want {
        return Ok(Applied::Current);
    }
    if !health(base) || llm_busy(base) {
        return Ok(Applied::Pending);
    }
    {
        let _lock = Lock::acquire()?;
        // Another thread or process may have restarted it, or sent a request, meanwhile.
        let Some(pid) = owned_pid(LLM.name) else {
            return Ok(Applied::NotRunning);
        };
        if running_args(&LLM) == want {
            return Ok(Applied::Current);
        }
        if llm_busy(base) {
            return Ok(Applied::Pending);
        }
        note(&format!(
            "restarting llm with new settings: {}",
            want.join(" ")
        ));
        terminate(&[pid]);
        forget_locked(LLM.name, pid);
        clear_pid_if_match(&pid_path(LLM.name), pid);
    }
    ensure_kind(&LLM, base)
        .with_context(|| format!("restarting the local LLM with {}", want.join(" ")))?;
    Ok(Applied::Restarted)
}

/// A local LLM request is running: one of this process's, or any on the server (another
/// `tl` process). An unreadable `/slots` counts as busy.
fn llm_busy(base: &str) -> bool {
    if IN_FLIGHT.load(Ordering::SeqCst) > 0 {
        return true;
    }
    let Ok(client) = http_client() else {
        return true;
    };
    slots_processing(&client, base).unwrap_or(true)
}

pub fn llm_starting() -> bool {
    LLM_STARTING.load(Ordering::Relaxed)
}

pub fn llm_boot_failed() -> bool {
    LLM_BOOT_FAILED.load(Ordering::Relaxed)
}

/// Start the LLM in the background (so capture is not held for the GPU load) and wait
/// for the embedding server. Failures are logged; transcription still runs.
///
/// `Ok(true)` from the LLM start means a local server is up or coming up.
pub fn prepare_for_session() {
    match begin_llm() {
        Ok(true) => {
            if let Err(e) = ensure_embed() {
                tracing::warn!("embedding server: {e:#}; relevance scoring is off");
            }
        }
        Ok(false) => {}
        Err(e) => {
            tracing::warn!(
                "llama-server: {e:#}; transcribing only (run `tl extract` later)"
            );
        }
    }
}

/// Block until both local servers are up. The embedding server is optional.
pub fn ensure_for_work() -> Result<()> {
    ensure_llm()?;
    if let Err(e) = ensure_embed() {
        tracing::warn!("embedding server: {e:#}; relevance scoring is off");
    }
    Ok(())
}

/// `Ok(true)`: a local server is already up, or a background start was just launched.
/// `Ok(false)`: not a local server this program manages.
pub fn begin_llm() -> Result<bool> {
    let Some(cfg) = CONFIG.get() else {
        return Ok(false);
    };
    let ep = endpoint(&cfg.llm.url)?;
    if !ep.local {
        return Ok(false);
    }
    if health(&cfg.llm.url) || llm_starting() {
        return Ok(true);
    }
    if let Err(e) = preflight(&LLM) {
        LLM_BOOT_FAILED.store(true, Ordering::Relaxed);
        return Err(e);
    }
    LLM_STARTING.store(true, Ordering::Relaxed);
    if let Err(e) = thread::Builder::new().name("llm-boot".into()).spawn(|| {
        if let Err(e) = ensure_llm() {
            note(&format!("llama-server did not start: {e:#}"));
        }
    }) {
        LLM_STARTING.store(false, Ordering::Relaxed);
        return Err(e).context("starting llama-server");
    }
    Ok(true)
}

pub fn ensure_llm() -> Result<()> {
    let Some(cfg) = CONFIG.get() else {
        return Ok(());
    };
    // Settings changed from the web UI while the server was busy: restart it now.
    if let Err(e) = apply_llm_settings(cfg) {
        tracing::warn!("{e:#}");
    }
    ensure_kind(&LLM, &cfg.llm.url)
}

pub fn ensure_embed() -> Result<()> {
    let Some(cfg) = CONFIG.get() else {
        return Ok(());
    };
    ensure_kind(&EMBED, &cfg.embed.url)
}

/// Record that a model call just happened, so the idle timer starts from now.
/// No-op when this program does not own the servers.
pub fn touch_activity() {
    if !owned_path().exists() {
        return;
    }
    let Ok(_lock) = Lock::acquire() else {
        return;
    };
    touch_unlocked();
}

/// Stop the servers this program started. No-op when none were, or they are already gone.
pub fn stop_if_autostarted() -> Result<()> {
    let _lock = Lock::acquire()?;
    shutdown_locked("after finalize")
}

/// Idle-shutdown process. Spawned detached; exits when the servers are no longer ours.
pub fn watchdog() -> Result<()> {
    // A fresh process: load the config so the pid files are looked for in the same
    // `<data>/logs` the parent used.
    if let Ok(cfg) = Config::load(None) {
        install(&cfg);
    }
    let result = watchdog_loop();
    if let Ok(_lock) = Lock::acquire() {
        clear_pid_if_match(&watchdog_pid_path(), std::process::id());
    }
    if let Err(e) = &result {
        note(&format!("watchdog: {e:#}"));
    }
    result
}

fn ensure_kind(kind: &ServerKind, base: &str) -> Result<()> {
    let ep = endpoint(base)?;
    if !ep.local {
        return Ok(());
    }
    if health(base) {
        adopt_watchdog_if_owned()?;
        return Ok(());
    }
    let spawned = {
        let _lock = Lock::acquire()?;
        if health(base) || live_pid(kind.name).is_some() || port_open(&ep) {
            None
        } else {
            Some(spawn_and_record(kind, base, &ep)?)
        }
    };
    if spawned.is_none() && health(base) {
        adopt_watchdog_if_owned()?;
        return Ok(());
    }
    let watch_pid = spawned.or_else(|| live_pid(kind.name));
    if let Err(e) = wait_until_healthy(base, watch_pid, kind.name) {
        if let Some(pid) = spawned {
            let _lock = Lock::acquire()?;
            if alive(pid) {
                signal(pid, SIGTERM);
            }
            forget_locked(kind.name, pid);
            clear_pid_if_match(&pid_path(kind.name), pid);
        }
        return Err(e);
    }
    if let Some(pid) = spawned {
        let _lock = Lock::acquire()?;
        if !alive(pid) {
            forget_locked(kind.name, pid);
            bail!(
                "{} stopped before it was ready; see {}",
                kind.name,
                log_dir().join(format!("{}.log", kind.name)).display()
            );
        }
        touch_unlocked();
        ensure_watchdog_locked()?;
    } else {
        // Joined a server that was already coming up. If it is one we spawned
        // earlier and then lost the watchdog, arm the idle timer again.
        adopt_watchdog_if_owned()?;
    }
    Ok(())
}

fn spawn_and_record(kind: &ServerKind, base: &str, ep: &Endpoint) -> Result<u32> {
    let model = model_path(kind);
    let bin = llama_bin();
    if !bin.is_file() {
        bail!(
            "llama-server binary not found at {} (scripts/setup-llama.sh, or set TL_LLAMA_BIN / PATH)",
            bin.display()
        );
    }
    if !model.is_file() {
        bail!(
            "{} model not found at {} (scripts/fetch-models.sh)",
            kind.name,
            model.display()
        );
    }
    let logs = log_dir();
    fs::create_dir_all(&logs)?;
    let log_path = logs.join(format!("{}.log", kind.name));
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .with_context(|| format!("opening {}", log_path.display()))?;
    let err = log.try_clone()?;
    let bind_host = if ep.host == "localhost" {
        "127.0.0.1"
    } else {
        ep.host.as_str()
    };
    let args = (kind.args)();
    let mut cmd = Command::new(&bin);
    cmd.arg("-m")
        .arg(&model)
        .args(&args)
        .arg("--host")
        .arg(bind_host)
        .arg("--port")
        .arg(ep.port.to_string())
        .stdin(Stdio::null())
        .stdout(log)
        .stderr(err)
        .process_group(0);
    let mut child = cmd.spawn().with_context(|| {
        format!(
            "spawning {} for {} on {base}",
            bin.display(),
            kind.name
        )
    })?;
    let pid = child.id();
    thread::Builder::new()
        .name(format!("{}-reap", kind.name))
        .spawn(move || {
            let _ = child.wait();
        })?;
    fs::write(pid_path(kind.name), format!("{pid}\n"))?;
    fs::write(args_path(kind.name), args.join(" "))?;
    remember_locked(kind.name, pid, base)?;
    touch_unlocked();
    note(&format!(
        "starting {} on {base} (pid {pid}; {}); stops after finalize, or after 30 minutes with no request",
        kind.name,
        args.join(" ")
    ));
    Ok(pid)
}

/// The flags our server of this kind was started with. One started before they were
/// recorded ran with the defaults, which were fixed then.
fn running_args(kind: &ServerKind) -> Vec<String> {
    match fs::read_to_string(args_path(kind.name)) {
        Ok(t) => t.split_whitespace().map(String::from).collect(),
        Err(_) if kind.name == LLM.name => {
            LlmSettings::from_config(&LlmConfig::default()).args()
        }
        Err(_) => (kind.args)(),
    }
}

/// Pid of the live server of this kind that `tl` started, if any.
fn owned_pid(kind: &str) -> Option<u32> {
    read_owned()
        .into_iter()
        .find(|e| e.kind == kind && alive(e.pid))
        .map(|e| e.pid)
}

/// SIGTERM, then SIGKILL whatever is still alive after 5 seconds.
fn terminate(pids: &[u32]) {
    for &pid in pids {
        signal(pid, SIGTERM);
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && pids.iter().any(|&p| alive(p)) {
        thread::sleep(Duration::from_millis(200));
    }
    for &pid in pids {
        if alive(pid) {
            signal(pid, SIGKILL);
        }
    }
}

/// Whether any slot is processing a request; `None` when `/slots` cannot be read.
fn slots_processing(client: &reqwest::blocking::Client, base: &str) -> Option<bool> {
    let url = format!("{}/slots", base.trim_end_matches('/'));
    let text = client.get(&url).send().and_then(|r| r.text()).ok()?;
    Some(text.contains("\"is_processing\":true") || text.contains("\"is_processing\": true"))
}

fn wait_until_healthy(base: &str, pid: Option<u32>, name: &str) -> Result<()> {
    let deadline = Instant::now() + START_TIMEOUT;
    while Instant::now() < deadline {
        if health(base) {
            return Ok(());
        }
        if let Some(pid) = pid
            && !alive(pid)
        {
            bail!(
                "{name} exited during startup; see {}",
                log_dir().join(format!("{name}.log")).display()
            );
        }
        thread::sleep(Duration::from_millis(500));
    }
    bail!(
        "{name} was not ready within {}s; see {}",
        START_TIMEOUT.as_secs(),
        log_dir().join(format!("{name}.log")).display()
    );
}

fn preflight(kind: &ServerKind) -> Result<()> {
    let bin = llama_bin();
    if !bin.is_file() {
        bail!(
            "llama-server binary not found at {} (scripts/setup-llama.sh, or set TL_LLAMA_BIN / PATH)",
            bin.display()
        );
    }
    let model = model_path(kind);
    if !model.is_file() {
        bail!(
            "{} model not found at {} (scripts/fetch-models.sh)",
            kind.name,
            model.display()
        );
    }
    Ok(())
}

fn adopt_watchdog_if_owned() -> Result<()> {
    if !owned_path().exists() {
        return Ok(());
    }
    if let Some(pid) = read_pid(&watchdog_pid_path())
        && alive(pid)
    {
        return Ok(());
    }
    let _lock = Lock::acquire()?;
    if read_owned().is_empty() {
        return Ok(());
    }
    ensure_watchdog_locked()
}

fn ensure_watchdog_locked() -> Result<()> {
    if let Some(pid) = read_pid(&watchdog_pid_path())
        && alive(pid)
    {
        return Ok(());
    }
    let exe = std::env::current_exe().context("finding the tl binary")?;
    let mut cmd = Command::new(exe);
    cmd.arg("--model-server-watchdog")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0);
    let mut child = cmd.spawn().context("starting the model-server idle watchdog")?;
    let pid = child.id();
    thread::Builder::new()
        .name("watchdog-reap".into())
        .spawn(move || {
            let _ = child.wait();
        })?;
    fs::write(watchdog_pid_path(), format!("{pid}\n"))?;
    Ok(())
}

fn watchdog_loop() -> Result<()> {
    if read_owned().is_empty() {
        return Ok(());
    }
    loop {
        thread::sleep(WATCH_EVERY);
        let entries = read_owned();
        if entries.is_empty() {
            return Ok(());
        }
        let live: Vec<_> = entries.into_iter().filter(|e| alive(e.pid)).collect();
        if live.is_empty() {
            let _lock = Lock::acquire()?;
            if read_owned().iter().all(|e| !alive(e.pid)) {
                let _ = shutdown_locked("already exited");
            }
            return Ok(());
        }
        if activity_age() < IDLE || loading_or_busy(&live) {
            continue;
        }
        let _lock = Lock::acquire()?;
        let live: Vec<_> = read_owned().into_iter().filter(|e| alive(e.pid)).collect();
        // Re-read under the lock so a request that just touched activity is not killed.
        if live.is_empty() || activity_age() < IDLE {
            continue;
        }
        shutdown_locked("idle for 30 minutes")?;
        return Ok(());
    }
}

fn shutdown_locked(reason: &str) -> Result<()> {
    let entries = read_owned();
    if entries.is_empty() {
        let _ = fs::remove_file(owned_path());
        let _ = fs::remove_file(activity_path());
        return Ok(());
    }
    let live: Vec<u32> = entries.iter().map(|e| e.pid).filter(|&p| alive(p)).collect();
    if !live.is_empty() {
        note(&format!(
            "stopping the model servers this program started ({reason})"
        ));
        terminate(&live);
    }
    for e in &entries {
        clear_pid_if_match(&pid_path(&e.kind), e.pid);
    }
    let _ = fs::remove_file(owned_path());
    let _ = fs::remove_file(activity_path());
    Ok(())
}

fn loading_or_busy(entries: &[Owned]) -> bool {
    // A process that is up but not healthy yet is still loading the model. Once the
    // idle clock is older than the start timeout, a health failure is a wedge, not a boot.
    if activity_age() < START_TIMEOUT && entries.iter().any(|e| !health(&e.base)) {
        return true;
    }
    let Ok(client) = http_client() else {
        return false;
    };
    entries
        .iter()
        .any(|e| slots_processing(&client, &e.base) == Some(true))
}

fn touch_unlocked() {
    if read_owned().is_empty() {
        return;
    }
    let _ = fs::write(activity_path(), b"1");
}

fn activity_age() -> Duration {
    let path = if activity_path().exists() {
        activity_path()
    } else {
        owned_path()
    };
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .unwrap_or(Duration::ZERO)
}

fn remember_locked(kind: &str, pid: u32, base: &str) -> Result<()> {
    let mut entries = read_owned();
    entries.retain(|e| e.kind != kind && alive(e.pid));
    entries.push(Owned {
        kind: kind.to_string(),
        pid,
        base: base.to_string(),
    });
    entries.sort_by(|a, b| a.kind.cmp(&b.kind));
    write_owned(&entries)
}

fn forget_locked(kind: &str, pid: u32) {
    let mut entries = read_owned();
    let n = entries.len();
    entries.retain(|e| !(e.kind == kind && e.pid == pid));
    if entries.len() == n {
        return;
    }
    if entries.is_empty() {
        let _ = fs::remove_file(owned_path());
        let _ = fs::remove_file(activity_path());
    } else {
        let _ = write_owned(&entries);
    }
}

fn write_owned(entries: &[Owned]) -> Result<()> {
    fs::create_dir_all(log_dir())?;
    let mut text = String::new();
    for e in entries {
        text.push_str(&format!("{} {} {}\n", e.kind, e.pid, e.base));
    }
    fs::write(owned_path(), text)?;
    Ok(())
}

fn read_owned() -> Vec<Owned> {
    let Ok(text) = fs::read_to_string(owned_path()) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let kind = parts.next()?.to_string();
            let pid = parts.next()?.parse().ok()?;
            let base = parts.next()?.to_string();
            Some(Owned { kind, pid, base })
        })
        .collect()
}

fn live_pid(kind: &str) -> Option<u32> {
    read_pid(&pid_path(kind)).filter(|&pid| alive(pid))
}

fn read_pid(path: &Path) -> Option<u32> {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse().ok())
}

fn clear_pid_if_match(path: &Path, pid: u32) {
    if read_pid(path) == Some(pid) {
        let _ = fs::remove_file(path);
    }
}

fn pid_path(kind: &str) -> PathBuf {
    log_dir().join(format!("{kind}.pid"))
}

fn args_path(kind: &str) -> PathBuf {
    log_dir().join(format!("{kind}.args"))
}

fn owned_path() -> PathBuf {
    log_dir().join("model-servers.owned")
}

fn activity_path() -> PathBuf {
    log_dir().join("model-servers.activity")
}

fn watchdog_pid_path() -> PathBuf {
    log_dir().join("model-servers.watchdog")
}

fn model_path(kind: &ServerKind) -> PathBuf {
    match std::env::var(kind.model_env) {
        Ok(p) if !p.is_empty() => PathBuf::from(p),
        _ => crate::paths::models_root().join(kind.model_default),
    }
}

fn endpoint(url: &str) -> Result<Endpoint> {
    let trimmed = url.trim().trim_end_matches('/');
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed);
    let rest = rest.split('/').next().unwrap_or(rest);
    let (host, port) = if let Some(rest) = rest.strip_prefix('[') {
        let (host, after) = rest.split_once(']').context("bad url host")?;
        let port = after.trim_start_matches(':');
        (host.to_string(), if port.is_empty() { None } else { Some(port) })
    } else if let Some((host, port)) = rest.rsplit_once(':') {
        (host.to_string(), Some(port))
    } else {
        (rest.to_string(), None)
    };
    let port = match port {
        Some(p) => p.parse::<u16>().with_context(|| format!("bad port in {url}"))?,
        None => 80,
    };
    let local = matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1");
    Ok(Endpoint { host, port, local })
}

fn port_open(ep: &Endpoint) -> bool {
    let host = if ep.host == "localhost" {
        "127.0.0.1"
    } else {
        ep.host.as_str()
    };
    let Ok(ip) = host.parse::<IpAddr>() else {
        return false;
    };
    TcpStream::connect_timeout(&SocketAddr::new(ip, ep.port), Duration::from_millis(300)).is_ok()
}

fn health(base: &str) -> bool {
    let Ok(client) = http_client() else {
        return false;
    };
    let url = format!("{}/health", base.trim_end_matches('/'));
    client
        .get(url)
        .send()
        .is_ok_and(|r| r.status().is_success())
}

fn http_client() -> Result<reqwest::blocking::Client> {
    Ok(reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()?)
}

fn alive(pid: u32) -> bool {
    pid != 0 && unsafe { ffi::kill(pid as i32, 0) } == 0
}

fn signal(pid: u32, sig: i32) {
    unsafe { ffi::kill(pid as i32, sig) };
}

fn note(msg: &str) {
    tracing::info!("{msg}");
    let line = format!("{} {msg}\n", chrono::Local::now().format("%Y-%m-%d %H:%M:%S"));
    let dir = log_dir();
    let _ = fs::create_dir_all(&dir);
    let mut file = match OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("model-servers.log"))
    {
        Ok(f) => f,
        Err(_) => return,
    };
    let _ = file.write_all(line.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::{LlmSettings, endpoint};
    use crate::config::Config;

    #[test]
    fn llm_settings_flags_and_limits() {
        let cfg = Config::default();
        let s = LlmSettings::from_config(&cfg.llm);
        // The defaults reproduce the flags used before they were configurable.
        assert_eq!(s.args().join(" "), "-ngl 99 -c 16384 -np 2 -t 2");
        s.validate().unwrap();
        let q = LlmSettings {
            kv_cache: "q8_0".into(),
            ..s.clone()
        };
        assert!(q.args().join(" ").ends_with("-fa on -ctk q8_0 -ctv q8_0"));
        let bad_kv = LlmSettings {
            kv_cache: "q3".into(),
            ..s.clone()
        };
        assert!(bad_kv.validate().is_err());
        // 8192 over 2 slots leaves 4096 per slot, under what a digest needs.
        let small = LlmSettings {
            ctx_size: 8192,
            ..s.clone()
        };
        assert!(small.validate().is_err());
        assert!(LlmSettings { parallel: 0, ..s }.validate().is_err());
    }

    #[test]
    fn parses_local_and_remote_urls() {
        let e = endpoint("http://127.0.0.1:8080").unwrap();
        assert!(e.local);
        assert_eq!(e.host, "127.0.0.1");
        assert_eq!(e.port, 8080);
        let e = endpoint("http://localhost:8081/").unwrap();
        assert!(e.local);
        assert_eq!(e.host, "localhost");
        assert_eq!(e.port, 8081);
        let e = endpoint("http://[::1]:8080").unwrap();
        assert!(e.local);
        assert_eq!(e.host, "::1");
        assert_eq!(e.port, 8080);
        let e = endpoint("http://192.168.1.5:8080").unwrap();
        assert!(!e.local);
        assert_eq!(e.port, 8080);
    }
}
