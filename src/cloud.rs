//! Claude (Anthropic Messages API) over raw HTTP: Rust has no official SDK.
//!
//! - The static system prefix (instructions + my profile) carries `cache_control`, so
//!   repeated calls in a session read it from the prompt cache.
//! - Output is constrained with `output_config.format` (JSON schema).
//! - Server-side fallback (`fallbacks: "default"`) retries a safety decline on another model
//!   (not on Haiku, which has none).
//! - Model and effort are what the user picked in the web UI header (`data/cloud-choice.json`),
//!   read on every call so long-lived clients follow a change; `[cloud]` is the default. The
//!   same picker can switch Claude off in favour of the local LLM.
//! - Every call is appended to `data/cloud-log.jsonl` (what was sent, what came back, cost);
//!   session calls are also logged in the session database and checked against its budget.
//!
//! Only text leaves the device: transcript excerpts, extracted items, the profile.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::{CloudConfig, Config};
use crate::llm::{JsonModel, parse_json_object};
use crate::store::{CloudCallRow, Store, now_rfc3339};

const API_VERSION: &str = "2023-06-01";
const FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";
const OAUTH_BETA: &str = "oauth-2025-04-20";

/// The models offered in the web UI: (id, label).
pub const MODELS: &[(&str, &str)] = &[
    ("claude-haiku-5-5", "Claude Haiku 5.5"),
    ("claude-sonnet-5-5", "Claude Sonnet 5.5"),
    ("claude-opus-5-5", "Claude Opus 5.5"),
];
pub const EFFORTS: &[&str] = &["low", "medium", "high", "xhigh", "max"];

/// Spend of every Claude call since this process started, in micro-dollars.
static PROCESS_SPEND: AtomicU64 = AtomicU64::new(0);

/// USD spent on Claude since `tl` started (all sessions, priming included).
pub fn process_spend_usd() -> f64 {
    PROCESS_SPEND.load(Ordering::Relaxed) as f64 / 1e6
}

/// Which model answers: Claude (`provider = "claude"`, with `model` and `effort`) or the
/// local LLM (`provider = "local"`: no cloud calls at all).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub provider: String,
    pub model: String,
    pub effort: String,
}

impl Choice {
    pub fn is_local(&self) -> bool {
        self.provider == "local"
    }

    fn default_for(cfg: &CloudConfig) -> Self {
        Self {
            provider: "claude".into(),
            model: cfg.model.clone(),
            effort: cfg.effort.clone(),
        }
    }
}

/// `data/`: next to the sessions directory (holds the cloud log and the model choice).
pub(crate) fn data_dir(cfg: &Config) -> PathBuf {
    cfg.storage
        .sessions_dir
        .parent()
        .map_or_else(PathBuf::new, Path::to_path_buf)
}

fn read_choice(path: &Path) -> Option<Choice> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

/// The current choice: the one saved from the web UI, or the `[cloud]` config.
pub fn choice(cfg: &Config) -> Choice {
    read_choice(&data_dir(cfg).join("cloud-choice.json"))
        .unwrap_or_else(|| Choice::default_for(&cfg.cloud))
}

/// Save the choice; every client (also in a running session) uses it from its next call.
pub fn set_choice(cfg: &Config, c: &Choice) -> Result<()> {
    if !matches!(c.provider.as_str(), "claude" | "local") {
        bail!("unknown provider {:?} (claude | local)", c.provider);
    }
    if !MODELS.iter().any(|(id, _)| *id == c.model) && c.model != cfg.cloud.model {
        bail!("unknown model {:?}", c.model);
    }
    if !EFFORTS.contains(&c.effort.as_str()) {
        bail!("unknown effort {:?} ({})", c.effort, EFFORTS.join(" | "));
    }
    let dir = data_dir(cfg);
    if !dir.as_os_str().is_empty() {
        std::fs::create_dir_all(&dir)?;
    }
    std::fs::write(dir.join("cloud-choice.json"), serde_json::to_string_pretty(c)?)?;
    tracing::info!(
        "model choice: {}",
        if c.is_local() {
            "local LLM".to_string()
        } else {
            format!("{} at effort {}", c.model, c.effort)
        }
    );
    Ok(())
}

/// True when `e` comes from not reaching the API at all (offline, DNS, timeout), as
/// opposed to an answer from it: the cue to fall back on the local LLM.
pub fn is_unreachable(e: &anyhow::Error) -> bool {
    e.chain().any(|c| {
        c.downcast_ref::<reqwest::Error>()
            .is_some_and(|r| r.is_connect() || r.is_timeout() || r.is_request())
    })
}

/// Run a post-session step (finalize, questions) on Claude when it is wanted (`use_cloud`)
/// and chosen, else on the local LLM. The local LLM also stands in, with a warning for
/// the user, when there are no credentials or the API cannot be reached; any other cloud
/// error is returned as is.
pub fn with_fallback<T>(
    cfg: &Config,
    use_cloud: bool,
    cloud: impl FnOnce(&CloudClient) -> Result<T>,
    local: impl FnOnce() -> Result<T>,
) -> Result<(T, Option<String>)> {
    if !use_cloud || !cfg.cloud.enabled || choice(cfg).is_local() {
        return Ok((local()?, None));
    }
    let warning = match CloudClient::from_config(cfg)? {
        Some(c) => match cloud(&c) {
            Ok(v) => return Ok((v, None)),
            Err(e) if is_unreachable(&e) => format!(
                "Claude is unreachable ({}); the local model answered instead",
                e.root_cause()
            ),
            Err(e) => return Err(e),
        },
        None => "no Anthropic credentials (set ANTHROPIC_API_KEY in .env); the local model \
                 answered instead"
            .to_string(),
    };
    tracing::warn!("{warning}");
    Ok((local()?, Some(warning)))
}

/// Haiku has no server-side refusal fallback; the other current models do.
fn has_server_fallback(model: &str) -> bool {
    !model.contains("haiku")
}

#[derive(Debug, Clone)]
enum Auth {
    ApiKey(String),
    Bearer(String),
}

pub struct CloudClient {
    http: reqwest::blocking::Client,
    cfg: CloudConfig,
    base_url: String,
    auth: Auth,
    log_path: PathBuf,
    choice_path: PathBuf,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub cache_creation_input_tokens: u64,
    #[serde(default)]
    pub cache_read_input_tokens: u64,
}

#[derive(Debug, Clone)]
pub struct CloudReply {
    pub value: Value,
    pub model: String,
    pub usage: Usage,
    pub cost_usd: f64,
    pub request_json: String,
    pub response_text: String,
}

/// USD per million tokens: (input, output, 5-minute cache write, cache read).
pub fn prices(model: &str) -> (f64, f64, f64, f64) {
    let m = model.trim_start_matches("anthropic.");
    if m.starts_with("claude-haiku-5") {
        (0.10, 0.50, 0.125, 0.01)
    } else if m.starts_with("claude-opus-5-5") {
        (4.0, 20.0, 5.0, 0.20)
    } else if m.starts_with("claude-opus") {
        (5.0, 25.0, 6.25, 0.50)
    } else if m.starts_with("claude-fable") || m.starts_with("claude-mythos") {
        (10.0, 50.0, 12.5, 0.25)
    } else if m.starts_with("claude-sonnet-5") {
        (2.0, 10.0, 2.5, 0.20)
    } else if m.starts_with("claude-sonnet") {
        (3.0, 15.0, 3.75, 0.30)
    } else if m.starts_with("claude-haiku") {
        (1.0, 5.0, 1.25, 0.10)
    } else {
        (4.0, 20.0, 5.0, 0.20)
    }
}

pub fn cost_usd(model: &str, u: &Usage) -> f64 {
    let (mut i, mut o, mut w, mut r) = prices(model);
    // Haiku 5.5 has a second rate card, 5× the first, for prompts over 100K tokens.
    let prompt = u.input_tokens + u.cache_creation_input_tokens + u.cache_read_input_tokens;
    if model.trim_start_matches("anthropic.").starts_with("claude-haiku-5") && prompt > 100_000 {
        (i, o, w, r) = (i * 5.0, o * 5.0, w * 5.0, r * 5.0);
    }
    (u.input_tokens as f64 * i
        + u.output_tokens as f64 * o
        + u.cache_creation_input_tokens as f64 * w
        + u.cache_read_input_tokens as f64 * r)
        / 1e6
}

/// Remove JSON-schema keywords the API's structured outputs do not accept (the local
/// grammar uses them as generation caps).
pub fn api_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(m) => Value::Object(
            m.iter()
                .filter(|(k, _)| {
                    !matches!(
                        k.as_str(),
                        "maxLength" | "minLength" | "maxItems" | "minItems" | "minimum" | "maximum"
                    )
                })
                .map(|(k, v)| (k.clone(), api_schema(v)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(api_schema).collect()),
        v => v.clone(),
    }
}

impl CloudClient {
    /// `Ok(None)` when cloud calls are disabled, the local model is chosen, or no
    /// credentials are available.
    pub fn from_config(cfg: &Config) -> Result<Option<Self>> {
        if !cfg.cloud.enabled || choice(cfg).is_local() {
            return Ok(None);
        }
        Self::build(cfg)
    }

    /// As `from_config`, but ignores the local-model choice: for calls that must go
    /// to the cloud when it is reachable (the finalize pass). The local LLM is only
    /// a last resort there — its context is too small for the full transcript.
    pub fn from_config_force_cloud(cfg: &Config) -> Result<Option<Self>> {
        if !cfg.cloud.enabled {
            return Ok(None);
        }
        Self::build(cfg)
    }

    fn build(cfg: &Config) -> Result<Option<Self>> {
        let Some(auth) = find_auth() else {
            return Ok(None);
        };
        let base_url = std::env::var("ANTHROPIC_BASE_URL")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| cfg.cloud.base_url.clone());
        Ok(Some(Self {
            http: reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(cfg.cloud.timeout_secs))
                .build()?,
            cfg: cfg.cloud.clone(),
            base_url,
            auth,
            log_path: data_dir(cfg).join("cloud-log.jsonl"),
            choice_path: data_dir(cfg).join("cloud-choice.json"),
        }))
    }

    /// True when Anthropic credentials are available (whatever the current choice).
    pub fn has_credentials() -> bool {
        find_auth().is_some()
    }

    /// As `from_config`, but an error explaining what is missing.
    pub fn require(cfg: &Config) -> Result<Self> {
        if !cfg.cloud.enabled {
            bail!("cloud calls are disabled ([cloud] enabled = false)");
        }
        if choice(cfg).is_local() {
            bail!("Claude is switched off: the local model is selected (web UI header)");
        }
        Self::from_config(cfg)?.context(
            "no Anthropic credentials: set ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN, or log in with `ant auth login`)",
        )
    }

    /// Model and effort for the next call (the saved choice, else the config).
    pub fn effective(&self) -> Choice {
        read_choice(&self.choice_path).unwrap_or_else(|| Choice::default_for(&self.cfg))
    }

    pub fn model(&self) -> String {
        self.effective().model
    }

    pub fn config(&self) -> &CloudConfig {
        &self.cfg
    }

    /// Rough cost of a call before making it, for budget checks: full-price input plus a
    /// typical share of `max_tokens` as output (thinking included).
    pub fn estimate_usd(&self, input_chars: usize, max_tokens: u32) -> f64 {
        let (i, o, _, _) = prices(&self.model());
        let input_tokens = input_chars as f64 / 3.5;
        (input_tokens * i + 0.3 * max_tokens as f64 * o) / 1e6
    }

    /// One structured call. `system` is the static, cached prefix; `user` the request.
    pub fn call(
        &self,
        purpose: &str,
        system: &str,
        user: &str,
        schema: &Value,
        max_tokens: u32,
    ) -> Result<CloudReply> {
        let messages = [json!({"role": "user", "content": user})];
        self.exchange(purpose, system, &messages, Some(schema), max_tokens)
    }

    /// A conversation answered in plain text (`value` is the answer as a JSON string).
    /// `messages` alternate user / assistant and end with the user's turn.
    pub fn chat(
        &self,
        purpose: &str,
        system: &str,
        messages: &[Value],
        max_tokens: u32,
    ) -> Result<CloudReply> {
        self.exchange(purpose, system, messages, None, max_tokens)
    }

    /// One request: JSON matching `schema` when given, else plain text.
    fn exchange(
        &self,
        purpose: &str,
        system: &str,
        messages: &[Value],
        schema: Option<&Value>,
        max_tokens: u32,
    ) -> Result<CloudReply> {
        let choice = self.effective();
        if choice.is_local() {
            bail!("Claude is switched off: the local model is selected");
        }
        let mut output_config = json!({"effort": choice.effort});
        if let Some(schema) = schema {
            output_config["format"] = json!({"type": "json_schema", "schema": api_schema(schema)});
        }
        let mut body = json!({
            "model": choice.model,
            "max_tokens": max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
            "output_config": output_config,
        });
        let fallback = has_server_fallback(&choice.model);
        if fallback {
            body["fallbacks"] = json!("default");
        }
        let request_json = body.to_string();
        let result = self.send(&body, fallback);
        let (status_ok, resp_text, parsed) = match result {
            Ok((ok, text)) => {
                let v: Option<Value> = serde_json::from_str(&text).ok();
                (ok, text, v)
            }
            Err(e) => {
                self.log(purpose, &choice.model, &request_json, None, None, Some(&format!("{e:#}")));
                return Err(e);
            }
        };
        let v = parsed.unwrap_or(Value::Null);
        let usage: Usage = serde_json::from_value(v["usage"].clone()).unwrap_or_default();
        let model = v["model"].as_str().unwrap_or(&choice.model).to_string();
        let cost = cost_usd(&model, &usage);
        PROCESS_SPEND.fetch_add((cost * 1e6).round() as u64, Ordering::Relaxed);
        let outcome = (|| -> Result<CloudReply> {
            if !status_ok {
                bail!(
                    "Claude API error: {}",
                    v["error"]["message"].as_str().unwrap_or(&resp_text)
                );
            }
            match v["stop_reason"].as_str().unwrap_or("") {
                "refusal" => bail!(
                    "Claude declined the request ({})",
                    v["stop_details"]["category"]
                        .as_str()
                        .unwrap_or("no category")
                ),
                "max_tokens" => bail!("Claude's answer was cut at max_tokens ({max_tokens})"),
                _ => {}
            }
            let text: String = v["content"]
                .as_array()
                .map(|blocks| {
                    blocks
                        .iter()
                        .filter(|b| b["type"] == "text")
                        .filter_map(|b| b["text"].as_str())
                        .collect()
                })
                .unwrap_or_default();
            let value = match schema {
                Some(_) => parse_json_object(&text).context("Claude's answer is not JSON")?,
                None if text.trim().is_empty() => bail!("Claude's answer is empty"),
                None => Value::String(text.trim().to_string()),
            };
            Ok(CloudReply {
                value,
                model: model.clone(),
                usage: usage.clone(),
                cost_usd: cost,
                request_json: request_json.clone(),
                response_text: text,
            })
        })();
        match &outcome {
            Ok(r) => self.log(
                purpose,
                &model,
                &request_json,
                Some(&r.response_text),
                Some((&usage, cost)),
                None,
            ),
            Err(e) => self.log(
                purpose,
                &model,
                &request_json,
                Some(&resp_text),
                Some((&usage, cost)),
                Some(&format!("{e:#}")),
            ),
        }
        outcome.map_err(|e| e.context(format!("cloud call ({purpose})")))
    }

    /// POST /v1/messages; returns (HTTP success, body). Retries 429/5xx twice.
    fn send(&self, body: &Value, fallback: bool) -> Result<(bool, String)> {
        let url = format!("{}/v1/messages", self.base_url.trim_end_matches('/'));
        let mut betas = if fallback { vec![FALLBACK_BETA] } else { vec![] };
        let mut attempt = 0;
        loop {
            let mut req = self
                .http
                .post(&url)
                .header("anthropic-version", API_VERSION)
                .header("content-type", "application/json");
            req = match &self.auth {
                Auth::ApiKey(k) => req.header("x-api-key", k),
                Auth::Bearer(t) => {
                    if !betas.contains(&OAUTH_BETA) {
                        betas.push(OAUTH_BETA);
                    }
                    req.bearer_auth(t)
                }
            };
            if !betas.is_empty() {
                req = req.header("anthropic-beta", betas.join(","));
            }
            let resp = req
                .body(body.to_string())
                .send()
                .with_context(|| format!("calling {url}"))?;
            let status = resp.status();
            let text = resp.text().unwrap_or_default();
            let retryable = status.as_u16() == 429 || status.is_server_error();
            if retryable && attempt < 2 {
                attempt += 1;
                std::thread::sleep(Duration::from_secs(2u64.pow(attempt)));
                continue;
            }
            return Ok((status.is_success(), text));
        }
    }

    fn log(
        &self,
        purpose: &str,
        model: &str,
        request: &str,
        response: Option<&str>,
        usage: Option<(&Usage, f64)>,
        error: Option<&str>,
    ) {
        let entry = json!({
            "at": now_rfc3339(),
            "purpose": purpose,
            "model": model,
            "request": serde_json::from_str::<Value>(request).unwrap_or(Value::Null),
            "response": response,
            "usage": usage.map(|u| json!({
                "input_tokens": u.0.input_tokens,
                "output_tokens": u.0.output_tokens,
                "cache_read_input_tokens": u.0.cache_read_input_tokens,
                "cache_creation_input_tokens": u.0.cache_creation_input_tokens,
            })),
            "cost_usd": usage.map(|u| u.1).unwrap_or(0.0),
            "error": error,
        });
        let write = || -> Result<()> {
            if let Some(dir) = self.log_path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.log_path)?;
            writeln!(f, "{entry}")?;
            Ok(())
        };
        if let Err(e) = write() {
            tracing::warn!("could not write {}: {e:#}", self.log_path.display());
        }
    }
}

impl JsonModel for CloudClient {
    fn json(
        &self,
        purpose: &str,
        system: &str,
        user: &str,
        schema: &Value,
        max_tokens: u32,
    ) -> Result<Value> {
        let r = self.call(
            purpose,
            system,
            user,
            schema,
            max_tokens.max(self.cfg.max_tokens),
        )?;
        tracing::info!("{purpose}: ${:.4} ({})", r.cost_usd, r.model);
        Ok(r.value)
    }

    fn describe(&self) -> String {
        format!("{} via {}", self.model(), self.base_url)
    }

    fn max_input_chars(&self) -> usize {
        400_000
    }
}

/// A session call: checks the session budget first and logs the call in the session.
pub fn session_call(
    client: &CloudClient,
    store: &Store,
    purpose: &str,
    system: &str,
    user: &str,
    schema: &Value,
    max_tokens: u32,
) -> Result<CloudReply> {
    let messages = [json!({"role": "user", "content": user})];
    session_exchange(client, store, purpose, system, &messages, Some(schema), max_tokens)
}

/// `CloudClient::chat` as a session call (budget check, logged in the session).
pub fn session_chat(
    client: &CloudClient,
    store: &Store,
    purpose: &str,
    system: &str,
    messages: &[Value],
    max_tokens: u32,
) -> Result<CloudReply> {
    session_exchange(client, store, purpose, system, messages, None, max_tokens)
}

fn session_exchange(
    client: &CloudClient,
    store: &Store,
    purpose: &str,
    system: &str,
    messages: &[Value],
    schema: Option<&Value>,
    max_tokens: u32,
) -> Result<CloudReply> {
    let (spent, _) = store.cloud_spend(None)?;
    let input_chars = system.len() + messages.iter().map(|m| m.to_string().len()).sum::<usize>();
    let estimate = client.estimate_usd(input_chars, max_tokens);
    let budget = client.cfg.session_budget_usd;
    if spent + estimate > budget {
        bail!(
            "session cloud budget reached: ${spent:.3} spent, next call ~${estimate:.3}, budget ${budget:.2} ([cloud] session_budget_usd)"
        );
    }
    let result = client.exchange(purpose, system, messages, schema, max_tokens);
    let row = match &result {
        Ok(r) => CloudCallRow {
            at: now_rfc3339(),
            purpose: purpose.into(),
            model: r.model.clone(),
            request_json: r.request_json.clone(),
            response_text: Some(r.response_text.clone()),
            input_tokens: r.usage.input_tokens,
            output_tokens: r.usage.output_tokens,
            cache_read: r.usage.cache_read_input_tokens,
            cache_write: r.usage.cache_creation_input_tokens,
            cost_usd: r.cost_usd,
            ok: true,
            ..Default::default()
        },
        Err(e) => CloudCallRow {
            at: now_rfc3339(),
            purpose: purpose.into(),
            model: client.model(),
            request_json: json!({"system": system, "messages": messages}).to_string(),
            ok: false,
            error: Some(format!("{e:#}")),
            ..Default::default()
        },
    };
    store.log_cloud_call(&row)?;
    if let Ok(r) = &result {
        tracing::info!(
            "cloud {purpose}: ${:.4} (in {} + cache read {} / write {}, out {})",
            r.cost_usd,
            r.usage.input_tokens,
            r.usage.cache_read_input_tokens,
            r.usage.cache_creation_input_tokens,
            r.usage.output_tokens
        );
    }
    result
}

/// API key, OAuth token, or the `ant` CLI's active profile.
fn find_auth() -> Option<Auth> {
    if let Ok(k) = std::env::var("ANTHROPIC_API_KEY")
        && !k.trim().is_empty()
    {
        return Some(Auth::ApiKey(k.trim().to_string()));
    }
    if let Ok(t) = std::env::var("ANTHROPIC_AUTH_TOKEN")
        && !t.trim().is_empty()
    {
        return Some(Auth::Bearer(t.trim().to_string()));
    }
    let out = Command::new("ant")
        .args(["auth", "print-credentials", "--access-token"])
        .output()
        .ok()?;
    let token = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (out.status.success() && !token.is_empty()).then_some(Auth::Bearer(token))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// A one-shot-per-request fake of the Messages API. Returns the base URL and the
    /// captured request bodies.
    pub fn mock_api(responses: Vec<Value>) -> (String, Arc<Mutex<Vec<Value>>>) {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let url = format!("http://{}", server.server_addr().to_ip().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        std::thread::spawn(move || {
            for resp in responses {
                let Ok(mut req) = server.recv() else { return };
                let mut body = String::new();
                req.as_reader().read_to_string(&mut body).unwrap();
                let mut v: Value = serde_json::from_str(&body).unwrap();
                v["_headers"] = json!(
                    req.headers()
                        .iter()
                        .map(|h| format!("{}: {}", h.field, h.value))
                        .collect::<Vec<_>>()
                );
                seen2.lock().unwrap().push(v);
                let _ = req.respond(tiny_http::Response::from_string(resp.to_string()));
            }
        });
        (url, seen)
    }

    pub fn reply(json_text: &str) -> Value {
        json!({
            "id": "msg_1", "type": "message", "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "x"},
                {"type": "text", "text": json_text}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1000, "output_tokens": 500,
                      "cache_creation_input_tokens": 2000, "cache_read_input_tokens": 0}
        })
    }

    pub fn client_for(url: &str, dir: &std::path::Path) -> CloudClient {
        CloudClient {
            http: reqwest::blocking::Client::new(),
            cfg: CloudConfig::default(),
            base_url: url.into(),
            auth: Auth::ApiKey("test-key".into()),
            log_path: dir.join("cloud-log.jsonl"),
            choice_path: dir.join("cloud-choice.json"),
        }
    }

    #[test]
    fn request_shape_cost_and_log() {
        let dir = tempfile::tempdir().unwrap();
        let (url, seen) = mock_api(vec![reply(r#"{"answer": "ok"}"#)]);
        let c = client_for(&url, dir.path());
        let schema = json!({"type": "object", "properties": {"answer": {"type": "string", "maxLength": 9}},
                            "required": ["answer"], "additionalProperties": false});
        let r = c.call("test", "SYSTEM", "hello", &schema, 1000).unwrap();
        assert_eq!(r.value["answer"], "ok");
        // 1000×4 + 500×20 + 2000×5 per million
        assert!((r.cost_usd - 0.024).abs() < 1e-9, "{}", r.cost_usd);
        let req = &seen.lock().unwrap()[0];
        assert_eq!(req["model"], "claude-opus-5-5");
        assert_eq!(req["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(req["output_config"]["format"]["type"], "json_schema");
        assert!(
            req["output_config"]["format"]["schema"]["properties"]["answer"]
                .get("maxLength")
                .is_none()
        );
        assert_eq!(req["fallbacks"], "default");
        let headers = req["_headers"].to_string().to_lowercase();
        assert!(headers.contains("x-api-key: test-key"));
        assert!(headers.contains("anthropic-beta: server-side-fallback-2026-07-01"));
        let log = std::fs::read_to_string(dir.path().join("cloud-log.jsonl")).unwrap();
        assert!(log.contains("\"purpose\":\"test\"") && log.contains("hello"));
    }

    #[test]
    fn refusal_is_an_error_and_budget_is_enforced() {
        let dir = tempfile::tempdir().unwrap();
        let mut refusal = reply("");
        refusal["stop_reason"] = json!("refusal");
        refusal["stop_details"] = json!({"type": "refusal", "category": "cyber"});
        let (url, _) = mock_api(vec![refusal]);
        let mut c = client_for(&url, dir.path());
        let store = Store::create_in_memory(&crate::store::tests::meta()).unwrap();
        let schema = json!({"type": "object"});
        let e = session_call(&c, &store, "t", "s", "u", &schema, 100).unwrap_err();
        assert!(format!("{e:#}").contains("declined"));
        assert_eq!(
            store.cloud_calls().unwrap().len(),
            1,
            "failed call is logged"
        );
        c.cfg.session_budget_usd = 0.0;
        let e = session_call(&c, &store, "t", "s", "u", &schema, 100).unwrap_err();
        assert!(e.to_string().contains("budget"));
    }

    #[test]
    fn choice_sets_model_and_effort_and_haiku_has_no_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let (url, seen) = mock_api(vec![reply("Plain answer.")]);
        let c = client_for(&url, dir.path());
        let choice = dir.path().join("cloud-choice.json");
        std::fs::write(
            &choice,
            r#"{"provider": "claude", "model": "claude-haiku-5-5", "effort": "low"}"#,
        )
        .unwrap();
        let msgs = [json!({"role": "user", "content": "why?"})];
        let r = c.chat("ask", "SYSTEM", &msgs, 1000).unwrap();
        assert_eq!(r.value, "Plain answer.");
        let req = &seen.lock().unwrap()[0];
        assert_eq!(req["model"], "claude-haiku-5-5");
        assert_eq!(req["output_config"]["effort"], "low");
        assert!(req["output_config"].get("format").is_none());
        assert!(req.get("fallbacks").is_none());
        assert!(!req["_headers"].to_string().contains("server-side-fallback"));
        std::fs::write(
            &choice,
            r#"{"provider": "local", "model": "claude-haiku-5-5", "effort": "low"}"#,
        )
        .unwrap();
        assert!(c.chat("ask", "SYSTEM", &msgs, 1000).is_err());
    }

    #[test]
    fn haiku_long_prompts_cost_more_and_offline_is_unreachable() {
        let short = Usage {
            input_tokens: 100_000,
            ..Default::default()
        };
        let long = Usage {
            input_tokens: 200_000,
            ..Default::default()
        };
        assert!((cost_usd("claude-haiku-5-5", &short) - 0.01).abs() < 1e-9);
        assert!((cost_usd("claude-haiku-5-5", &long) - 0.1).abs() < 1e-9);
        let dir = tempfile::tempdir().unwrap();
        let c = client_for("http://127.0.0.1:1", dir.path());
        let e = c.call("t", "s", "u", &json!({"type": "object"}), 10).unwrap_err();
        assert!(is_unreachable(&e), "{e:#}");
    }
}
