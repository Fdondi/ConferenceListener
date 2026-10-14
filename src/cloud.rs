//! Claude (Anthropic Messages API) over raw HTTP: Rust has no official SDK.
//!
//! - The static system prefix (instructions + my profile) carries `cache_control`, so
//!   repeated calls in a session read it from the prompt cache.
//! - Output is constrained with `output_config.format` (JSON schema).
//! - Server-side fallback (`fallbacks: "default"`) retries a safety decline on another model.
//! - Every call is appended to `data/cloud-log.jsonl` (what was sent, what came back, cost);
//!   session calls are also logged in the session database and checked against its budget.
//!
//! Only text leaves the device: transcript excerpts, extracted items, the profile.

use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::config::{CloudConfig, Config};
use crate::llm::{JsonModel, parse_json_object};
use crate::store::{CloudCallRow, Store, now_rfc3339};

const API_VERSION: &str = "2023-06-01";
const FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";
const OAUTH_BETA: &str = "oauth-2025-04-20";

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
    if m.starts_with("claude-opus-5-5") {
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
    let (i, o, w, r) = prices(model);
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
    /// `Ok(None)` when cloud calls are disabled or no credentials are available.
    pub fn from_config(cfg: &Config) -> Result<Option<Self>> {
        if !cfg.cloud.enabled {
            return Ok(None);
        }
        let Some(auth) = find_auth() else {
            return Ok(None);
        };
        let base_url = std::env::var("ANTHROPIC_BASE_URL")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| cfg.cloud.base_url.clone());
        let log_path = cfg.storage.sessions_dir.parent().map_or_else(
            || PathBuf::from("cloud-log.jsonl"),
            |p| p.join("cloud-log.jsonl"),
        );
        Ok(Some(Self {
            http: reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(cfg.cloud.timeout_secs))
                .build()?,
            cfg: cfg.cloud.clone(),
            base_url,
            auth,
            log_path,
        }))
    }

    /// As `from_config`, but an error explaining what is missing.
    pub fn require(cfg: &Config) -> Result<Self> {
        if !cfg.cloud.enabled {
            bail!("cloud calls are disabled ([cloud] enabled = false)");
        }
        Self::from_config(cfg)?.context(
            "no Anthropic credentials: set ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN, or log in with `ant auth login`)",
        )
    }

    pub fn model(&self) -> &str {
        &self.cfg.model
    }

    pub fn config(&self) -> &CloudConfig {
        &self.cfg
    }

    /// Rough cost of a call before making it, for budget checks: full-price input plus a
    /// typical share of `max_tokens` as output (thinking included).
    pub fn estimate_usd(&self, input_chars: usize, max_tokens: u32) -> f64 {
        let (i, o, _, _) = prices(&self.cfg.model);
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
        let body = json!({
            "model": self.cfg.model,
            "max_tokens": max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user}],
            "output_config": {
                "effort": self.cfg.effort,
                "format": {"type": "json_schema", "schema": api_schema(schema)},
            },
            "fallbacks": "default",
        });
        let request_json = body.to_string();
        let result = self.send(&body);
        let (status_ok, resp_text, parsed) = match result {
            Ok((ok, text)) => {
                let v: Option<Value> = serde_json::from_str(&text).ok();
                (ok, text, v)
            }
            Err(e) => {
                self.log(purpose, &request_json, None, None, Some(&format!("{e:#}")));
                return Err(e);
            }
        };
        let v = parsed.unwrap_or(Value::Null);
        let usage: Usage = serde_json::from_value(v["usage"].clone()).unwrap_or_default();
        let model = v["model"].as_str().unwrap_or(&self.cfg.model).to_string();
        let cost = cost_usd(&model, &usage);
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
            let value = parse_json_object(&text).context("Claude's answer is not JSON")?;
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
                &request_json,
                Some(&r.response_text),
                Some((&model, &usage, cost)),
                None,
            ),
            Err(e) => self.log(
                purpose,
                &request_json,
                Some(&resp_text),
                Some((&model, &usage, cost)),
                Some(&format!("{e:#}")),
            ),
        }
        outcome.map_err(|e| e.context(format!("cloud call ({purpose})")))
    }

    /// POST /v1/messages; returns (HTTP success, body). Retries 429/5xx twice.
    fn send(&self, body: &Value) -> Result<(bool, String)> {
        let url = format!("{}/v1/messages", self.base_url.trim_end_matches('/'));
        let mut betas = vec![FALLBACK_BETA];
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
            let resp = req
                .header("anthropic-beta", betas.join(","))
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
        request: &str,
        response: Option<&str>,
        usage: Option<(&str, &Usage, f64)>,
        error: Option<&str>,
    ) {
        let entry = json!({
            "at": now_rfc3339(),
            "purpose": purpose,
            "model": usage.map(|u| u.0).unwrap_or(&self.cfg.model),
            "request": serde_json::from_str::<Value>(request).unwrap_or(Value::Null),
            "response": response,
            "usage": usage.map(|u| json!({
                "input_tokens": u.1.input_tokens,
                "output_tokens": u.1.output_tokens,
                "cache_read_input_tokens": u.1.cache_read_input_tokens,
                "cache_creation_input_tokens": u.1.cache_creation_input_tokens,
            })),
            "cost_usd": usage.map(|u| u.2).unwrap_or(0.0),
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
        format!("{} via {}", self.cfg.model, self.base_url)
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
    let (spent, _) = store.cloud_spend(None)?;
    let estimate = client.estimate_usd(system.len() + user.len(), max_tokens);
    let budget = client.cfg.session_budget_usd;
    if spent + estimate > budget {
        bail!(
            "session cloud budget reached: ${spent:.3} spent, next call ~${estimate:.3}, budget ${budget:.2} ([cloud] session_budget_usd)"
        );
    }
    let result = client.call(purpose, system, user, schema, max_tokens);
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
            model: client.cfg.model.clone(),
            request_json: json!({"system": system, "user": user}).to_string(),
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
}
