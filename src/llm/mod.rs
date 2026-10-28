//! Local LLM access through llama-server's OpenAI-compatible chat endpoint, with
//! JSON-schema-constrained output.

pub mod digest;
pub mod extract;

use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::config::LlmConfig;

pub struct LlamaClient {
    http: reqwest::blocking::Client,
    cfg: LlmConfig,
}

/// Generation timings reported by llama-server.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Timings {
    #[serde(default)]
    pub prompt_n: u64,
    #[serde(default)]
    pub prompt_ms: f64,
    #[serde(default)]
    pub predicted_n: u64,
    #[serde(default)]
    pub predicted_ms: f64,
    #[serde(default)]
    pub predicted_per_second: f64,
    /// Prompt tokens reused from the KV cache.
    #[serde(default)]
    pub cache_n: u64,
}

#[derive(Debug, Clone)]
pub struct Completion {
    pub content: String,
    /// `stop`, or `length` when `max_tokens` cut the output short.
    pub finish_reason: String,
    pub timings: Timings,
}

impl LlamaClient {
    pub fn new(cfg: &LlmConfig) -> Result<Self> {
        let http = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(cfg.timeout_secs))
            .build()?;
        Ok(Self {
            http,
            cfg: cfg.clone(),
        })
    }

    /// Start llama-server if needed and connect; an error naming the URL when it is down.
    pub fn connect(cfg: &LlmConfig) -> Result<Self> {
        crate::model_servers::ensure_llm()?;
        let c = Self::new(cfg)?;
        if !c.healthy() {
            bail!(
                "llama-server is not reachable at {}; start it with scripts/start-servers.sh",
                cfg.url
            );
        }
        Ok(c)
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.cfg.url.trim_end_matches('/'))
    }

    /// True when llama-server answers its health check.
    pub fn healthy(&self) -> bool {
        self.http
            .get(self.url("/health"))
            .timeout(Duration::from_secs(3))
            .send()
            .is_ok_and(|r| r.status().is_success())
    }

    /// Name of the model llama-server reports, if any.
    pub fn served_model(&self) -> Option<String> {
        let v: Value = self
            .http
            .get(self.url("/v1/models"))
            .send()
            .ok()?
            .json()
            .ok()?;
        let id = v["data"][0]["id"].as_str()?;
        Some(
            std::path::Path::new(id)
                .file_stem()
                .map_or(id.to_string(), |s| s.to_string_lossy().into_owned()),
        )
    }

    /// One chat completion whose output is constrained to `schema`.
    pub fn complete_json(&self, system: &str, user: &str, schema: &Value) -> Result<Completion> {
        self.complete_json_max(system, user, schema, self.cfg.max_tokens)
    }

    /// As `complete_json`, with an explicit output cap.
    pub fn complete_json_max(
        &self,
        system: &str,
        user: &str,
        schema: &Value,
        max_tokens: u32,
    ) -> Result<Completion> {
        crate::model_servers::ensure_llm()?;
        crate::model_servers::touch_activity();
        // A settings restart from the web UI waits until this request is done.
        let _in_flight = crate::model_servers::request();
        let body = json!({
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.cfg.temperature,
            "max_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "extraction", "strict": true, "schema": schema},
            },
            // Keep the static system prefix in llama-server's KV cache between windows.
            "cache_prompt": true,
            // Qwen3 hybrid models: no reasoning preamble inside the JSON budget.
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let resp = self
            .http
            .post(self.url("/v1/chat/completions"))
            .json(&body)
            .send()
            .with_context(|| {
                format!("calling llama-server at {} (is it running?)", self.cfg.url)
            })?;
        let status = resp.status();
        let v: Value = resp.json().context("decoding llama-server response")?;
        if !status.is_success() {
            bail!("llama-server returned {status}: {v}");
        }
        let content = v["choices"][0]["message"]["content"]
            .as_str()
            .context("llama-server response has no message content")?
            .to_string();
        let finish_reason = v["choices"][0]["finish_reason"]
            .as_str()
            .unwrap_or("")
            .to_string();
        let timings = serde_json::from_value(v["timings"].clone()).unwrap_or_default();
        crate::model_servers::touch_activity();
        Ok(Completion {
            content,
            finish_reason,
            timings,
        })
    }
}

/// A model that answers with JSON matching a schema: the local LLM, or Claude (see
/// `cloud`). Lets priming and profile distillation run on either.
pub trait JsonModel {
    /// `purpose` labels the call in logs.
    fn json(
        &self,
        purpose: &str,
        system: &str,
        user: &str,
        schema: &Value,
        max_tokens: u32,
    ) -> Result<Value>;
    fn describe(&self) -> String;
    /// Characters of input it can take in one call.
    fn max_input_chars(&self) -> usize;
}

impl JsonModel for LlamaClient {
    fn json(
        &self,
        purpose: &str,
        system: &str,
        user: &str,
        schema: &Value,
        max_tokens: u32,
    ) -> Result<Value> {
        let attempt = || -> Result<Value> {
            let c = self.complete_json_max(system, user, schema, max_tokens)?;
            if c.finish_reason == "length" {
                bail!("{purpose}: output truncated at {max_tokens} tokens");
            }
            parse_json_object(&c.content)
        };
        attempt().or_else(|e| {
            tracing::warn!("{purpose} failed, retrying once: {e:#}");
            attempt()
        })
    }

    fn describe(&self) -> String {
        format!("local LLM at {}", self.cfg.url)
    }

    fn max_input_chars(&self) -> usize {
        // ~4 chars per token; leave room for instructions and output in an 8k slot.
        16_000
    }
}

/// The first `{…}` object in `content` (tolerates code fences and stray prose).
pub fn parse_json_object(content: &str) -> Result<Value> {
    let start = content
        .find('{')
        .context("no JSON object in model output")?;
    let end = content
        .rfind('}')
        .context("no JSON object in model output")?;
    serde_json::from_str(&content[start..=end]).context("model output is not valid JSON")
}
