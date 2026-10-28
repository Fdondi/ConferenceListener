//! Text embeddings from a local llama-server started with `--embedding`
//! (Qwen3-Embedding-0.6B by default: multilingual, instruction-aware, last-token pooling).
//! Vectors are L2-normalised, so cosine similarity is a dot product.

use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::config::EmbedConfig;

const BATCH: usize = 16;

pub struct EmbedClient {
    http: reqwest::blocking::Client,
    cfg: EmbedConfig,
}

impl EmbedClient {
    pub fn new(cfg: &EmbedConfig) -> Result<Self> {
        Ok(Self {
            http: reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(cfg.timeout_secs))
                .build()?,
            cfg: cfg.clone(),
        })
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.cfg.url.trim_end_matches('/'))
    }

    pub fn healthy(&self) -> bool {
        self.http
            .get(self.url("/health"))
            .timeout(Duration::from_secs(3))
            .send()
            .is_ok_and(|r| r.status().is_success())
    }

    /// Connect, or explain how to start the server.
    pub fn connect(cfg: &EmbedConfig) -> Result<Self> {
        crate::model_servers::ensure_embed()?;
        let c = Self::new(cfg)?;
        if !c.healthy() {
            bail!(
                "embedding server not reachable at {} (start it with scripts/start-servers.sh)",
                cfg.url
            );
        }
        Ok(c)
    }

    /// Embed documents (profile themes, corpus chunks) as they are.
    pub fn embed_docs(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed(texts)
    }

    /// Embed queries (talk statements), prefixed with the configured instruction.
    pub fn embed_queries(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if self.cfg.query_instruction.is_empty() {
            return self.embed(texts);
        }
        let wrapped: Vec<String> = texts
            .iter()
            .map(|t| format!("Instruct: {}\nQuery: {t}", self.cfg.query_instruction))
            .collect();
        self.embed(&wrapped)
    }

    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        crate::model_servers::ensure_embed()?;
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(BATCH) {
            crate::model_servers::touch_activity();
            let resp = self
                .http
                .post(self.url("/v1/embeddings"))
                .json(&json!({ "input": batch }))
                .send()
                .with_context(|| format!("calling embedding server at {}", self.cfg.url))?;
            let status = resp.status();
            let v: Value = resp.json().context("decoding embedding response")?;
            if !status.is_success() {
                bail!("embedding server returned {status}: {v}");
            }
            let data = v["data"]
                .as_array()
                .context("embedding response has no data")?;
            if data.len() != batch.len() {
                bail!("asked for {} embeddings, got {}", batch.len(), data.len());
            }
            // Results carry an index; do not rely on order.
            let mut rows: Vec<(usize, Vec<f32>)> = data
                .iter()
                .map(|d| -> Result<(usize, Vec<f32>)> {
                    let idx = d["index"].as_u64().unwrap_or(0) as usize;
                    let e = d["embedding"]
                        .as_array()
                        .context("embedding is not an array")?
                        .iter()
                        .map(|x| x.as_f64().unwrap_or(0.0) as f32)
                        .collect();
                    Ok((idx, normalize(e)))
                })
                .collect::<Result<_>>()?;
            rows.sort_by_key(|r| r.0);
            out.extend(rows.into_iter().map(|r| r.1));
        }
        Ok(out)
    }
}

pub fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    v
}

/// Cosine similarity of two normalised vectors.
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x * y) as f64).sum()
}

pub fn to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn from_blob(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_roundtrip_and_cosine() {
        let a = normalize(vec![3.0, 4.0]);
        assert_eq!(from_blob(&to_blob(&a)), a);
        assert!((cosine(&a, &a) - 1.0).abs() < 1e-6);
        let b = normalize(vec![-4.0, 3.0]);
        assert!(cosine(&a, &b).abs() < 1e-6);
    }
}
