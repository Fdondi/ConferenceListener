//! Audio sources. Every source yields 16 kHz mono f32 PCM in fixed-size chunks, so the
//! rest of the pipeline does not care whether audio comes from a file or a microphone.

mod file;
pub mod mic;
mod pipe;
pub mod wav;

pub use file::{FileSource, probe_duration};
pub use mic::{MicSource, MicStats};

use anyhow::Result;

pub const SAMPLE_RATE: u32 = 16_000;

pub trait AudioSource: Send {
    /// Next chunk of exactly `n` samples (the last one zero-padded), or `None` at end of stream.
    fn next_chunk(&mut self, n: usize) -> Result<Option<Vec<f32>>>;
    /// Live sources run in real time; file sources run as fast as possible.
    fn is_live(&self) -> bool;
    /// Seconds of audio delivered so far (excluding padding).
    fn position(&self) -> f64;
}

/// Replays samples read ahead of time (e.g. for language ID), then continues with the
/// inner source. Positions stay those of the inner stream.
pub struct PrefixedSource {
    prefix: Vec<f32>,
    offset: usize,
    inner: Box<dyn AudioSource>,
}

impl PrefixedSource {
    /// Read up to `secs` seconds from `inner` and keep them for replay.
    pub fn read_ahead(mut inner: Box<dyn AudioSource>, secs: f64) -> Result<Self> {
        let want = (secs * SAMPLE_RATE as f64) as usize;
        let block = SAMPLE_RATE as usize / 2;
        let mut prefix = Vec::with_capacity(want);
        // Track the real (unpadded) amount: position() excludes padding.
        while prefix.len() < want {
            let before = inner.position();
            let Some(chunk) = inner.next_chunk(block)? else {
                break;
            };
            let real = ((inner.position() - before) * SAMPLE_RATE as f64).round() as usize;
            prefix.extend_from_slice(&chunk[..real.min(chunk.len())]);
        }
        Ok(Self {
            prefix,
            offset: 0,
            inner,
        })
    }

    pub fn prefix(&self) -> &[f32] {
        &self.prefix
    }
}

impl AudioSource for PrefixedSource {
    fn next_chunk(&mut self, n: usize) -> Result<Option<Vec<f32>>> {
        let left = self.prefix.len() - self.offset;
        if left == 0 {
            return self.inner.next_chunk(n);
        }
        let take = left.min(n);
        let mut out = self.prefix[self.offset..self.offset + take].to_vec();
        self.offset += take;
        if out.len() < n {
            // Top the chunk up from the inner source to keep chunk sizes exact.
            if let Some(more) = self.inner.next_chunk(n - out.len())? {
                out.extend_from_slice(&more);
            }
            out.resize(n, 0.0);
        }
        Ok(Some(out))
    }

    fn is_live(&self) -> bool {
        self.inner.is_live()
    }

    fn position(&self) -> f64 {
        let left = self.prefix.len() - self.offset;
        self.inner.position() - left as f64 / SAMPLE_RATE as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Yields 0, 1, 2, … as samples, `total` of them.
    struct Counter {
        next: usize,
        total: usize,
    }

    impl AudioSource for Counter {
        fn next_chunk(&mut self, n: usize) -> Result<Option<Vec<f32>>> {
            if self.next >= self.total {
                return Ok(None);
            }
            let end = (self.next + n).min(self.total);
            let mut v: Vec<f32> = (self.next..end).map(|i| i as f32).collect();
            self.next = end;
            v.resize(n, 0.0);
            Ok(Some(v))
        }
        fn is_live(&self) -> bool {
            false
        }
        fn position(&self) -> f64 {
            self.next as f64 / SAMPLE_RATE as f64
        }
    }

    #[test]
    fn prefixed_source_replays_then_continues() {
        let total = 20_000;
        let inner = Box::new(Counter { next: 0, total });
        let mut src = PrefixedSource::read_ahead(inner, 0.5).unwrap();
        assert_eq!(src.prefix().len(), 8000);
        assert_eq!(src.position(), 0.0);
        let mut all = Vec::new();
        while let Some(c) = src.next_chunk(3000).unwrap() {
            all.extend(c);
        }
        assert!(all.len() >= total);
        assert!((0..total).all(|i| all[i] == i as f32), "samples in order");
        assert!((src.position() - total as f64 / 16000.0).abs() < 1e-9);
    }
}
