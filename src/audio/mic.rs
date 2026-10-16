//! Live microphone capture through a recorder subprocess (PipeWire, PulseAudio, ALSA or
//! ffmpeg), so no audio library or system headers are needed at build time.
//!
//! A reader thread drains the recorder continuously into a queue; the ASR consumes from
//! the queue. If the ASR falls behind, audio queues up in memory (and `lag_secs` grows)
//! instead of being dropped by the recorder.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};

use anyhow::{Result, anyhow, bail};
use crossbeam_channel::{Receiver, unbounded};

use super::pipe::PcmProcess;
use super::wav::WavWriter;
use super::{AudioSource, SAMPLE_RATE};
use crate::config::LiveConfig;

/// 100 ms reads keep the stop flag responsive.
const READ_SAMPLES: usize = SAMPLE_RATE as usize / 10;

pub const BACKENDS: [&str; 4] = ["pw-record", "parec", "arecord", "ffmpeg"];

/// Shared capture counters, readable from other threads (UI, pipeline).
#[derive(Debug, Default)]
pub struct MicStats {
    captured: AtomicU64,
    delivered: AtomicU64,
    /// RMS of the latest 100 ms block, as f32 bits.
    level: AtomicU32,
}

impl MicStats {
    /// Seconds of audio captured but not yet handed to the ASR.
    pub fn lag_secs(&self) -> f64 {
        let c = self.captured.load(Ordering::Relaxed);
        let d = self.delivered.load(Ordering::Relaxed);
        c.saturating_sub(d) as f64 / SAMPLE_RATE as f64
    }

    pub fn level(&self) -> f32 {
        f32::from_bits(self.level.load(Ordering::Relaxed))
    }

    pub fn captured_secs(&self) -> f64 {
        self.captured.load(Ordering::Relaxed) as f64 / SAMPLE_RATE as f64
    }
}

pub struct MicSource {
    rx: Receiver<Vec<f32>>,
    pending: Vec<f32>,
    delivered: u64,
    stats: Arc<MicStats>,
    reader: Option<JoinHandle<Result<()>>>,
    backend: String,
}

impl MicSource {
    /// Start capturing. Capture stops when `stop` is set; the remaining queued audio is
    /// still delivered, then the source ends. With `keep_audio`, the captured audio is
    /// also written to that WAV file (off by default).
    pub fn open(
        cfg: &LiveConfig,
        stop: Arc<AtomicBool>,
        keep_audio: Option<&Path>,
    ) -> Result<Self> {
        let backend = resolve_backend(&cfg.backend)?;
        let cmd = backend_command(&backend, cfg.device.as_deref())?;
        let mut pcm = PcmProcess::spawn(cmd, &format!("{backend} capture"))?;
        let mut wav = keep_audio
            .map(|p| {
                if p.exists() {
                    // A resumed session keeps its audio in the same file.
                    WavWriter::append(p)
                } else {
                    WavWriter::create(p)
                }
            })
            .transpose()?;
        let stats = Arc::new(MicStats::default());
        let (tx, rx) = unbounded();
        let st = stats.clone();
        let reader = thread::Builder::new()
            .name("mic".into())
            .spawn(move || -> Result<()> {
                let result = (|| {
                    while !stop.load(Ordering::Relaxed) {
                        let Some(block) = pcm.read_up_to(READ_SAMPLES)? else {
                            bail!("the recorder exited unexpectedly");
                        };
                        let rms = (block.iter().map(|x| x * x).sum::<f32>()
                            / block.len().max(1) as f32)
                            .sqrt();
                        st.level.store(rms.to_bits(), Ordering::Relaxed);
                        st.captured.fetch_add(block.len() as u64, Ordering::Relaxed);
                        if let Some(w) = wav.as_mut() {
                            w.write(&block)?;
                        }
                        if tx.send(block).is_err() {
                            break; // consumer gone
                        }
                    }
                    Ok(())
                })();
                pcm.stop();
                if let Some(w) = wav {
                    w.finish()?;
                }
                result
            })?;
        tracing::info!(
            "capturing from {}{} via {backend}",
            cfg.device.as_deref().unwrap_or("the default input"),
            if keep_audio.is_some() {
                " (keeping audio)"
            } else {
                ""
            }
        );
        Ok(Self {
            rx,
            pending: Vec::new(),
            delivered: 0,
            stats,
            reader: Some(reader),
            backend,
        })
    }

    pub fn stats(&self) -> Arc<MicStats> {
        self.stats.clone()
    }

    pub fn backend(&self) -> &str {
        &self.backend
    }

    fn reader_result(&mut self) -> Result<()> {
        match self.reader.take() {
            Some(h) => h.join().map_err(|_| anyhow!("mic thread panicked"))?,
            None => Ok(()),
        }
    }
}

impl AudioSource for MicSource {
    fn next_chunk(&mut self, n: usize) -> Result<Option<Vec<f32>>> {
        while self.pending.len() < n {
            match self.rx.recv() {
                Ok(block) => self.pending.extend_from_slice(&block),
                Err(_) => {
                    // Capture ended: surface recorder errors, then drain what is left.
                    self.reader_result()?;
                    if self.pending.is_empty() {
                        return Ok(None);
                    }
                    let mut chunk = std::mem::take(&mut self.pending);
                    self.delivered += chunk.len() as u64;
                    self.stats
                        .delivered
                        .store(self.delivered, Ordering::Relaxed);
                    chunk.resize(n, 0.0);
                    return Ok(Some(chunk));
                }
            }
        }
        let rest = self.pending.split_off(n);
        let chunk = std::mem::replace(&mut self.pending, rest);
        self.delivered += n as u64;
        self.stats
            .delivered
            .store(self.delivered, Ordering::Relaxed);
        Ok(Some(chunk))
    }

    fn is_live(&self) -> bool {
        true
    }

    fn position(&self) -> f64 {
        self.delivered as f64 / SAMPLE_RATE as f64
    }
}

fn on_path(program: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(program).is_file()))
}

/// `auto` picks the first recorder found on PATH.
pub fn resolve_backend(name: &str) -> Result<String> {
    if name != "auto" {
        if !BACKENDS.contains(&name) {
            bail!("unknown capture backend {name:?} (one of {BACKENDS:?})");
        }
        return Ok(name.to_string());
    }
    BACKENDS
        .iter()
        .find(|b| on_path(b))
        .map(|b| b.to_string())
        .ok_or_else(|| anyhow!("no audio recorder found; install one of {BACKENDS:?}"))
}

/// The recorder command line: 16 kHz mono f32le on stdout, nothing else.
pub fn backend_command(backend: &str, device: Option<&str>) -> Result<Command> {
    let rate = SAMPLE_RATE.to_string();
    let mut cmd;
    match backend {
        "pw-record" => {
            cmd = Command::new("pw-record");
            cmd.args([
                "--raw",
                "--rate",
                &rate,
                "--channels",
                "1",
                "--format",
                "f32",
            ]);
            if let Some(d) = device {
                cmd.args(["--target", d]);
            }
            cmd.arg("-");
        }
        "parec" => {
            cmd = Command::new("parec");
            cmd.args([
                "--raw",
                &format!("--rate={rate}"),
                "--channels=1",
                "--format=float32le",
            ]);
            if let Some(d) = device {
                cmd.arg(format!("--device={d}"));
            }
        }
        "arecord" => {
            cmd = Command::new("arecord");
            cmd.args(["-q", "-t", "raw", "-f", "FLOAT_LE", "-r", &rate, "-c", "1"]);
            if let Some(d) = device {
                cmd.args(["-D", d]);
            }
        }
        "ffmpeg" => {
            cmd = Command::new("ffmpeg");
            cmd.args(["-nostdin", "-loglevel", "error", "-f", "pulse", "-i"])
                .arg(device.unwrap_or("default"))
                .args(["-ac", "1", "-ar", &rate, "-f", "f32le", "-"]);
        }
        other => bail!("unknown capture backend {other:?}"),
    }
    Ok(cmd)
}

/// Default path for retained audio next to the session database.
pub fn retained_audio_path(db: &Path) -> PathBuf {
    db.with_extension("wav")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_commands_emit_raw_pcm_to_stdout() {
        for b in BACKENDS {
            let cmd = backend_command(b, Some("dev0")).unwrap();
            let args: Vec<String> = cmd
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            assert!(args.iter().any(|a| a.contains("16000")), "{b}: {args:?}");
            assert!(args.iter().any(|a| a.contains("dev0")), "{b}: {args:?}");
        }
        assert!(resolve_backend("nope").is_err());
    }
}
