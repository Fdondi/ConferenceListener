use std::path::Path;
use std::process::Command;

use anyhow::{Result, bail};

use super::pipe::PcmProcess;
use super::{AudioSource, SAMPLE_RATE};

/// Decodes any ffmpeg-readable file to 16 kHz mono f32 via an `ffmpeg` subprocess.
pub struct FileSource {
    pcm: PcmProcess,
    samples_read: u64,
}

impl FileSource {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_range(path, None)
    }

    /// Open, optionally limited to the first `max_secs` seconds.
    pub fn open_range(path: &Path, max_secs: Option<f64>) -> Result<Self> {
        if !path.exists() {
            bail!("audio file not found: {}", path.display());
        }
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-nostdin", "-loglevel", "error", "-i"]).arg(path);
        if let Some(t) = max_secs {
            cmd.args(["-t", &format!("{t}")]);
        }
        cmd.args([
            "-vn",
            "-ac",
            "1",
            "-ar",
            &SAMPLE_RATE.to_string(),
            "-f",
            "f32le",
            "-",
        ]);
        let label = format!("ffmpeg decoding {}", path.display());
        Ok(Self {
            pcm: PcmProcess::spawn(cmd, &label)?,
            samples_read: 0,
        })
    }

    /// Read the whole file into memory (benchmarks and tests).
    pub fn read_all(path: &Path, max_secs: Option<f64>) -> Result<Vec<f32>> {
        let mut src = Self::open_range(path, max_secs)?;
        let mut out = Vec::new();
        while let Some(chunk) = src.pcm.read_up_to(1 << 16)? {
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }
}

impl AudioSource for FileSource {
    fn next_chunk(&mut self, n: usize) -> Result<Option<Vec<f32>>> {
        let chunk = self.pcm.read_up_to(n)?;
        Ok(chunk.map(|mut s| {
            self.samples_read += s.len() as u64;
            s.resize(n, 0.0);
            s
        }))
    }

    fn is_live(&self) -> bool {
        false
    }

    fn position(&self) -> f64 {
        self.samples_read as f64 / SAMPLE_RATE as f64
    }
}

/// Duration in seconds via ffprobe (None if unavailable).
pub fn probe_duration(path: &Path) -> Option<f64> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}
