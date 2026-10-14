use std::io::{BufReader, Read};
use std::process::{Child, ChildStdout, Command, Stdio};

use anyhow::{Context, Result, bail};

/// A child process that writes 16 kHz mono f32le PCM to stdout (ffmpeg, pw-record, …).
pub(crate) struct PcmProcess {
    label: String,
    child: Child,
    stdout: BufReader<ChildStdout>,
    done: bool,
}

impl PcmProcess {
    pub fn spawn(mut cmd: Command, label: &str) -> Result<Self> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let program = cmd.get_program().to_string_lossy().into_owned();
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning {program} (is it installed?)"))?;
        let stdout = BufReader::with_capacity(1 << 16, child.stdout.take().unwrap());
        Ok(Self {
            label: label.to_string(),
            child,
            stdout,
            done: false,
        })
    }

    /// Read up to `n` samples (fewer only at end of stream); `None` once the stream ended.
    pub fn read_up_to(&mut self, n: usize) -> Result<Option<Vec<f32>>> {
        if self.done {
            return Ok(None);
        }
        let mut bytes = vec![0u8; n * 4];
        let mut filled = 0;
        while filled < bytes.len() {
            let k = self.stdout.read(&mut bytes[filled..])?;
            if k == 0 {
                break;
            }
            filled += k;
        }
        if filled < bytes.len() {
            self.done = true;
            let status = self.child.wait()?;
            if !status.success() {
                bail!("{} failed ({status})", self.label);
            }
        }
        let n_samples = filled / 4;
        if n_samples == 0 {
            return Ok(None);
        }
        Ok(Some(
            bytes[..n_samples * 4]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        ))
    }

    /// Stop the process (live capture) without treating the kill as an error.
    pub fn stop(&mut self) {
        if !self.done {
            self.done = true;
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl Drop for PcmProcess {
    fn drop(&mut self) {
        self.stop();
    }
}
