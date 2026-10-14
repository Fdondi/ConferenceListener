use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result};

use super::SAMPLE_RATE;

/// Minimal 16-bit mono WAV writer; the header sizes are patched in `finish`.
pub struct WavWriter {
    out: BufWriter<File>,
    samples: u32,
}

impl WavWriter {
    pub fn create(path: &Path) -> Result<Self> {
        let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
        let mut w = Self {
            out: BufWriter::new(file),
            samples: 0,
        };
        w.header()?;
        Ok(w)
    }

    fn header(&mut self) -> Result<()> {
        let data_bytes = self.samples * 2;
        let o = &mut self.out;
        o.write_all(b"RIFF")?;
        o.write_all(&(36 + data_bytes).to_le_bytes())?;
        o.write_all(b"WAVEfmt ")?;
        o.write_all(&16u32.to_le_bytes())?;
        o.write_all(&1u16.to_le_bytes())?; // PCM
        o.write_all(&1u16.to_le_bytes())?; // mono
        o.write_all(&SAMPLE_RATE.to_le_bytes())?;
        o.write_all(&(SAMPLE_RATE * 2).to_le_bytes())?;
        o.write_all(&2u16.to_le_bytes())?;
        o.write_all(&16u16.to_le_bytes())?;
        o.write_all(b"data")?;
        o.write_all(&data_bytes.to_le_bytes())?;
        Ok(())
    }

    pub fn write(&mut self, samples: &[f32]) -> Result<()> {
        for s in samples {
            let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            self.out.write_all(&v.to_le_bytes())?;
        }
        self.samples = self.samples.saturating_add(samples.len() as u32);
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        self.out.flush()?;
        self.out.seek(SeekFrom::Start(0))?;
        self.header()?;
        self.out.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_valid_header() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.wav");
        let mut w = WavWriter::create(&p).unwrap();
        w.write(&[0.0, 0.5, -0.5, 1.0]).unwrap();
        w.finish().unwrap();
        let b = std::fs::read(&p).unwrap();
        assert_eq!(b.len(), 44 + 8);
        assert_eq!(&b[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(b[40..44].try_into().unwrap()), 8);
        assert_eq!(i16::from_le_bytes([b[46], b[47]]), 16383);
    }
}
