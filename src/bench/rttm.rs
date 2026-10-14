//! RTTM reading and writing (`SPEAKER <file> <chan> <onset> <dur> <NA> <NA> <spk> <NA> <NA>`).

use std::fmt::Write;
use std::path::Path;

use anyhow::{Context, Result, bail};

#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub start: f64,
    pub end: f64,
    pub speaker: String,
}

pub fn parse(text: &str) -> Result<Vec<Turn>> {
    let mut turns = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() || f[0].starts_with(';') {
            continue;
        }
        if f[0] != "SPEAKER" {
            continue;
        }
        if f.len() < 8 {
            bail!("RTTM line {}: expected at least 8 fields", i + 1);
        }
        let start: f64 = f[3]
            .parse()
            .with_context(|| format!("RTTM line {}: onset", i + 1))?;
        let dur: f64 = f[4]
            .parse()
            .with_context(|| format!("RTTM line {}: duration", i + 1))?;
        turns.push(Turn {
            start,
            end: start + dur,
            speaker: f[7].to_string(),
        });
    }
    Ok(turns)
}

pub fn read(path: &Path) -> Result<Vec<Turn>> {
    parse(&std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?)
}

pub fn render(file_id: &str, turns: &[Turn]) -> String {
    let mut out = String::new();
    for t in turns {
        let _ = writeln!(
            out,
            "SPEAKER {file_id} 1 {:.3} {:.3} <NA> <NA> {} <NA> <NA>",
            t.start,
            t.end - t.start,
            t.speaker
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let text = "SPEAKER ES2004a 1 0.37 1.39 <NA> <NA> MEO015 <NA> <NA>\n\
                    ;; comment\n\
                    SPEAKER ES2004a 1 10.99 3.54 <NA> <NA> FEE013 <NA> <NA>\n";
        let turns = parse(text).unwrap();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].speaker, "MEO015");
        assert!((turns[1].end - 14.53).abs() < 1e-9);
        let again = parse(&render("x", &turns)).unwrap();
        assert_eq!(again.len(), 2);
        assert!((again[0].start - 0.37).abs() < 1e-9);
    }
}
