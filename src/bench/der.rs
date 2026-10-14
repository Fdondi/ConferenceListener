//! Frame-based diarization error rate (10 ms frames) with a forgiveness collar around
//! reference boundaries and an optimal one-to-one speaker mapping.

use std::collections::BTreeMap;

use anyhow::{Result, bail};

use super::rttm::Turn;

const FRAME: f64 = 0.01;
const MAX_SPEAKERS: usize = 32;

#[derive(Debug, Clone)]
pub struct DerResult {
    /// Scored reference speech, seconds (overlap counted once per speaker).
    pub ref_secs: f64,
    pub miss_secs: f64,
    pub false_alarm_secs: f64,
    pub confusion_secs: f64,
    /// Reference speaker → hypothesis speaker.
    pub mapping: BTreeMap<String, String>,
}

impl DerResult {
    pub fn der(&self) -> f64 {
        self.error_secs() / self.ref_secs.max(1e-9)
    }
    pub fn error_secs(&self) -> f64 {
        self.miss_secs + self.false_alarm_secs + self.confusion_secs
    }
}

fn speaker_index(turns: &[Turn]) -> Vec<String> {
    let mut names: Vec<String> = turns.iter().map(|t| t.speaker.clone()).collect();
    names.sort();
    names.dedup();
    names
}

fn to_frames(t: f64) -> usize {
    (t / FRAME).round().max(0.0) as usize
}

/// Per-frame speaker bitmasks.
fn activity(turns: &[Turn], names: &[String], n_frames: usize) -> Vec<u32> {
    let mut frames = vec![0u32; n_frames];
    for t in turns {
        let k = names.iter().position(|n| *n == t.speaker).unwrap();
        for f in &mut frames[to_frames(t.start).min(n_frames)..to_frames(t.end).min(n_frames)] {
            *f |= 1 << k;
        }
    }
    frames
}

/// DER of `hyp` against `reference`, scoring `[0, scored_end)` (default: the end of the
/// last turn) and excluding `collar` seconds on either side of every reference boundary.
pub fn compute(
    reference: &[Turn],
    hyp: &[Turn],
    collar: f64,
    scored_end: Option<f64>,
) -> Result<DerResult> {
    let ref_names = speaker_index(reference);
    let hyp_names = speaker_index(hyp);
    if ref_names.len() > MAX_SPEAKERS || hyp_names.len() > MAX_SPEAKERS {
        bail!("more than {MAX_SPEAKERS} speakers");
    }
    let end = scored_end.unwrap_or_else(|| {
        reference
            .iter()
            .chain(hyp)
            .map(|t| t.end)
            .fold(0.0, f64::max)
    });
    let n = to_frames(end);
    let r = activity(reference, &ref_names, n);
    let h = activity(hyp, &hyp_names, n);

    let mut scored = vec![true; n];
    let c = to_frames(collar);
    if c > 0 {
        for t in reference {
            for b in [to_frames(t.start), to_frames(t.end)] {
                for f in &mut scored[b.saturating_sub(c).min(n)..(b + c).min(n)] {
                    *f = false;
                }
            }
        }
    }

    let (nr, nh) = (ref_names.len(), hyp_names.len());
    let mut overlap = vec![vec![0u64; nh]; nr];
    let (mut ref_frames, mut miss, mut fa, mut paired) = (0u64, 0u64, 0u64, 0u64);
    for f in (0..n).filter(|&f| scored[f]) {
        let (cr, ch) = (r[f].count_ones() as u64, h[f].count_ones() as u64);
        ref_frames += cr;
        miss += cr.saturating_sub(ch);
        fa += ch.saturating_sub(cr);
        paired += cr.min(ch);
        if r[f] != 0 && h[f] != 0 {
            for (i, row) in overlap.iter_mut().enumerate() {
                if r[f] & (1 << i) == 0 {
                    continue;
                }
                for (j, cell) in row.iter_mut().enumerate() {
                    if h[f] & (1 << j) != 0 {
                        *cell += 1;
                    }
                }
            }
        }
    }

    let (correct, assign) = best_mapping(&overlap, nh);
    let mapping = assign
        .iter()
        .enumerate()
        .filter_map(|(i, j)| j.map(|j| (ref_names[i].clone(), hyp_names[j].clone())))
        .collect();
    Ok(DerResult {
        ref_secs: ref_frames as f64 * FRAME,
        miss_secs: miss as f64 * FRAME,
        false_alarm_secs: fa as f64 * FRAME,
        confusion_secs: (paired - correct) as f64 * FRAME,
        mapping,
    })
}

/// Exhaustive search for the one-to-one ref→hyp assignment maximizing matched frames.
fn best_mapping(overlap: &[Vec<u64>], nh: usize) -> (u64, Vec<Option<usize>>) {
    fn go(
        i: usize,
        overlap: &[Vec<u64>],
        used: &mut Vec<bool>,
        cur: &mut Vec<Option<usize>>,
        score: u64,
        best: &mut (u64, Vec<Option<usize>>),
    ) {
        if i == overlap.len() {
            if score > best.0 || best.1.is_empty() {
                *best = (score, cur.clone());
            }
            return;
        }
        // Upper bound: current score plus each remaining ref speaker's best overlap.
        let bound: u64 = score
            + overlap[i..]
                .iter()
                .map(|row| row.iter().copied().max().unwrap_or(0))
                .sum::<u64>();
        if bound <= best.0 && !best.1.is_empty() {
            return;
        }
        for j in 0..used.len() {
            if !used[j] && overlap[i][j] > 0 {
                used[j] = true;
                cur.push(Some(j));
                go(i + 1, overlap, used, cur, score + overlap[i][j], best);
                cur.pop();
                used[j] = false;
            }
        }
        cur.push(None);
        go(i + 1, overlap, used, cur, score, best);
        cur.pop();
    }
    let mut best = (0, Vec::new());
    go(
        0,
        overlap,
        &mut vec![false; nh],
        &mut Vec::new(),
        0,
        &mut best,
    );
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(start: f64, end: f64, spk: &str) -> Turn {
        Turn {
            start,
            end,
            speaker: spk.into(),
        }
    }

    #[test]
    fn perfect_match_with_relabeling() {
        let r = [t(0.0, 5.0, "A"), t(5.0, 10.0, "B")];
        let h = [t(0.0, 5.0, "spk1"), t(5.0, 10.0, "spk0")];
        let d = compute(&r, &h, 0.0, None).unwrap();
        assert!(d.der() < 1e-9);
        assert_eq!(d.mapping["A"], "spk1");
        assert!((d.ref_secs - 10.0).abs() < 1e-6);
    }

    #[test]
    fn empty_hypothesis_is_all_miss() {
        let r = [t(0.0, 4.0, "A")];
        let d = compute(&r, &[], 0.0, None).unwrap();
        assert!((d.der() - 1.0).abs() < 1e-9);
        assert!((d.miss_secs - 4.0).abs() < 1e-6);
    }

    #[test]
    fn false_alarm_and_confusion() {
        let r = [t(0.0, 4.0, "A"), t(4.0, 8.0, "B")];
        // Hyp merges both into one speaker and adds 2 s of speech after the end.
        let h = [t(0.0, 8.0, "x"), t(8.0, 10.0, "x")];
        let d = compute(&r, &h, 0.0, None).unwrap();
        assert!((d.false_alarm_secs - 2.0).abs() < 1e-6);
        assert!((d.confusion_secs - 4.0).abs() < 1e-6);
        assert!((d.der() - 6.0 / 8.0).abs() < 1e-6);
    }

    #[test]
    fn collar_forgives_boundary_errors() {
        let r = [t(1.0, 5.0, "A")];
        let h = [t(1.2, 4.8, "x")];
        assert!(compute(&r, &h, 0.0, None).unwrap().der() > 0.05);
        assert!(compute(&r, &h, 0.25, None).unwrap().der() < 1e-9);
    }

    #[test]
    fn overlapped_speech_counts_both_speakers() {
        let r = [t(0.0, 4.0, "A"), t(2.0, 4.0, "B")];
        let h = [t(0.0, 4.0, "x")];
        let d = compute(&r, &h, 0.0, None).unwrap();
        assert!((d.ref_secs - 6.0).abs() < 1e-6);
        assert!((d.miss_secs - 2.0).abs() < 1e-6);
        assert!(d.confusion_secs.abs() < 1e-6);
    }

    #[test]
    fn scored_end_truncates() {
        let r = [t(0.0, 10.0, "A"), t(20.0, 30.0, "B")];
        let h = [t(0.0, 10.0, "x")];
        let d = compute(&r, &h, 0.0, Some(15.0)).unwrap();
        assert!(d.der() < 1e-9);
    }
}
