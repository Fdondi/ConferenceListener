//! Groups consecutive transcript segments into 60–120 s topic windows for the LLM.
//!
//! Windows partition the segment-id sequence: each window covers a contiguous id range.
//! Once a window spans `min_secs`, it closes at the next natural break (a pause or a
//! change of speaker); it is force-closed before it would exceed `max_secs`.

use crate::config::WindowConfig;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowSeg {
    pub id: i64,
    pub slot: usize,
    pub t_start: f64,
    pub t_end: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosedWindow {
    pub t_start: f64,
    pub t_end: f64,
    pub seg_first: i64,
    pub seg_last: i64,
}

#[derive(Debug, Clone, Copy)]
struct Open {
    t_start: f64,
    t_end: f64,
    seg_first: i64,
    seg_last: i64,
    last_slot: usize,
}

impl Open {
    fn new(s: &WindowSeg) -> Self {
        Self {
            t_start: s.t_start,
            t_end: s.t_end,
            seg_first: s.id,
            seg_last: s.id,
            last_slot: s.slot,
        }
    }

    fn close(self) -> ClosedWindow {
        ClosedWindow {
            t_start: self.t_start,
            t_end: self.t_end,
            seg_first: self.seg_first,
            seg_last: self.seg_last,
        }
    }
}

pub struct WindowBuilder {
    cfg: WindowConfig,
    open: Option<Open>,
}

impl WindowBuilder {
    pub fn new(cfg: WindowConfig) -> Self {
        Self { cfg, open: None }
    }

    /// Add the next segment (in id order); returns a window if one closed before it.
    pub fn push(&mut self, s: WindowSeg) -> Option<ClosedWindow> {
        let Some(mut w) = self.open else {
            self.open = Some(Open::new(&s));
            return None;
        };
        let long_enough = w.t_end - w.t_start >= self.cfg.min_secs;
        let natural_break = s.t_start - w.t_end >= self.cfg.pause_secs || s.slot != w.last_slot;
        let would_overflow = s.t_end.max(w.t_end) - w.t_start > self.cfg.max_secs;
        if (long_enough && natural_break) || would_overflow {
            self.open = Some(Open::new(&s));
            return Some(w.close());
        }
        w.t_start = w.t_start.min(s.t_start);
        w.t_end = w.t_end.max(s.t_end);
        w.seg_last = s.id;
        w.last_slot = s.slot;
        self.open = Some(w);
        None
    }

    /// Close the trailing window at end of stream.
    pub fn flush(&mut self) -> Option<ClosedWindow> {
        self.open.take().map(Open::close)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(id: i64, slot: usize, t0: f64, t1: f64) -> WindowSeg {
        WindowSeg {
            id,
            slot,
            t_start: t0,
            t_end: t1,
        }
    }

    fn run(segs: &[WindowSeg]) -> Vec<ClosedWindow> {
        let mut b = WindowBuilder::new(WindowConfig::default());
        let mut out: Vec<_> = segs.iter().filter_map(|x| b.push(*x)).collect();
        out.extend(b.flush());
        out
    }

    #[test]
    fn single_speaker_without_pauses_is_capped_at_max() {
        // One speaker, 5 s segments back to back for 300 s.
        let segs: Vec<_> = (0..60)
            .map(|i| s(i, 0, i as f64 * 5.0, i as f64 * 5.0 + 5.0))
            .collect();
        let ws = run(&segs);
        assert!(ws.iter().all(|w| w.t_end - w.t_start <= 120.0));
        assert_eq!(ws.len(), 3);
        // Windows partition the id range.
        assert_eq!(ws[0].seg_first, 0);
        for pair in ws.windows(2) {
            assert_eq!(pair[0].seg_last + 1, pair[1].seg_first);
        }
        assert_eq!(ws.last().unwrap().seg_last, 59);
    }

    #[test]
    fn closes_at_speaker_change_after_min() {
        let mut segs: Vec<_> = (0..14)
            .map(|i| s(i, 0, i as f64 * 5.0, i as f64 * 5.0 + 5.0))
            .collect();
        // 70 s in, the second speaker takes over.
        segs.push(s(14, 1, 70.0, 75.0));
        segs.push(s(15, 1, 75.0, 80.0));
        let ws = run(&segs);
        assert_eq!(ws.len(), 2);
        assert_eq!(ws[0].seg_last, 13);
        assert_eq!(ws[1].seg_first, 14);
    }

    #[test]
    fn speaker_change_before_min_does_not_close() {
        let segs = [s(0, 0, 0.0, 10.0), s(1, 1, 10.0, 20.0), s(2, 0, 20.0, 30.0)];
        let ws = run(&segs);
        assert_eq!(ws.len(), 1);
        assert_eq!((ws[0].seg_first, ws[0].seg_last), (0, 2));
        assert_eq!((ws[0].t_start, ws[0].t_end), (0.0, 30.0));
    }

    #[test]
    fn pause_after_min_closes() {
        let mut segs: Vec<_> = (0..13)
            .map(|i| s(i, 0, i as f64 * 5.0, i as f64 * 5.0 + 5.0))
            .collect();
        segs.push(s(13, 0, 67.0, 70.0)); // 2 s pause
        let ws = run(&segs);
        assert_eq!(ws.len(), 2);
        assert_eq!(ws[0].seg_last, 12);
    }

    #[test]
    fn empty_stream_has_no_windows() {
        assert!(run(&[]).is_empty());
    }
}
