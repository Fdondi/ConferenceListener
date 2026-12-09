//! Remove part of a lesson's transcript, with everything derived from it: the database
//! rows (see `Store::remove_range`), the matching lines of `data/cloud-log.jsonl`, the
//! retained audio and the Markdown report.
//!
//! What this can't reach: text already sent to Anthropic, the manual notes, words saved to
//! a course's vocabulary, and old copies in filesystem snapshots or backups.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde_json::{Value, json};

use crate::cloud::data_dir;
use crate::config::Config;
use crate::report;
use crate::store::{RemovalCounts, Store};

/// What a removal did, or would do.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Removal {
    #[serde(flatten)]
    pub counts: RemovalCounts,
    /// Lines dropped from `data/cloud-log.jsonl` (0 on a dry run).
    pub log_lines: usize,
    /// The retained audio exists, and goes whole: its timing may not match the transcript.
    pub audio: bool,
    pub dry_run: bool,
}

/// Remove `[from, to)` seconds from the lesson in `db`; no `to` means up to the end. A dry
/// run changes nothing and reports the counts.
pub fn remove_range(
    cfg: &Config,
    db: &Path,
    from: f64,
    to: Option<f64>,
    dry_run: bool,
) -> Result<Removal> {
    let to = to.unwrap_or(f64::MAX);
    if !from.is_finite() || !to.is_finite() || from < 0.0 {
        bail!("bad range: from {from} to {to}");
    }
    if to <= from {
        bail!("the end of the range must come after its start");
    }
    let mut store = Store::open(db)?;
    // Read before the rows are blanked: this is how the log's lines are recognized.
    let requests: Vec<String> = store
        .cloud_calls()?
        .into_iter()
        .map(|c| c.request_json)
        .collect();
    let counts = store.remove_range(from, to, dry_run)?;
    let audio_path = crate::audio::mic::retained_audio_path(db);
    let audio = audio_path.exists() && counts.segments > 0;
    let mut out = Removal {
        counts,
        audio,
        dry_run,
        log_lines: 0,
    };
    if dry_run || out.counts.segments == 0 {
        return Ok(out);
    }
    tracing::info!(
        "removed {} segments from {} (from {from} s)",
        out.counts.segments,
        db.display()
    );
    // The rows are gone, so every other copy gets its try even if one of them fails.
    let mut problems: Vec<String> = Vec::new();
    match purge_log(&data_dir(cfg).join("cloud-log.jsonl"), &requests) {
        Ok(n) => out.log_lines = n,
        Err(e) => problems.push(format!("{e:#}")),
    }
    if audio && let Err(e) = std::fs::remove_file(&audio_path) {
        problems.push(format!("removing {}: {e}", audio_path.display()));
    }
    let md = db.with_extension("md");
    let rendered = report::render(&store)
        .and_then(|text| std::fs::write(&md, text).with_context(|| format!("writing {}", md.display())));
    if let Err(e) = rendered {
        problems.push(format!("{e:#}"));
    }
    if let Err(e) = store.compact() {
        problems.push(format!("compacting the database: {e:#}"));
    }
    if !problems.is_empty() {
        bail!(
            "the passage was removed from the session, but copies may remain: {}",
            problems.join("; ")
        );
    }
    Ok(out)
}

/// The part of a stored request that says what was sent. A successful call's row has the
/// whole request body, with the system prompt as a list of blocks; a failed call's has
/// only `{"system", "messages"}`, with it as a string; both reach the log the same way.
fn request_key(v: &Value) -> Option<String> {
    let system = v["system"]
        .as_str()
        .or_else(|| v["system"][0]["text"].as_str())?;
    Some(json!([system, v["messages"]]).to_string())
}

/// Drop the log lines holding one of this session's `requests`, and return how many. The
/// file is replaced in one step, and only when a line goes.
fn purge_log(log: &Path, requests: &[String]) -> Result<usize> {
    let keys: HashSet<String> = requests
        .iter()
        .filter_map(|r| serde_json::from_str::<Value>(r).ok())
        .filter_map(|v| request_key(&v))
        .collect();
    if keys.is_empty() || !log.exists() {
        return Ok(0);
    }
    let text = std::fs::read_to_string(log).with_context(|| format!("reading {}", log.display()))?;
    let mut kept = String::with_capacity(text.len());
    let mut dropped = 0;
    for line in text.lines() {
        let from_this_session = serde_json::from_str::<Value>(line)
            .ok()
            .and_then(|v| request_key(&v["request"]))
            .is_some_and(|k| keys.contains(&k));
        if from_this_session {
            dropped += 1;
        } else {
            kept.push_str(line);
            kept.push('\n');
        }
    }
    if dropped > 0 {
        let tmp = log.with_extension("jsonl.tmp");
        std::fs::write(&tmp, kept).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, log).with_context(|| format!("replacing {}", log.display()))?;
    }
    Ok(dropped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::tests::{item, meta, seg};
    use crate::store::{CloudCallRow, now_rfc3339};

    const SECRET: &str = "The merger closes on the ninth of March.";

    fn call(request: &Value) -> CloudCallRow {
        CloudCallRow {
            id: 0,
            at: now_rfc3339(),
            purpose: "ask".into(),
            model: "claude-opus-5-5".into(),
            request_json: request.to_string(),
            response_text: Some(format!("You said: {SECRET}")),
            input_tokens: 100,
            output_tokens: 50,
            cache_read: 0,
            cache_write: 0,
            cost_usd: 0.25,
            ok: true,
            error: None,
            duration_secs: Some(20.0),
        }
    }

    /// A lesson on disk: three stretches, the middle one holding `SECRET`, with a digest,
    /// items, a mark, a report, a conversation and a Claude call that carry it.
    fn lesson(dir: &Path) -> (Config, std::path::PathBuf) {
        let mut cfg = Config::default();
        cfg.storage.sessions_dir = dir.join("sessions");
        std::fs::create_dir_all(&cfg.storage.sessions_dir).unwrap();
        let db = cfg.storage.sessions_dir.join("test.sqlite");
        let mut s = Store::create(&db, &meta()).unwrap();
        let a = s.insert_segment(&seg(0, 0.0, 10.0, "An opening stretch that stays.")).unwrap();
        let b = s.insert_segment(&seg(1, 10.0, 20.0, SECRET)).unwrap();
        let c = s.insert_segment(&seg(0, 20.0, 30.0, "A closing stretch that stays too.")).unwrap();
        let w1 = s.insert_window(0.0, 10.0, a, a).unwrap();
        let w2 = s.insert_window(10.0, 20.0, b, b).unwrap();
        let w3 = s.insert_window(20.0, 30.0, c, c).unwrap();
        s.store_digest_result(0.0, 10.0, w1, &[w1], "An opening.", "An opening.", &[]).unwrap();
        let mut leak = item(w2, "claim", SECRET, vec![b], 0.9);
        leak.spans.t0 = 10.0;
        leak.spans.t1 = 20.0;
        s.store_digest_result(10.0, 20.0, w2, &[w2], &format!("Then: {SECRET}"), "Account after two.", &[leak]).unwrap();
        s.store_digest_result(20.0, 30.0, w3, &[w3], &format!("Still: {SECRET}"), "Account after two. Account after three.", &[]).unwrap();
        s.add_mark(15.0, "the merger").unwrap();
        s.propose_speaker(1, "The Banker", 0.6, "self-intro").unwrap();
        s.add_qa("When?", SECRET, "claude-opus-5-5", None).unwrap();
        s.set_final_report(&json!({"summary": SECRET})).unwrap();
        s.set_debrief(&json!({"summary": SECRET})).unwrap();
        let request = json!({
            "model": "claude-opus-5-5",
            "system": [{"type": "text", "text": format!("Transcript: {SECRET}")}],
            "messages": [{"role": "user", "content": "When?"}],
        });
        s.log_cloud_call(&call(&request)).unwrap();
        drop(s);
        // The shared log: one line of this session, one of another, one that isn't JSON.
        let line = |req: Value| json!({"at": "t", "purpose": "ask", "request": req}).to_string();
        let other = json!({"system": [{"text": "Another lesson."}], "messages": []});
        std::fs::write(
            dir.join("cloud-log.jsonl"),
            format!("{}\n{}\nnot json\n", line(request), line(other)),
        )
        .unwrap();
        (cfg, db)
    }

    /// The raw bytes of every file a removed sentence could linger in.
    fn holds_secret(path: &Path) -> bool {
        std::fs::read(path)
            .map(|b| String::from_utf8_lossy(&b).contains("ninth of March"))
            .unwrap_or(false)
    }

    #[test]
    fn nothing_of_the_removed_text_is_left() {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, db) = lesson(dir.path());
        let log = dir.path().join("cloud-log.jsonl");
        let wav = crate::audio::mic::retained_audio_path(&db);
        std::fs::write(&wav, b"audio").unwrap();
        let md = db.with_extension("md");
        assert!(holds_secret(&db) || holds_secret(&db.with_extension("sqlite-wal")));

        let r = remove_range(&cfg, &db, 10.0, Some(20.0), false).unwrap();
        assert_eq!(r.counts.segments, 1);
        assert_eq!(r.counts.digests, 2, "the summaries after it carry it forward");
        assert_eq!(r.counts.items, 1);
        assert_eq!(r.counts.marks, 1);
        assert_eq!(r.counts.speakers, 1, "S1 no longer speaks in this lesson");
        assert_eq!(r.counts.qa, 1);
        assert!(r.counts.final_report && r.counts.debrief);
        assert_eq!(r.counts.cloud_calls_with_text, 1);
        assert_eq!(r.log_lines, 1);
        assert!(r.audio && !wav.exists());

        assert!(!std::fs::read(&db).unwrap().windows(10).any(|w| w == b"The Banker"), "name");
        assert!(!holds_secret(&db), "file");
        assert!(!holds_secret(&db.with_extension("sqlite-wal")), "write-ahead log");
        assert!(!holds_secret(&log), "cloud log");
        assert!(!holds_secret(&md), "report");
        let kept = std::fs::read_to_string(&log).unwrap();
        assert!(kept.contains("Another lesson."), "other sessions' lines stay");
        assert!(kept.contains("not json"), "lines it can't read stay");

        let store = Store::open(&db).unwrap();
        let left: Vec<String> = store.segments().unwrap().into_iter().map(|s| s.text).collect();
        assert_eq!(left.len(), 2);
        assert_eq!(store.latest_summary().unwrap().as_deref(), Some("An opening."));
        assert_eq!(store.latest_account().unwrap().as_deref(), Some("An opening."));
        assert!(store.search("merger", 10).unwrap().is_empty(), "search index");
        assert!(store.search("ninth", 10).unwrap().is_empty(), "search index");
        assert!(!store.search("opening", 10).unwrap().is_empty(), "the rest is still found");
        let calls = store.cloud_calls().unwrap();
        assert!((calls[0].cost_usd - 0.25).abs() < 1e-9, "spend stays right");
        let pending: Vec<f64> = store.unfinished_windows().unwrap().iter().map(|w| w.t_start).collect();
        assert_eq!(pending, [20.0], "what's left can be digested again; the emptied window can't");
    }

    #[test]
    fn a_dry_run_changes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, db) = lesson(dir.path());
        let log = dir.path().join("cloud-log.jsonl");
        let wav = crate::audio::mic::retained_audio_path(&db);
        std::fs::write(&wav, b"audio").unwrap();
        let before = std::fs::read(&log).unwrap();

        let r = remove_range(&cfg, &db, 10.0, None, true).unwrap();
        assert!(r.dry_run);
        assert_eq!(r.counts.segments, 2, "no end: up to the end of the lesson");
        assert_eq!(r.log_lines, 0);
        assert!(r.audio && wav.exists());
        assert_eq!(std::fs::read(&log).unwrap(), before);

        let store = Store::open(&db).unwrap();
        assert_eq!(store.segments().unwrap().len(), 3);
        assert_eq!(store.digests().unwrap().len(), 3);
        assert!(store.final_report().unwrap().is_some());
        assert_eq!(store.qa().unwrap().len(), 1);
        assert!(store.cloud_calls().unwrap()[0].request_json.contains("ninth of March"));
    }

    #[test]
    fn an_empty_range_touches_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, db) = lesson(dir.path());
        let wav = crate::audio::mic::retained_audio_path(&db);
        std::fs::write(&wav, b"audio").unwrap();
        let r = remove_range(&cfg, &db, 500.0, Some(600.0), false).unwrap();
        assert_eq!(r.counts.segments, 0);
        assert!(!r.audio && wav.exists());
        assert!(Store::open(&db).unwrap().final_report().unwrap().is_some());
    }

    #[test]
    fn bad_ranges_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, db) = lesson(dir.path());
        assert!(remove_range(&cfg, &db, 20.0, Some(10.0), false).is_err());
        assert!(remove_range(&cfg, &db, 20.0, Some(20.0), false).is_err());
        assert!(remove_range(&cfg, &db, -1.0, Some(10.0), false).is_err());
        assert!(remove_range(&cfg, &db, f64::NAN, Some(10.0), false).is_err());
    }

    #[test]
    fn a_failed_calls_row_matches_its_log_line() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("cloud-log.jsonl");
        let messages = json!([{"role": "user", "content": "When?"}]);
        let logged = json!({
            "model": "m",
            "system": [{"type": "text", "text": "S"}],
            "messages": messages,
        });
        std::fs::write(&log, format!("{}\n", json!({"request": logged}))).unwrap();
        let row = json!({"system": "S", "messages": messages}).to_string();
        assert_eq!(purge_log(&log, &[row]).unwrap(), 1);
        assert_eq!(std::fs::read_to_string(&log).unwrap(), "");
    }

    #[test]
    fn a_blank_row_never_matches() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("cloud-log.jsonl");
        std::fs::write(&log, "{\"request\":{\"removed\":true}}\n").unwrap();
        assert_eq!(purge_log(&log, &["{\"removed\":true}".to_string()]).unwrap(), 0);
        assert!(std::fs::read_to_string(&log).unwrap().contains("removed"));
    }
}
