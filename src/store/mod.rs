//! Per-session SQLite storage: transcript segments, topic windows, extracted items and
//! the speaker map, with FTS5 over segment and item text.

use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::asr::Segment;

const SCHEMA: &str = include_str!("schema.sql");

#[derive(Debug, Clone, Default)]
pub struct SessionMeta {
    pub id: String,
    pub title: String,
    pub source_mode: String,
    pub source_path: Option<String>,
    pub started_at: String,
    pub duration_secs: Option<f64>,
    pub language: Option<String>,
    pub asr_model: Option<String>,
    pub diar_model: Option<String>,
    pub llm_model: Option<String>,
    /// Course slug this lesson belongs to (`course::Course` preset shared with the
    /// course's other lessons), if any.
    pub course: Option<String>,
    /// The user explicitly chose "keep unassigned" for this lesson (it was moved out of
    /// a course). A lesson that was simply never assigned a course is `false` — those
    /// stay in the top list of the Courses page.
    pub kept_unassigned: bool,
    /// Priming data (`prime::Prime` as JSON) or `{}`.
    pub event_meta: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SegmentRow {
    pub id: i64,
    pub slot: usize,
    pub t_start: f64,
    pub t_end: f64,
    pub text: String,
    pub overlap: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WindowRow {
    pub id: i64,
    pub t_start: f64,
    pub t_end: f64,
    pub seg_first: i64,
    pub seg_last: i64,
    pub summary_line: Option<String>,
    pub status: String,
}

/// One capture run: the original live session or one `tl live --resume` of it.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordingRow {
    pub id: i64,
    /// Wall-clock times (RFC 3339); `ended_at` is None while the run is open.
    pub started_at: String,
    pub ended_at: Option<String>,
    /// Where the run's audio lands on the transcript timeline.
    pub t_start: f64,
    pub t_end: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerRow {
    pub slot: usize,
    pub name: Option<String>,
    pub confidence: f64,
    pub source: Option<String>,
}

/// Where an item's evidence lives in the transcript.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanRefs {
    pub segment_ids: Vec<i64>,
    pub t0: f64,
    pub t1: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ItemRow {
    pub id: i64,
    pub window_id: i64,
    pub kind: String,
    pub text: String,
    pub slot: Option<usize>,
    pub spans: SpanRefs,
    pub relevance: serde_json::Map<String, serde_json::Value>,
    pub escalated: bool,
}

impl ItemRow {
    pub fn importance(&self) -> f64 {
        self.relevance
            .get("importance")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
    }
}

impl ItemRow {
    /// Relevance to my profile (0–1), when scored.
    pub fn for_me(&self) -> Option<f64> {
        self.relevance.get("for_me").and_then(|v| v.as_f64())
    }

    /// Number stored under `key` in the relevance map.
    pub fn rel_f64(&self, key: &str) -> Option<f64> {
        self.relevance.get(key).and_then(|v| v.as_f64())
    }

    pub fn rel_str(&self, key: &str) -> Option<&str> {
        self.relevance.get(key).and_then(|v| v.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MarkRow {
    pub id: i64,
    pub t: f64,
    pub note: String,
    pub created_at: String,
}

/// One follow-up question about the talk and its answer. `reply_to` is the turn this
/// one replies to (None for a new question), so conversations thread.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QaRow {
    pub id: i64,
    pub at: String,
    pub question: String,
    pub answer: String,
    pub model: String,
    pub reply_to: Option<i64>,
}

/// One cloud request as logged (see `cloud_call` in the schema).
#[derive(Debug, Clone, Default, Serialize)]
pub struct CloudCallRow {
    pub id: i64,
    pub at: String,
    pub purpose: String,
    pub model: String,
    pub request_json: String,
    pub response_text: Option<String>,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub cost_usd: f64,
    pub ok: bool,
    pub error: Option<String>,
    /// How long the call took, retries included. `None` on older calls.
    pub duration_secs: Option<f64>,
}

/// Item types the local LLM produces per window; re-extraction replaces only these.
/// `ask` only appears in sessions from before digests replaced per-window extraction.
pub const EXTRACTED_KINDS: [&str; 4] = ["claim", "ask", "quote", "question"];

/// What removing part of a transcript takes with it (see [`Store::remove_range`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct RemovalCounts {
    pub segments: usize,
    pub digests: usize,
    pub items: usize,
    pub marks: usize,
    pub speakers: usize,
    pub qa: usize,
    pub final_report: bool,
    pub debrief: bool,
    /// Claude calls whose request held some of the removed text: those copies already
    /// left this machine and cannot be recalled.
    pub cloud_calls_with_text: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DigestRow {
    pub id: i64,
    pub t_start: f64,
    pub t_end: f64,
    /// The compact abstract after this digest: shown on top and fed back to the local model.
    pub summary: String,
    /// The cumulative full account after this digest: shown to the user, never fed back.
    pub account: String,
    /// What this digest added to the account (derived from the previous row's account).
    pub added: String,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SearchHit {
    Segment { row: SegmentRow, snippet: String },
    Item { row: ItemRow, snippet: String },
}

pub struct Store {
    conn: Connection,
    session_id: String,
}

impl Store {
    /// Create a new session database (fails if the file already holds a session).
    pub fn create(path: &Path, meta: &SessionMeta) -> Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        Self::init(conn, meta)
    }

    pub fn create_in_memory(meta: &SessionMeta) -> Result<Self> {
        Self::init(Connection::open_in_memory()?, meta)
    }

    fn init(conn: Connection, meta: &SessionMeta) -> Result<Self> {
        configure(&conn)?;
        conn.execute_batch(SCHEMA)?;
        migrate(&conn)?;
        let existing: i64 = conn.query_row("SELECT COUNT(*) FROM session", [], |r| r.get(0))?;
        if existing > 0 {
            bail!("database already contains a session");
        }
        conn.execute(
            "INSERT INTO session (id, title, source_mode, source_path, started_at, duration_secs,
                                  language, asr_model, diar_model, llm_model, course, kept_unassigned,
                                  event_meta_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                meta.id,
                meta.title,
                meta.source_mode,
                meta.source_path,
                meta.started_at,
                meta.duration_secs,
                meta.language,
                meta.asr_model,
                meta.diar_model,
                meta.llm_model,
                meta.course,
                meta.kept_unassigned as i64,
                meta_json(&meta.event_meta)
            ],
        )?;
        Ok(Self {
            conn,
            session_id: meta.id.clone(),
        })
    }

    /// Open an existing session database.
    pub fn open(path: &Path) -> Result<Self> {
        if !path.exists() {
            bail!("no such session database: {}", path.display());
        }
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        configure(&conn)?;
        conn.execute_batch(SCHEMA)?;
        migrate(&conn)?;
        let session_id: String = conn
            .query_row("SELECT id FROM session LIMIT 1", [], |r| r.get(0))
            .optional()?
            .context("database has no session row")?;
        Ok(Self { conn, session_id })
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn session(&self) -> Result<SessionMeta> {
        Ok(self.conn.query_row(
            "SELECT id, title, source_mode, source_path, started_at, duration_secs, language,
                    asr_model, diar_model, llm_model, course, kept_unassigned, event_meta_json
             FROM session WHERE id = ?1",
            [&self.session_id],
            |r| {
                Ok(SessionMeta {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    source_mode: r.get(2)?,
                    source_path: r.get(3)?,
                    started_at: r.get(4)?,
                    duration_secs: r.get(5)?,
                    language: r.get(6)?,
                    asr_model: r.get(7)?,
                    diar_model: r.get(8)?,
                    llm_model: r.get(9)?,
                    course: r.get(10)?,
                    kept_unassigned: r.get::<_, i64>(11)? != 0,
                    event_meta: serde_json::from_str(&r.get::<_, String>(12)?)
                        .unwrap_or(serde_json::Value::Null),
                })
            },
        )?)
    }

    /// (segments, windows, items) in this session.
    pub fn counts(&self) -> Result<(usize, usize, usize)> {
        Ok(self.conn.query_row(
            "SELECT (SELECT COUNT(*) FROM segment WHERE session_id = ?1),
                    (SELECT COUNT(*) FROM window WHERE session_id = ?1),
                    (SELECT COUNT(*) FROM item i JOIN window w ON w.id = i.window_id
                      WHERE w.session_id = ?1)",
            [&self.session_id],
            |r| {
                Ok((
                    r.get::<_, i64>(0)? as usize,
                    r.get::<_, i64>(1)? as usize,
                    r.get::<_, i64>(2)? as usize,
                ))
            },
        )?)
    }

    /// Where the transcript ends so far (0.0 in an empty session); a resumed session
    /// shifts its new audio past this point.
    pub fn transcript_end(&self) -> Result<f64> {
        Ok(self.conn.query_row(
            "SELECT COALESCE(MAX(t_end), 0.0) FROM segment WHERE session_id = ?1",
            [&self.session_id],
            |r| r.get(0),
        )?)
    }

    pub fn set_duration(&self, secs: f64) -> Result<()> {
        self.conn.execute(
            "UPDATE session SET duration_secs = ?1 WHERE id = ?2",
            params![secs, self.session_id],
        )?;
        Ok(())
    }

    pub fn set_llm_model(&self, model: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE session SET llm_model = ?1 WHERE id = ?2",
            params![model, self.session_id],
        )?;
        Ok(())
    }

    /// Record the transcription language and models once they are resolved.
    pub fn set_asr(&self, language: &str, asr_model: &str, diar_model: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE session SET language = ?1, asr_model = ?2, diar_model = ?3 WHERE id = ?4",
            params![language, asr_model, diar_model, self.session_id],
        )?;
        Ok(())
    }

    pub fn set_event_meta(&self, meta: &serde_json::Value) -> Result<()> {
        self.conn.execute(
            "UPDATE session SET event_meta_json = ?1 WHERE id = ?2",
            params![meta_json(meta), self.session_id],
        )?;
        Ok(())
    }

    /// Rename the session. The id is the file name and stays; the title is the
    /// display name shown in the pickers, lists and reports.
    pub fn set_title(&self, title: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE session SET title = ?1 WHERE id = ?2",
            params![title, self.session_id],
        )?;
        Ok(())
    }

    /// Assign the session to a course (`Some(slug)`), or remove it from its course
    /// (`None`) — e.g. lessons recorded before their course existed. The stored
    /// priming records the course too, so reports and resumes stay consistent.
    pub fn set_course(&self, course: Option<&str>) -> Result<()> {
        self.conn.execute(
            "UPDATE session SET course = ?1 WHERE id = ?2",
            params![course, self.session_id],
        )?;
        let mut event = self.session()?.event_meta;
        if course.is_some() && !event.is_object() {
            event = serde_json::json!({});
        }
        if let Some(obj) = event.as_object_mut() {
            match course {
                Some(slug) => {
                    obj.insert("course".into(), serde_json::Value::String(slug.into()));
                }
                None => {
                    obj.remove("course");
                }
            }
            self.set_event_meta(&event)?;
        }
        Ok(())
    }

    /// Mark the lesson as explicitly kept unassigned (or clear the mark when it joins
    /// a course). Only marked lessons go to the bottom list on the Courses page.
    pub fn set_kept_unassigned(&self, kept: bool) -> Result<()> {
        self.conn.execute(
            "UPDATE session SET kept_unassigned = ?1 WHERE id = ?2",
            params![kept as i64, self.session_id],
        )?;
        Ok(())
    }

    /// The lesson's own say on Claude: `Some(false)` offline, `Some(true)` allowed even
    /// when its course is offline, `None` follows the course.
    pub fn cloud_override(&self) -> Result<Option<bool>> {
        let value: Option<i64> = self.conn.query_row(
            "SELECT cloud_override FROM session WHERE id = ?1",
            [&self.session_id],
            |r| r.get(0),
        )?;
        Ok(value.map(|v| v != 0))
    }

    pub fn set_cloud_override(&self, value: Option<bool>) -> Result<()> {
        self.conn.execute(
            "UPDATE session SET cloud_override = ?1 WHERE id = ?2",
            params![value.map(i64::from), self.session_id],
        )?;
        Ok(())
    }

    // ---- recordings (capture runs) ----------------------------------------------------

    /// Start a capture run: `t_start` is where its audio lands on the transcript
    /// timeline (0.0 for a new session, the transcript end when resuming).
    pub fn start_recording(&self, t_start: f64, started_at: &str) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO recording (session_id, started_at, t_start) VALUES (?1, ?2, ?3)",
            params![self.session_id, started_at, t_start],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Close a capture run: wall clock and transcript time when it ended.
    pub fn finish_recording(&self, id: i64, ended_at: &str, t_end: f64) -> Result<()> {
        self.conn.execute(
            "UPDATE recording SET ended_at = ?1, t_end = ?2 WHERE id = ?3",
            params![ended_at, t_end, id],
        )?;
        Ok(())
    }

    pub fn recordings(&self) -> Result<Vec<RecordingRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, started_at, ended_at, t_start, t_end FROM recording
             WHERE session_id = ?1 ORDER BY t_start",
        )?;
        let rows = stmt.query_map([&self.session_id], |r| {
            Ok(RecordingRow {
                id: r.get(0)?,
                started_at: r.get(1)?,
                ended_at: r.get(2)?,
                t_start: r.get(3)?,
                t_end: r.get(4)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    // ---- segments -------------------------------------------------------------------

    pub fn insert_segment(&self, seg: &Segment) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO segment (session_id, slot, t_start, t_end, text, overlap_flag)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                self.session_id,
                seg.slot as i64,
                seg.t_start,
                seg.t_end,
                seg.text,
                seg.overlap as i64
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        self.conn.execute(
            "INSERT OR IGNORE INTO speaker (session_id, slot) VALUES (?1, ?2)",
            params![self.session_id, seg.slot as i64],
        )?;
        Ok(id)
    }

    pub fn segments(&self) -> Result<Vec<SegmentRow>> {
        self.query_segments(
            "WHERE session_id = ?1 ORDER BY t_start, id",
            params![self.session_id],
        )
    }

    /// Segments with ids in `first..=last`, in time order.
    pub fn segments_in_range(&self, first: i64, last: i64) -> Result<Vec<SegmentRow>> {
        self.query_segments(
            "WHERE session_id = ?1 AND id BETWEEN ?2 AND ?3 ORDER BY t_start, id",
            params![self.session_id, first, last],
        )
    }

    /// Segments overlapping `[t0, t1]` seconds, in time order.
    pub fn segments_between(&self, t0: f64, t1: f64) -> Result<Vec<SegmentRow>> {
        self.query_segments(
            "WHERE session_id = ?1 AND t_end >= ?2 AND t_start <= ?3 ORDER BY t_start, id",
            params![self.session_id, t0, t1],
        )
    }

    /// Segments with id greater than `after`, in id order (live feed).
    pub fn segments_after(&self, after: i64, limit: usize) -> Result<Vec<SegmentRow>> {
        self.query_segments(
            "WHERE session_id = ?1 AND id > ?2 ORDER BY id LIMIT ?3",
            params![self.session_id, after, limit as i64],
        )
    }

    /// The last `n` segments, in time order.
    pub fn last_segments(&self, n: usize) -> Result<Vec<SegmentRow>> {
        let mut v = self.query_segments(
            "WHERE session_id = ?1 ORDER BY id DESC LIMIT ?2",
            params![self.session_id, n as i64],
        )?;
        v.reverse();
        Ok(v)
    }

    pub fn segments_by_ids(&self, ids: &[i64]) -> Result<Vec<SegmentRow>> {
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            out.extend(self.query_segments("WHERE id = ?1", params![id])?);
        }
        out.sort_by(|a, b| a.t_start.total_cmp(&b.t_start));
        Ok(out)
    }

    fn query_segments(&self, clause: &str, p: impl rusqlite::Params) -> Result<Vec<SegmentRow>> {
        let sql =
            format!("SELECT id, slot, t_start, t_end, text, overlap_flag FROM segment {clause}");
        let mut stmt = self.conn.prepare_cached(&sql)?;
        let rows = stmt.query_map(p, segment_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    // ---- windows --------------------------------------------------------------------

    pub fn insert_window(
        &self,
        t_start: f64,
        t_end: f64,
        seg_first: i64,
        seg_last: i64,
    ) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO window (session_id, t_start, t_end, seg_first, seg_last)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![self.session_id, t_start, t_end, seg_first, seg_last],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn window(&self, id: i64) -> Result<WindowRow> {
        self.query_windows("WHERE id = ?1", params![id])?
            .pop()
            .with_context(|| format!("no window {id}"))
    }

    pub fn windows(&self) -> Result<Vec<WindowRow>> {
        self.query_windows(
            "WHERE session_id = ?1 ORDER BY t_start",
            params![self.session_id],
        )
    }

    /// Windows still needing extraction (pending or failed).
    pub fn unfinished_windows(&self) -> Result<Vec<WindowRow>> {
        self.query_windows(
            "WHERE session_id = ?1 AND status != 'done' ORDER BY t_start",
            params![self.session_id],
        )
    }

    fn query_windows(&self, clause: &str, p: impl rusqlite::Params) -> Result<Vec<WindowRow>> {
        let sql = format!(
            "SELECT id, t_start, t_end, seg_first, seg_last, summary_line, status FROM window {clause}"
        );
        let mut stmt = self.conn.prepare_cached(&sql)?;
        let rows = stmt.query_map(p, |r| {
            Ok(WindowRow {
                id: r.get(0)?,
                t_start: r.get(1)?,
                t_end: r.get(2)?,
                seg_first: r.get(3)?,
                seg_last: r.get(4)?,
                summary_line: r.get(5)?,
                status: r.get(6)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn set_window_status(&self, id: i64, status: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE window SET status = ?1 WHERE id = ?2",
            params![status, id],
        )?;
        Ok(())
    }

    /// Atomically replace a window's items and summary and mark it done.
    pub fn store_window_result(
        &mut self,
        window_id: i64,
        summary: &str,
        items: &[ItemRow],
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "DELETE FROM item WHERE window_id = ?1 AND type IN ('claim', 'ask', 'quote')",
            [window_id],
        )?;
        for it in items {
            tx.execute(
                "INSERT INTO item (window_id, type, text, slot, span_refs_json, relevance_json, escalated)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    window_id,
                    it.kind,
                    it.text,
                    it.slot.map(|s| s as i64),
                    serde_json::to_string(&it.spans)?,
                    serde_json::to_string(&it.relevance)?,
                    it.escalated as i64
                ],
            )?;
        }
        tx.execute(
            "UPDATE window SET summary_line = ?1, status = 'done' WHERE id = ?2",
            params![summary, window_id],
        )?;
        tx.commit()?;
        Ok(())
    }

    // ---- items ----------------------------------------------------------------------

    pub fn items(&self) -> Result<Vec<ItemRow>> {
        self.query_items(
            "JOIN window w ON w.id = i.window_id WHERE w.session_id = ?1 ORDER BY i.id",
            params![self.session_id],
        )
    }

    pub fn items_in_window(&self, window_id: i64) -> Result<Vec<ItemRow>> {
        self.query_items("WHERE i.window_id = ?1 ORDER BY i.id", params![window_id])
    }

    pub fn item(&self, id: i64) -> Result<ItemRow> {
        self.query_items("WHERE i.id = ?1", params![id])?
            .pop()
            .with_context(|| format!("no item {id}"))
    }

    /// Items with id greater than `after` (live feed).
    pub fn items_after(&self, after: i64) -> Result<Vec<ItemRow>> {
        self.query_items(
            "JOIN window w ON w.id = i.window_id WHERE w.session_id = ?1 AND i.id > ?2 ORDER BY i.id",
            params![self.session_id, after],
        )
    }

    /// Add a single item (cloud takeaways, hooks, question drafts).
    pub fn insert_item(&self, it: &ItemRow) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO item (window_id, type, text, slot, span_refs_json, relevance_json, escalated)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                it.window_id,
                it.kind,
                it.text,
                it.slot.map(|s| s as i64),
                serde_json::to_string(&it.spans)?,
                serde_json::to_string(&it.relevance)?,
                it.escalated as i64
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn update_item_relevance(
        &self,
        id: i64,
        relevance: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE item SET relevance_json = ?1 WHERE id = ?2",
            params![serde_json::to_string(relevance)?, id],
        )?;
        Ok(())
    }

    pub fn set_item_escalated(&self, id: i64) -> Result<()> {
        self.conn
            .execute("UPDATE item SET escalated = 1 WHERE id = ?1", [id])?;
        Ok(())
    }

    fn query_items(&self, clause: &str, p: impl rusqlite::Params) -> Result<Vec<ItemRow>> {
        let sql = format!(
            "SELECT i.id, i.window_id, i.type, i.text, i.slot, i.span_refs_json, i.relevance_json,
                    i.escalated FROM item i {clause}"
        );
        let mut stmt = self.conn.prepare_cached(&sql)?;
        let rows = stmt.query_map(p, item_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    // ---- speakers -------------------------------------------------------------------

    pub fn speakers(&self) -> Result<Vec<SpeakerRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT slot, name, confidence, source FROM speaker WHERE session_id = ?1 ORDER BY slot",
        )?;
        let rows = stmt.query_map([&self.session_id], |r| {
            Ok(SpeakerRow {
                slot: r.get::<_, i64>(0)? as usize,
                name: r.get(1)?,
                confidence: r.get(2)?,
                source: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Set a slot's name unless the existing mapping is at least as confident.
    /// Returns whether the mapping changed.
    pub fn propose_speaker(
        &self,
        slot: usize,
        name: &str,
        confidence: f64,
        source: &str,
    ) -> Result<bool> {
        let changed = self.conn.execute(
            "INSERT INTO speaker (session_id, slot, name, confidence, source)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT (session_id, slot) DO UPDATE
               SET name = excluded.name, confidence = excluded.confidence, source = excluded.source
               WHERE speaker.name IS NULL OR speaker.confidence < excluded.confidence",
            params![self.session_id, slot as i64, name, confidence, source],
        )?;
        Ok(changed > 0)
    }

    /// Manual mapping always wins.
    pub fn set_speaker(&self, slot: usize, name: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO speaker (session_id, slot, name, confidence, source)
             VALUES (?1, ?2, ?3, 1.0, 'manual')
             ON CONFLICT (session_id, slot) DO UPDATE
               SET name = excluded.name, confidence = 1.0, source = 'manual'",
            params![self.session_id, slot as i64, name],
        )?;
        Ok(())
    }

    // ---- marks, labels ----------------------------------------------------------------

    pub fn add_mark(&self, t: f64, note: &str) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO mark (session_id, t, note, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![self.session_id, t, note, now_rfc3339()],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn marks(&self) -> Result<Vec<MarkRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, t, note, created_at FROM mark WHERE session_id = ?1 ORDER BY t",
        )?;
        let rows = stmt.query_map([&self.session_id], |r| {
            Ok(MarkRow {
                id: r.get(0)?,
                t: r.get(1)?,
                note: r.get(2)?,
                created_at: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Label an item (`useful`, `not_useful`, `used`); an empty label clears it.
    pub fn set_label(&self, item_id: i64, label: &str) -> Result<()> {
        if label.is_empty() {
            self.conn
                .execute("DELETE FROM label WHERE item_id = ?1", [item_id])?;
        } else {
            self.conn.execute(
                "INSERT INTO label (item_id, label, at) VALUES (?1, ?2, ?3)
                 ON CONFLICT (item_id) DO UPDATE SET label = excluded.label, at = excluded.at",
                params![item_id, label, now_rfc3339()],
            )?;
        }
        Ok(())
    }

    pub fn labels(&self) -> Result<std::collections::HashMap<i64, String>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT l.item_id, l.label FROM label l JOIN item i ON i.id = l.item_id
             JOIN window w ON w.id = i.window_id WHERE w.session_id = ?1",
        )?;
        let rows = stmt.query_map([&self.session_id], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    // ---- cloud log, debrief ---------------------------------------------------------

    pub fn log_cloud_call(&self, c: &CloudCallRow) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO cloud_call (session_id, at, purpose, model, request_json, response_text,
                input_tokens, output_tokens, cache_read, cache_write, cost_usd, ok, error,
                duration_secs)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                self.session_id,
                c.at,
                c.purpose,
                c.model,
                c.request_json,
                c.response_text,
                c.input_tokens as i64,
                c.output_tokens as i64,
                c.cache_read as i64,
                c.cache_write as i64,
                c.cost_usd,
                c.ok as i64,
                c.error,
                c.duration_secs
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn cloud_calls(&self) -> Result<Vec<CloudCallRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, at, purpose, model, request_json, response_text, input_tokens,
                    output_tokens, cache_read, cache_write, cost_usd, ok, error, duration_secs
             FROM cloud_call WHERE session_id = ?1 ORDER BY id",
        )?;
        let rows = stmt.query_map([&self.session_id], |r| {
            Ok(CloudCallRow {
                id: r.get(0)?,
                at: r.get(1)?,
                purpose: r.get(2)?,
                model: r.get(3)?,
                request_json: r.get(4)?,
                response_text: r.get(5)?,
                input_tokens: r.get::<_, i64>(6)? as u64,
                output_tokens: r.get::<_, i64>(7)? as u64,
                cache_read: r.get::<_, i64>(8)? as u64,
                cache_write: r.get::<_, i64>(9)? as u64,
                cost_usd: r.get(10)?,
                ok: r.get::<_, i64>(11)? != 0,
                error: r.get(12)?,
                duration_secs: r.get(13)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Total cloud spend for this session (USD), and the number of calls for `purpose`.
    pub fn cloud_spend(&self, purpose: Option<&str>) -> Result<(f64, usize)> {
        Ok(self.conn.query_row(
            "SELECT COALESCE(SUM(cost_usd), 0),
                    COALESCE(SUM(CASE WHEN purpose = ?2 THEN 1 ELSE 0 END), 0)
             FROM cloud_call WHERE session_id = ?1",
            params![self.session_id, purpose.unwrap_or("")],
            |r| Ok((r.get::<_, f64>(0)?, r.get::<_, i64>(1)? as usize)),
        )?)
    }

    pub fn set_debrief(&self, json: &serde_json::Value) -> Result<()> {
        self.conn.execute(
            "INSERT INTO debrief (session_id, json, created_at) VALUES (?1, ?2, ?3)
             ON CONFLICT (session_id) DO UPDATE SET json = excluded.json, created_at = excluded.created_at",
            params![self.session_id, json.to_string(), now_rfc3339()],
        )?;
        Ok(())
    }

    pub fn debrief(&self) -> Result<Option<serde_json::Value>> {
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT json FROM debrief WHERE session_id = ?1",
                [&self.session_id],
                |r| r.get(0),
            )
            .optional()?;
        Ok(raw.and_then(|s| serde_json::from_str(&s).ok()))
    }

    // ---- digests ----------------------------------------------------------------------

    /// One digest every ~`digest.secs` of audio: the new curated `summary` (abstract, fed
    /// back to the model), the cumulative `account` (full text, user-facing only), and the
    /// items the LLM surfaced (at most two claims, questions and quotes each). Items are
    /// anchored to the first window of the span; `window_ids` are all windows consumed.
    pub fn store_digest_result(
        &mut self,
        t_start: f64,
        t_end: f64,
        anchor_window_id: i64,
        window_ids: &[i64],
        summary: &str,
        account: &str,
        items: &[ItemRow],
    ) -> Result<i64> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "DELETE FROM item WHERE window_id = ?1 AND type IN ('claim', 'ask', 'quote', 'question')",
            [anchor_window_id],
        )?;
        for it in items {
            tx.execute(
                "INSERT INTO item (window_id, type, text, slot, span_refs_json, relevance_json, escalated)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    anchor_window_id,
                    it.kind,
                    it.text,
                    it.slot.map(|s| s as i64),
                    serde_json::to_string(&it.spans)?,
                    serde_json::to_string(&it.relevance)?,
                    it.escalated as i64
                ],
            )?;
        }
        tx.execute(
            "INSERT INTO digest (session_id, t_start, t_end, summary, account, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![self.session_id, t_start, t_end, summary, account, now_rfc3339()],
        )?;
        let digest_id = tx.last_insert_rowid();
        for id in window_ids {
            tx.execute("UPDATE window SET status = 'done' WHERE id = ?1", [id])?;
        }
        tx.commit()?;
        Ok(digest_id)
    }

    /// Mark a digest's span as failed (extraction error): windows stay pending.
    /// `added` is derived from the previous row's account: the account is append-only, so
    /// this digest's addition is whatever is not the prefix the previous account had.
    pub fn digests(&self) -> Result<Vec<DigestRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, t_start, t_end, summary, account, created_at FROM digest
             WHERE session_id = ?1 ORDER BY id",
        )?;
        let rows = stmt.query_map([&self.session_id], |r| {
            Ok(DigestRow {
                id: r.get(0)?,
                t_start: r.get(1)?,
                t_end: r.get(2)?,
                summary: r.get(3)?,
                account: r.get(4)?,
                added: String::new(),
                created_at: r.get(5)?,
            })
        })?;
        let mut rows: Vec<DigestRow> = rows.collect::<rusqlite::Result<_>>()?;
        let mut prev_account = String::new();
        for d in &mut rows {
            d.added = d
                .account
                .strip_prefix(&prev_account)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&d.account)
                .to_string();
            prev_account = d.account.clone();
        }
        Ok(rows)
    }

    /// The latest curated summary (the abstract), when at least one digest ran.
    pub fn latest_summary(&self) -> Result<Option<String>> {
        Ok(self.digests()?.pop().map(|d| d.summary))
    }

    /// The latest full account (the whole talk so far, cleaned), when at least one digest ran.
    pub fn latest_account(&self) -> Result<Option<String>> {
        Ok(self.digests()?.pop().map(|d| d.account))
    }

    // ---- removing part of a transcript ------------------------------------------------

    /// Remove every segment overlapping `[from, to)` and whatever was derived from it, in
    /// one transaction. `dry_run` rolls back and only reports the counts. Nothing happens
    /// when no segment is in the range.
    ///
    /// The account is cumulative, so every digest that ended after `from` goes,
    /// with the items from those digests on; their windows return to pending so the local
    /// model can rebuild them. The final report, the debrief and the conversation may
    /// quote the removed text, so they go whole. Stored Claude requests and responses are
    /// blanked, keeping tokens and cost so the spend stays right. Follow with
    /// [`Store::compact`], or the text lingers in the file's free pages.
    pub fn remove_range(&mut self, from: f64, to: f64, dry_run: bool) -> Result<RemovalCounts> {
        let removed: Vec<SegmentRow> = self
            .segments()?
            .into_iter()
            .filter(|s| s.t_end > from && s.t_start < to)
            .collect();
        if removed.is_empty() {
            return Ok(RemovalCounts::default());
        }
        let ids: std::collections::HashSet<i64> = removed.iter().map(|s| s.id).collect();

        // Requests are stored as JSON, so look for the text as JSON escapes it. Short
        // segments ("Yes.") would match anything, unless they are all there is.
        let mut escaped: Vec<String> = Vec::new();
        for s in &removed {
            let quoted = serde_json::to_string(s.text.trim())?;
            escaped.push(quoted[1..quoted.len() - 1].to_string());
        }
        let long: Vec<&String> = escaped.iter().filter(|t| t.len() >= 25).collect();
        let needles: Vec<&String> = if long.is_empty() {
            escaped.iter().filter(|t| !t.is_empty()).collect()
        } else {
            long
        };
        let cloud_calls_with_text = self
            .cloud_calls()?
            .iter()
            .filter(|c| needles.iter().any(|t| c.request_json.contains(t.as_str())))
            .count();

        let stale: Vec<DigestRow> = self
            .digests()?
            .into_iter()
            .filter(|d| d.t_end > from)
            .collect();
        let cut = stale.iter().map(|d| d.t_start).reduce(f64::min);
        let items: Vec<i64> = self
            .items()?
            .into_iter()
            .filter(|i| {
                cut.is_some_and(|c| i.spans.t0 >= c)
                    || (i.spans.t1 > from && i.spans.t0 < to)
                    || i.spans.segment_ids.iter().any(|id| ids.contains(id))
            })
            .map(|i| i.id)
            .collect();
        let mut counts = RemovalCounts {
            segments: removed.len(),
            digests: stale.len(),
            items: items.len(),
            qa: self.qa()?.len(),
            final_report: self.final_report()?.is_some(),
            debrief: self.debrief()?.is_some(),
            cloud_calls_with_text,
            ..Default::default()
        };
        let old_end = self.transcript_end()?;
        // Digested windows from the cut on lost their summary, so they all go back to
        // pending; without digests only the windows that overlap the range change.
        let (win_from, win_to) = match cut {
            Some(c) => (c.min(from), f64::MAX),
            None => (from, to),
        };

        let session = self.session_id.clone();
        let tx = self.conn.transaction()?;
        for id in &items {
            tx.execute("DELETE FROM label WHERE item_id = ?1", [id])?;
            tx.execute("DELETE FROM item WHERE id = ?1", [id])?;
        }
        tx.execute(
            "DELETE FROM segment WHERE session_id = ?1 AND t_end > ?2 AND t_start < ?3",
            params![session, from, to],
        )?;
        tx.execute(
            "DELETE FROM digest WHERE session_id = ?1 AND t_end > ?2",
            params![session, from],
        )?;
        tx.execute(
            "UPDATE window SET summary_line = NULL,
                    status = CASE WHEN EXISTS (
                        SELECT 1 FROM segment s
                        WHERE s.session_id = window.session_id
                          AND s.id BETWEEN window.seg_first AND window.seg_last
                    ) THEN 'pending' ELSE 'done' END
             WHERE session_id = ?1 AND t_end > ?2 AND t_start < ?3",
            params![session, win_from, win_to],
        )?;
        tx.execute("DELETE FROM final_report WHERE session_id = ?1", [&session])?;
        tx.execute("DELETE FROM debrief WHERE session_id = ?1", [&session])?;
        tx.execute("DELETE FROM qa WHERE session_id = ?1", [&session])?;
        counts.marks = tx.execute(
            "DELETE FROM mark WHERE session_id = ?1 AND t >= ?2 AND t < ?3",
            params![session, from, to],
        )?;
        counts.speakers = tx.execute(
            "DELETE FROM speaker WHERE session_id = ?1 AND slot NOT IN
                 (SELECT slot FROM segment WHERE session_id = ?1)",
            [&session],
        )?;
        tx.execute(
            "UPDATE cloud_call SET request_json = '{\"removed\":true}', response_text = NULL,
                    error = NULL
             WHERE session_id = ?1",
            [&session],
        )?;
        // Removing the tail shortens the lesson; a cut in the middle keeps the timeline.
        if to >= old_end {
            let new_end: f64 = tx.query_row(
                "SELECT COALESCE(MAX(t_end), 0) FROM segment WHERE session_id = ?1",
                [&session],
                |r| r.get(0),
            )?;
            tx.execute(
                "UPDATE session SET duration_secs = ?1 WHERE id = ?2",
                params![new_end, session],
            )?;
            tx.execute(
                "DELETE FROM recording WHERE session_id = ?1 AND t_start > 0 AND t_start >= ?2",
                params![session, new_end],
            )?;
            tx.execute(
                "UPDATE recording SET t_end = ?1 WHERE session_id = ?2 AND t_end > ?1",
                params![new_end, session],
            )?;
        }
        if dry_run {
            tx.rollback()?;
        } else {
            tx.commit()?;
        }
        Ok(counts)
    }

    /// Rebuild the search indexes and rewrite the database file, so deleted text is gone
    /// from the indexes, the free pages and the write-ahead log.
    pub fn compact(&self) -> Result<()> {
        self.conn.execute_batch(
            "INSERT INTO segment_fts (segment_fts) VALUES ('rebuild');
             INSERT INTO item_fts (item_fts) VALUES ('rebuild');
             VACUUM;",
        )?;
        self.conn
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))?;
        Ok(())
    }

    // ---- manual notes, final report ---------------------------------------------------

    pub fn manual_notes(&self) -> Result<String> {
        Ok(self
            .conn
            .query_row(
                "SELECT notes FROM manual_notes WHERE session_id = ?1",
                [&self.session_id],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or_default())
    }

    pub fn set_manual_notes(&self, notes: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO manual_notes (session_id, notes, updated_at) VALUES (?1, ?2, ?3)
             ON CONFLICT (session_id) DO UPDATE
               SET notes = excluded.notes, updated_at = excluded.updated_at",
            params![self.session_id, notes, now_rfc3339()],
        )?;
        Ok(())
    }

    pub fn set_final_report(&self, json: &serde_json::Value) -> Result<()> {
        self.conn.execute(
            "INSERT INTO final_report (session_id, json, created_at) VALUES (?1, ?2, ?3)
             ON CONFLICT (session_id) DO UPDATE
               SET json = excluded.json, created_at = excluded.created_at",
            params![self.session_id, json.to_string(), now_rfc3339()],
        )?;
        Ok(())
    }

    pub fn final_report(&self) -> Result<Option<serde_json::Value>> {
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT json FROM final_report WHERE session_id = ?1",
                [&self.session_id],
                |r| r.get(0),
            )
            .optional()?;
        Ok(raw.and_then(|s| serde_json::from_str(&s).ok()))
    }

    // ---- follow-up questions ----------------------------------------------------------

    pub fn add_qa(&self, question: &str, answer: &str, model: &str, reply_to: Option<i64>) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO qa (session_id, at, question, answer, model, reply_to) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![self.session_id, now_rfc3339(), question, answer, model, reply_to],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn qa(&self) -> Result<Vec<QaRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, at, question, answer, model, reply_to FROM qa WHERE session_id = ?1 ORDER BY id",
        )?;
        let rows = stmt.query_map([&self.session_id], |r| {
            Ok(QaRow {
                id: r.get(0)?,
                at: r.get(1)?,
                question: r.get(2)?,
                answer: r.get(3)?,
                model: r.get(4)?,
                reply_to: r.get(5)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    // ---- search ---------------------------------------------------------------------

    /// Full-text search over segments and items. Every whitespace-separated term must
    /// match (terms are quoted, so FTS5 operators in user input are taken literally).
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchHit>> {
        let fts_query = query
            .split_whitespace()
            .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
            .collect::<Vec<_>>()
            .join(" ");
        if fts_query.is_empty() {
            return Ok(Vec::new());
        }
        let mut hits = Vec::new();
        {
            let mut stmt = self.conn.prepare_cached(
                "SELECT s.id, s.slot, s.t_start, s.t_end, s.text, s.overlap_flag,
                        snippet(segment_fts, 0, '**', '**', '…', 12)
                 FROM segment_fts JOIN segment s ON s.id = segment_fts.rowid
                 WHERE segment_fts MATCH ?1 AND s.session_id = ?2
                 ORDER BY rank LIMIT ?3",
            )?;
            let rows = stmt.query_map(params![fts_query, self.session_id, limit as i64], |r| {
                Ok(SearchHit::Segment {
                    row: segment_row(r)?,
                    snippet: r.get(6)?,
                })
            })?;
            hits.extend(rows.collect::<rusqlite::Result<Vec<_>>>()?);
        }
        {
            let mut stmt = self.conn.prepare_cached(
                "SELECT i.id, i.window_id, i.type, i.text, i.slot, i.span_refs_json, i.relevance_json,
                        i.escalated, snippet(item_fts, 0, '**', '**', '…', 12)
                 FROM item_fts JOIN item i ON i.id = item_fts.rowid
                 JOIN window w ON w.id = i.window_id
                 WHERE item_fts MATCH ?1 AND w.session_id = ?2
                 ORDER BY rank LIMIT ?3",
            )?;
            let rows = stmt.query_map(params![fts_query, self.session_id, limit as i64], |r| {
                Ok(SearchHit::Item {
                    row: item_row(r)?,
                    snippet: r.get(8)?,
                })
            })?;
            hits.extend(rows.collect::<rusqlite::Result<Vec<_>>>()?);
        }
        Ok(hits)
    }
}

pub fn now_rfc3339() -> String {
    chrono::Local::now().to_rfc3339()
}

fn meta_json(v: &serde_json::Value) -> String {
    if v.is_null() {
        "{}".into()
    } else {
        v.to_string()
    }
}

fn configure(conn: &Connection) -> Result<()> {
    conn.busy_timeout(Duration::from_secs(10))?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "foreign_keys", "ON")?;
    Ok(())
}

/// Columns added after a database file was created: schema.sql only creates tables, so
/// older files get the new columns here, once, on open.
fn migrate(conn: &Connection) -> Result<()> {
    let mut stmt = conn.prepare("PRAGMA table_info(session)")?;
    let cols = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if !cols.iter().any(|c| c == "course") {
        conn.execute_batch("ALTER TABLE session ADD COLUMN course TEXT")?;
    }
    if !cols.iter().any(|c| c == "kept_unassigned") {
        conn.execute_batch("ALTER TABLE session ADD COLUMN kept_unassigned INTEGER NOT NULL DEFAULT 0")?;
    }
    if !cols.iter().any(|c| c == "cloud_override") {
        conn.execute_batch("ALTER TABLE session ADD COLUMN cloud_override INTEGER")?;
    }
    let mut stmt = conn.prepare("PRAGMA table_info(cloud_call)")?;
    let cols = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if !cols.iter().any(|c| c == "duration_secs") {
        conn.execute_batch("ALTER TABLE cloud_call ADD COLUMN duration_secs REAL")?;
    }
    let mut stmt = conn.prepare("PRAGMA table_info(digest)")?;
    let cols = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if !cols.iter().any(|c| c == "account") {
        conn.execute_batch("ALTER TABLE digest ADD COLUMN account TEXT NOT NULL DEFAULT ''")?;
    }
    let mut stmt = conn.prepare("PRAGMA table_info(qa)")?;
    let cols = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if !cols.iter().any(|c| c == "reply_to") {
        conn.execute_batch("ALTER TABLE qa ADD COLUMN reply_to INTEGER")?;
    }
    Ok(())
}

fn segment_row(r: &rusqlite::Row) -> rusqlite::Result<SegmentRow> {
    Ok(SegmentRow {
        id: r.get(0)?,
        slot: r.get::<_, i64>(1)? as usize,
        t_start: r.get(2)?,
        t_end: r.get(3)?,
        text: r.get(4)?,
        overlap: r.get::<_, i64>(5)? != 0,
    })
}

fn item_row(r: &rusqlite::Row) -> rusqlite::Result<ItemRow> {
    let json_err = |i, e: serde_json::Error| {
        rusqlite::Error::FromSqlConversionFailure(i, rusqlite::types::Type::Text, Box::new(e))
    };
    let spans: String = r.get(5)?;
    let relevance: String = r.get(6)?;
    Ok(ItemRow {
        id: r.get(0)?,
        window_id: r.get(1)?,
        kind: r.get(2)?,
        text: r.get(3)?,
        slot: r.get::<_, Option<i64>>(4)?.map(|s| s as usize),
        spans: serde_json::from_str(&spans).map_err(|e| json_err(5, e))?,
        relevance: serde_json::from_str(&relevance).map_err(|e| json_err(6, e))?,
        escalated: r.get::<_, i64>(7)? != 0,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn meta() -> SessionMeta {
        SessionMeta {
            id: "test".into(),
            title: "Test session".into(),
            source_mode: "file".into(),
            source_path: Some("talk.wav".into()),
            started_at: "2026-10-01T10:00:00Z".into(),
            ..Default::default()
        }
    }

    pub fn seg(slot: usize, t0: f64, t1: f64, text: &str) -> Segment {
        Segment {
            slot,
            t_start: t0,
            t_end: t1,
            text: text.into(),
            overlap: false,
        }
    }

    pub fn item(window_id: i64, kind: &str, text: &str, ids: Vec<i64>, importance: f64) -> ItemRow {
        let mut relevance = serde_json::Map::new();
        relevance.insert("importance".into(), importance.into());
        ItemRow {
            id: 0,
            window_id,
            kind: kind.into(),
            text: text.into(),
            slot: Some(0),
            spans: SpanRefs {
                segment_ids: ids,
                t0: 0.0,
                t1: 1.0,
            },
            relevance,
            escalated: false,
        }
    }

    #[test]
    fn recordings_track_capture_runs() {
        let s = Store::create_in_memory(&meta()).unwrap();
        let r1 = s
            .start_recording(0.0, "2026-10-16T14:00:00+02:00")
            .unwrap();
        s.insert_segment(&seg(0, 0.0, 4.0, "Part one.")).unwrap();
        s.finish_recording(r1, "2026-10-16T14:30:00+02:00", 1800.0)
            .unwrap();
        let r2 = s
            .start_recording(1800.0, "2026-10-16T15:10:00+02:00")
            .unwrap();
        assert_eq!(r2, r1 + 1);
        let rs = s.recordings().unwrap();
        assert_eq!(rs.len(), 2);
        assert_eq!(rs[0].t_start, 0.0);
        assert_eq!(rs[0].ended_at.as_deref(), Some("2026-10-16T14:30:00+02:00"));
        assert_eq!(rs[1].t_start, 1800.0);
        assert!(rs[1].ended_at.is_none(), "the resumed run is still open");
    }

    #[test]
    fn segments_windows_items_roundtrip() {
        let mut s = Store::create_in_memory(&meta()).unwrap();
        let a = s
            .insert_segment(&seg(0, 0.0, 2.0, "Welcome to the panel."))
            .unwrap();
        let b = s
            .insert_segment(&seg(1, 2.5, 5.0, "Thanks, I work on speculative decoding."))
            .unwrap();
        assert_eq!(s.segments().unwrap().len(), 2);
        assert_eq!(
            b,
            a + 1,
            "ids must be segment rowids even when a speaker row is created"
        );
        assert_eq!(s.segments_in_range(a, b).unwrap().len(), 2);
        assert_eq!(s.speakers().unwrap().len(), 2);

        let w = s.insert_window(0.0, 5.0, a, b).unwrap();
        assert_eq!(s.unfinished_windows().unwrap().len(), 1);
        s.store_window_result(
            w,
            "Intro",
            &[item(w, "claim", "Works on decoding", vec![b], 0.8)],
        )
        .unwrap();
        assert!(s.unfinished_windows().unwrap().is_empty());
        let items = s.items().unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].importance(), 0.8);
        assert_eq!(items[0].spans.segment_ids, vec![b]);

        // Re-extraction replaces items instead of duplicating them.
        s.store_window_result(
            w,
            "Intro",
            &[item(w, "ask", "Who is hiring?", vec![a], 0.5)],
        )
        .unwrap();
        let items = s.items().unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].kind, "ask");
    }

    #[test]
    fn fts_search_finds_segments_and_items() {
        let mut s = Store::create_in_memory(&meta()).unwrap();
        let a = s
            .insert_segment(&seg(
                0,
                0.0,
                2.0,
                "Speculative decoding speeds up inference.",
            ))
            .unwrap();
        s.insert_segment(&seg(1, 2.0, 4.0, "Quantization is another option."))
            .unwrap();
        let w = s.insert_window(0.0, 4.0, a, a + 1).unwrap();
        s.store_window_result(
            w,
            "x",
            &[item(w, "claim", "Decoding is faster", vec![a], 0.5)],
        )
        .unwrap();

        let hits = s.search("decoding", 10).unwrap();
        assert_eq!(hits.len(), 2);
        assert!(matches!(&hits[0], SearchHit::Segment { row, snippet }
            if row.id == a && snippet.contains("**decoding**")));
        assert!(matches!(&hits[1], SearchHit::Item { .. }));
        assert!(s.search("speculative quantization", 10).unwrap().is_empty());
        // FTS operators in user input are not interpreted.
        assert!(s.search("decoding\" OR \"x", 10).is_ok());
    }

    #[test]
    fn speaker_proposals_respect_confidence_and_manual() {
        let s = Store::create_in_memory(&meta()).unwrap();
        s.insert_segment(&seg(2, 0.0, 1.0, "hi")).unwrap();
        assert!(s.propose_speaker(2, "Alice", 0.6, "self-intro").unwrap());
        assert!(!s.propose_speaker(2, "Bob", 0.5, "self-intro").unwrap());
        s.set_speaker(2, "Alicia").unwrap();
        assert!(!s.propose_speaker(2, "Carol", 0.9, "self-intro").unwrap());
        let sp = s.speakers().unwrap();
        assert_eq!(sp[0].name.as_deref(), Some("Alicia"));
        assert_eq!(sp[0].source.as_deref(), Some("manual"));
    }

    #[test]
    fn reextraction_keeps_cloud_items_and_logs_cost() {
        let mut s = Store::create_in_memory(&meta()).unwrap();
        let a = s
            .insert_segment(&seg(0, 0.0, 2.0, "We need GPUs."))
            .unwrap();
        let w = s.insert_window(0.0, 2.0, a, a).unwrap();
        s.store_window_result(w, "x", &[item(w, "ask", "Needs GPUs", vec![a], 0.6)])
            .unwrap();
        let ask = s.items().unwrap()[0].id;
        let mut t = item(w, "takeaway", "Offer my cluster", vec![a], 0.9);
        t.relevance.insert("source_item".into(), ask.into());
        let tid = s.insert_item(&t).unwrap();
        s.set_item_escalated(ask).unwrap();
        s.set_label(tid, "useful").unwrap();
        s.store_window_result(w, "x", &[item(w, "claim", "GPUs are scarce", vec![a], 0.5)])
            .unwrap();
        let kinds: Vec<String> = s.items().unwrap().into_iter().map(|i| i.kind).collect();
        assert_eq!(kinds, vec!["takeaway", "claim"]);
        assert_eq!(s.labels().unwrap()[&tid], "useful");

        s.log_cloud_call(&CloudCallRow {
            purpose: "takeaway".into(),
            model: "m".into(),
            request_json: "{}".into(),
            cost_usd: 0.02,
            ok: true,
            duration_secs: Some(12.5),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(s.cloud_calls().unwrap()[0].duration_secs, Some(12.5));
        let (spent, n) = s.cloud_spend(Some("takeaway")).unwrap();
        assert!((spent - 0.02).abs() < 1e-12);
        assert_eq!(n, 1);
        s.add_mark(12.5, "good point").unwrap();
        assert_eq!(s.marks().unwrap()[0].note, "good point");
        s.set_debrief(&serde_json::json!({"takeaways": []}))
            .unwrap();
        assert!(s.debrief().unwrap().is_some());
    }

    #[test]
    fn reopen_file_database() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.sqlite");
        {
            let s = Store::create(&path, &meta()).unwrap();
            s.insert_segment(&seg(0, 0.0, 1.0, "hello")).unwrap();
        }
        let s = Store::open(&path).unwrap();
        assert_eq!(s.session_id(), "test");
        assert_eq!(s.session().unwrap().title, "Test session");
        assert_eq!(s.segments().unwrap()[0].text, "hello");
        assert!(Store::create(&path, &meta()).is_err());
    }

    #[test]
    fn session_records_its_course() {
        let mut m = meta();
        m.course = Some("rust-async".into());
        let s = Store::create_in_memory(&m).unwrap();
        assert_eq!(s.session().unwrap().course.as_deref(), Some("rust-async"));
        let s = Store::create_in_memory(&meta()).unwrap();
        assert_eq!(s.session().unwrap().course, None);
    }

    #[test]
    fn session_can_be_renamed() {
        let s = Store::create_in_memory(&meta()).unwrap();
        s.set_title("Renamed lesson").unwrap();
        assert_eq!(s.session().unwrap().title, "Renamed lesson");
        assert_eq!(s.session_id(), "test", "the id (file name) stays");
    }

    #[test]
    fn session_course_can_be_assigned_and_cleared_later() {
        let mut m = meta();
        m.event_meta = serde_json::json!({"title": "Ad-hoc lesson"});
        let s = Store::create_in_memory(&m).unwrap();
        s.set_course(Some("rust-async")).unwrap();
        let meta = s.session().unwrap();
        assert_eq!(meta.course.as_deref(), Some("rust-async"));
        assert_eq!(meta.event_meta["course"].as_str(), Some("rust-async"));
        assert_eq!(meta.event_meta["title"].as_str(), Some("Ad-hoc lesson"));
        s.set_course(None).unwrap();
        let meta = s.session().unwrap();
        assert_eq!(meta.course, None);
        assert!(meta.event_meta.get("course").is_none());
        assert_eq!(meta.event_meta["title"].as_str(), Some("Ad-hoc lesson"));
    }

    #[test]
    fn opening_an_older_database_adds_the_course_column() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.sqlite");
        {
            let s = Store::create(&path, &meta()).unwrap();
            // Simulate a file from before the course column existed.
            s.conn.execute_batch("ALTER TABLE session DROP COLUMN course").unwrap();
            s.conn.execute_batch("ALTER TABLE session DROP COLUMN kept_unassigned").unwrap();
        }
        let s = Store::open(&path).unwrap();
        let m = s.session().unwrap();
        assert_eq!(m.course, None);
        assert!(!m.kept_unassigned, "the migrated column defaults to false");
    }

    #[test]
    fn kept_unassigned_marks_only_explicitly_moved_lessons() {
        let s = Store::create_in_memory(&meta()).unwrap();
        assert!(!s.session().unwrap().kept_unassigned, "a fresh lesson was never assigned, not kept");
        s.set_kept_unassigned(true).unwrap();
        assert!(s.session().unwrap().kept_unassigned);
        // Joining a course clears the mark again.
        s.set_course(Some("rust-async")).unwrap();
        s.set_kept_unassigned(false).unwrap();
        let m = s.session().unwrap();
        assert_eq!(m.course.as_deref(), Some("rust-async"));
        assert!(!m.kept_unassigned);
    }
}
