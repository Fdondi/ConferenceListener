-- One SQLite file per lesson (the data model's middle level: a course groups lessons,
-- a lesson groups recordings). Timestamps are seconds from the start of the audio.
PRAGMA user_version = 9;

CREATE TABLE IF NOT EXISTS session (
    id              TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    source_mode     TEXT NOT NULL,          -- 'file' | 'mic'
    source_path     TEXT,
    started_at      TEXT NOT NULL,          -- RFC 3339
    duration_secs   REAL,
    language        TEXT,
    event_meta_json TEXT NOT NULL DEFAULT '{}',
    asr_model       TEXT,
    diar_model      TEXT,
    llm_model       TEXT,
    course          TEXT,                   -- course slug this lesson belongs to, if any
    kept_unassigned INTEGER NOT NULL DEFAULT 0, -- explicitly moved out of a course ("keep unassigned")
    cloud_override  INTEGER                 -- NULL follows the course, 0 offline, 1 Claude allowed
);

-- One row per recording: a continuous capture run — the original live lesson and each
-- `tl live --resume` of it. t_start / t_end are where the run's audio lands on the
-- lesson's transcript timeline.
CREATE TABLE IF NOT EXISTS recording (
    id          INTEGER PRIMARY KEY,
    session_id  TEXT NOT NULL,
    started_at  TEXT NOT NULL,          -- RFC 3339
    ended_at    TEXT,                   -- NULL while (or if) the run never finished
    t_start     REAL NOT NULL,
    t_end       REAL
);

-- Diarizer slot -> name. source: 'priming' | 'self-intro' | 'moderator-intro' | 'manual'
CREATE TABLE IF NOT EXISTS speaker (
    session_id  TEXT NOT NULL,
    slot        INTEGER NOT NULL,
    name        TEXT,
    confidence  REAL NOT NULL DEFAULT 0,
    source      TEXT,
    PRIMARY KEY (session_id, slot)
);

CREATE TABLE IF NOT EXISTS segment (
    id           INTEGER PRIMARY KEY,
    session_id   TEXT NOT NULL,
    slot         INTEGER NOT NULL,
    t_start      REAL NOT NULL,
    t_end        REAL NOT NULL,
    text         TEXT NOT NULL,
    lang         TEXT,
    confidence   REAL,
    overlap_flag INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS segment_time ON segment (session_id, t_start);

-- Topic windows fed to the local LLM. Segments seg_first..=seg_last belong to the window.
CREATE TABLE IF NOT EXISTS window (
    id           INTEGER PRIMARY KEY,
    session_id   TEXT NOT NULL,
    t_start      REAL NOT NULL,
    t_end        REAL NOT NULL,
    seg_first    INTEGER NOT NULL,
    seg_last     INTEGER NOT NULL,
    summary_line TEXT,
    status       TEXT NOT NULL DEFAULT 'pending'   -- 'pending' | 'done' | 'failed'
);

-- type ∈ {claim, ask, quote} (local LLM, per window) and {takeaway, hook, question} (cloud)
CREATE TABLE IF NOT EXISTS item (
    id             INTEGER PRIMARY KEY,
    window_id      INTEGER NOT NULL REFERENCES window(id),
    type           TEXT NOT NULL,
    text           TEXT NOT NULL,
    slot           INTEGER,
    span_refs_json TEXT NOT NULL,   -- {"segment_ids":[..],"t0":..,"t1":..}
    relevance_json TEXT NOT NULL,   -- {"importance":0.7, "for_me":0.8, "themes":{..}, "sim":{..}, ...}
    escalated      INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS item_window ON item (window_id);

-- Curated digests: every ~10 minutes the LLM writes a new `summary` (the compact abstract
-- shown on top and fed back to the model) and appends to the running `account` (the full
-- text shown to the user, never fed back). Digest items live in `item`, anchored to the
-- first window of the span.
CREATE TABLE IF NOT EXISTS digest (
    id          INTEGER PRIMARY KEY,
    session_id  TEXT NOT NULL,
    t_start     REAL NOT NULL,
    t_end       REAL NOT NULL,
    summary     TEXT NOT NULL,
    account     TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);

-- My manual notes for a session (pasted at the end; may be inaccurate).
CREATE TABLE IF NOT EXISTS manual_notes (
    session_id  TEXT PRIMARY KEY,
    notes       TEXT NOT NULL DEFAULT '',
    updated_at  TEXT NOT NULL
);

-- Final reconciled report (summary, key points, kept quotes/questions, follow-ups).
CREATE TABLE IF NOT EXISTS final_report (
    session_id TEXT PRIMARY KEY,
    json       TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Follow-up questions about the talk, asked after finalizing, with the answers.
-- Finalizing again folds them into the final report. `reply_to` links a reply to the
-- turn it answers, so a conversation threads under its first question.
CREATE TABLE IF NOT EXISTS qa (
    id         INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    at         TEXT NOT NULL,
    question   TEXT NOT NULL,
    answer     TEXT NOT NULL,
    model      TEXT NOT NULL,     -- who answered: a Claude model id, or the local LLM
    reply_to   INTEGER            -- the qa row this turn replies to, NULL for a new question
);

-- Unused in session files: the profile corpus lives in <profile.dir>/corpus.sqlite.
CREATE TABLE IF NOT EXISTS profile_chunk (
    id        INTEGER PRIMARY KEY,
    text      TEXT NOT NULL,
    embedding BLOB
);

-- "Mark this moment" (live) or manual bookmarks.
CREATE TABLE IF NOT EXISTS mark (
    id         INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    t          REAL NOT NULL,
    note       TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

-- My judgement of an item, for relevance evaluation: 'useful' | 'not_useful' | 'used'.
CREATE TABLE IF NOT EXISTS label (
    item_id INTEGER PRIMARY KEY REFERENCES item(id) ON DELETE CASCADE,
    label   TEXT NOT NULL,
    at      TEXT NOT NULL
);

-- Every cloud call: exactly what left the device, and what it cost.
CREATE TABLE IF NOT EXISTS cloud_call (
    id            INTEGER PRIMARY KEY,
    session_id    TEXT NOT NULL,
    at            TEXT NOT NULL,
    purpose       TEXT NOT NULL,          -- 'takeaway' | 'question' | 'debrief' | ...
    model         TEXT NOT NULL,
    request_json  TEXT NOT NULL,
    response_text TEXT,
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read    INTEGER NOT NULL DEFAULT 0,
    cache_write   INTEGER NOT NULL DEFAULT 0,
    cost_usd      REAL NOT NULL DEFAULT 0,
    ok            INTEGER NOT NULL,
    error         TEXT,
    duration_secs REAL                    -- NULL on calls from before it was recorded
);

-- End-of-session debrief (cloud): ranked takeaways, hooks per speaker, follow-ups.
CREATE TABLE IF NOT EXISTS debrief (
    session_id TEXT PRIMARY KEY,
    json       TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS segment_fts USING fts5(text, content='segment', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS segment_ai AFTER INSERT ON segment BEGIN
    INSERT INTO segment_fts (rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS segment_ad AFTER DELETE ON segment BEGIN
    INSERT INTO segment_fts (segment_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS item_fts USING fts5(text, content='item', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS item_ai AFTER INSERT ON item BEGIN
    INSERT INTO item_fts (rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS item_ad AFTER DELETE ON item BEGIN
    INSERT INTO item_fts (item_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
