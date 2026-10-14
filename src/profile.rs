//! The "me" profile (M2).
//!
//! - `profile.toml`: the curated profile (summary + themes). Hand-editable; it is the
//!   static prompt prefix for relevance scoring and cloud calls, so it stays small.
//! - `corpus.sqlite`: chunks of my own documents (CV, READMEs, papers, notes) with
//!   embeddings, used to match talk items to concrete evidence about me.
//!
//! `distill` proposes a new `profile.toml` from the corpus; the caller shows the diff and
//! asks before writing it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::Config;
use crate::embed::{self, EmbedClient};
use crate::llm::JsonModel;
use crate::text::{chunk_text, html_to_text, slug, truncate_chars};

pub const PROFILE_FILE: &str = "profile.toml";
pub const CORPUS_FILE: &str = "corpus.sqlite";

/// File types `tl profile add` reads.
pub const DOC_EXTENSIONS: [&str; 10] = [
    "md", "markdown", "txt", "rst", "tex", "org", "pdf", "html", "htm", "adoc",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThemeKind {
    /// Topics I want to learn about.
    Interest,
    /// What I can offer others (matched against speakers' asks).
    Capability,
    /// Current goals (e.g. job search, finding collaborators).
    Goal,
    /// Open problems I am working on.
    Problem,
}

impl ThemeKind {
    pub const ALL: [&str; 4] = ["interest", "capability", "goal", "problem"];

    pub fn as_str(self) -> &'static str {
        match self {
            ThemeKind::Interest => "interest",
            ThemeKind::Capability => "capability",
            ThemeKind::Goal => "goal",
            ThemeKind::Problem => "problem",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "interest" => Some(Self::Interest),
            "capability" => Some(Self::Capability),
            "goal" => Some(Self::Goal),
            "problem" => Some(Self::Problem),
            _ => None,
        }
    }
}

fn default_weight() -> f64 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Theme {
    /// Short slug, stable across refreshes (scores are stored under it).
    pub id: String,
    pub kind: ThemeKind,
    pub title: String,
    pub description: String,
    /// Multiplies this theme's scores (e.g. 1.5 for job search while it matters).
    #[serde(default = "default_weight")]
    pub weight: f64,
}

impl Theme {
    /// Text embedded for this theme.
    pub fn embed_text(&self) -> String {
        format!("{}: {}", self.title, self.description)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Profile {
    #[serde(default)]
    pub name: String,
    /// A few sentences about me.
    #[serde(default)]
    pub summary: String,
    #[serde(default, rename = "theme")]
    pub themes: Vec<Theme>,
}

impl Profile {
    pub fn path(cfg: &Config) -> PathBuf {
        cfg.profile.dir.join(PROFILE_FILE)
    }

    /// `None` when no profile has been written yet.
    pub fn load(cfg: &Config) -> Result<Option<Self>> {
        let path = Self::path(cfg);
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path)?;
        let p: Profile =
            toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        p.validate()?;
        Ok(Some(p))
    }

    pub fn validate(&self) -> Result<()> {
        let mut seen = std::collections::HashSet::new();
        for t in &self.themes {
            if t.id.is_empty() || !t.id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
                bail!("theme id {:?} must be a slug (a-z, 0-9, -)", t.id);
            }
            if !seen.insert(&t.id) {
                bail!("duplicate theme id {:?}", t.id);
            }
            if !(t.weight.is_finite() && t.weight >= 0.0) {
                bail!("theme {:?} has an invalid weight", t.id);
            }
        }
        Ok(())
    }

    pub fn to_toml(&self) -> Result<String> {
        Ok(format!(
            "# Talk Listener profile. Edit freely: ids are stable keys for scores; weight scales\n\
             # a theme's relevance (0 disables it). `tl profile distill` proposes updates.\n\n{}",
            toml::to_string_pretty(self)?
        ))
    }

    pub fn save(&self, cfg: &Config) -> Result<PathBuf> {
        self.validate()?;
        let path = Self::path(cfg);
        std::fs::create_dir_all(&cfg.profile.dir)?;
        std::fs::write(&path, self.to_toml()?)?;
        Ok(path)
    }

    pub fn theme(&self, id: &str) -> Option<&Theme> {
        self.themes.iter().find(|t| t.id == id)
    }

    /// Deterministic text used as the static prompt prefix (local KV cache and cloud
    /// prompt cache both depend on it being byte-identical between calls).
    pub fn render(&self) -> String {
        let mut s = String::new();
        if !self.name.is_empty() {
            s.push_str(&format!("Name: {}\n", self.name));
        }
        if !self.summary.is_empty() {
            s.push_str(&format!("About me: {}\n", self.summary.trim()));
        }
        for kind in ThemeKind::ALL {
            let themes: Vec<&Theme> = self
                .themes
                .iter()
                .filter(|t| t.kind.as_str() == kind && t.weight > 0.0)
                .collect();
            if themes.is_empty() {
                continue;
            }
            let heading = match kind {
                "interest" => "Interests",
                "capability" => "Capabilities (what I can offer)",
                "goal" => "Current goals",
                _ => "Open problems I work on",
            };
            s.push_str(&format!("\n{heading}:\n"));
            for t in themes {
                s.push_str(&format!(
                    "- [{}] {}: {}\n",
                    t.id,
                    t.title,
                    t.description.trim()
                ));
            }
        }
        s
    }

    /// Themes in use (weight > 0).
    pub fn active_themes(&self) -> impl Iterator<Item = &Theme> {
        self.themes.iter().filter(|t| t.weight > 0.0)
    }
}

// ---- corpus -----------------------------------------------------------------------------

const CORPUS_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS doc (
    id       INTEGER PRIMARY KEY,
    path     TEXT NOT NULL UNIQUE,
    title    TEXT NOT NULL,
    chars    INTEGER NOT NULL,
    added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunk (
    id        INTEGER PRIMARY KEY,
    doc_id    INTEGER NOT NULL REFERENCES doc(id) ON DELETE CASCADE,
    seq       INTEGER NOT NULL,
    text      TEXT NOT NULL,
    embedding BLOB NOT NULL
);
-- Theme embeddings, keyed by the exact text embedded (re-embedded when a theme changes).
CREATE TABLE IF NOT EXISTS theme_embedding (
    text      TEXT PRIMARY KEY,
    embedding BLOB NOT NULL
);
";

#[derive(Debug, Clone, Serialize)]
pub struct DocRow {
    pub id: i64,
    pub path: String,
    pub title: String,
    pub chars: i64,
    pub chunks: i64,
    pub added_at: String,
}

#[derive(Debug, Clone)]
pub struct Chunk {
    pub id: i64,
    pub doc_title: String,
    pub text: String,
    pub embedding: Vec<f32>,
}

pub struct Corpus {
    conn: Connection,
}

impl Corpus {
    pub fn open(cfg: &Config) -> Result<Self> {
        std::fs::create_dir_all(&cfg.profile.dir)?;
        let path = cfg.profile.dir.join(CORPUS_FILE);
        let conn =
            Connection::open(&path).with_context(|| format!("opening {}", path.display()))?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.execute_batch(CORPUS_SCHEMA)?;
        Ok(Self { conn })
    }

    pub fn docs(&self) -> Result<Vec<DocRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT d.id, d.path, d.title, d.chars, COUNT(c.id), d.added_at
             FROM doc d LEFT JOIN chunk c ON c.doc_id = d.id GROUP BY d.id ORDER BY d.id",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(DocRow {
                id: r.get(0)?,
                path: r.get(1)?,
                title: r.get(2)?,
                chars: r.get(3)?,
                chunks: r.get(4)?,
                added_at: r.get(5)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Replace a document's chunks (re-adding a path refreshes it).
    pub fn put_document(
        &mut self,
        path: &str,
        title: &str,
        text_chars: usize,
        chunks: &[String],
        embeddings: &[Vec<f32>],
    ) -> Result<i64> {
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM doc WHERE path = ?1", [path])?;
        tx.execute(
            "INSERT INTO doc (path, title, chars, added_at) VALUES (?1, ?2, ?3, ?4)",
            params![path, title, text_chars as i64, crate::store::now_rfc3339()],
        )?;
        let doc_id = tx.last_insert_rowid();
        for (i, (c, e)) in chunks.iter().zip(embeddings).enumerate() {
            tx.execute(
                "INSERT INTO chunk (doc_id, seq, text, embedding) VALUES (?1, ?2, ?3, ?4)",
                params![doc_id, i as i64, c, embed::to_blob(e)],
            )?;
        }
        tx.commit()?;
        Ok(doc_id)
    }

    /// Remove documents whose path equals or starts with `path`; returns how many.
    pub fn remove(&self, path: &str) -> Result<usize> {
        Ok(self.conn.execute(
            "DELETE FROM doc WHERE path = ?1 OR path LIKE ?2",
            params![path, format!("{}/%", path.trim_end_matches('/'))],
        )?)
    }

    pub fn chunks(&self) -> Result<Vec<Chunk>> {
        let mut stmt = self.conn.prepare(
            "SELECT c.id, d.title, c.text, c.embedding FROM chunk c JOIN doc d ON d.id = c.doc_id
             ORDER BY c.doc_id, c.seq",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(Chunk {
                id: r.get(0)?,
                doc_title: r.get(1)?,
                text: r.get(2)?,
                embedding: embed::from_blob(&r.get::<_, Vec<u8>>(3)?),
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Full text of every document, in order, for distillation.
    pub fn documents_text(&self) -> Result<Vec<(String, String)>> {
        let mut out: Vec<(String, String)> = Vec::new();
        let mut last_doc = -1i64;
        let mut stmt = self.conn.prepare(
            "SELECT d.id, d.title, c.text FROM chunk c JOIN doc d ON d.id = c.doc_id
             ORDER BY c.doc_id, c.seq",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(r) = rows.next()? {
            let (id, title, text): (i64, String, String) = (r.get(0)?, r.get(1)?, r.get(2)?);
            if id != last_doc {
                out.push((title, String::new()));
                last_doc = id;
            }
            let doc = &mut out.last_mut().unwrap().1;
            if !doc.is_empty() {
                doc.push_str("\n\n");
            }
            doc.push_str(&text);
        }
        Ok(out)
    }

    /// Embeddings for the given theme texts, computing and caching missing ones.
    pub fn theme_embeddings(&self, embed: &EmbedClient, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut known: HashMap<String, Vec<f32>> = HashMap::new();
        for t in texts {
            let e: Option<Vec<u8>> = self
                .conn
                .query_row(
                    "SELECT embedding FROM theme_embedding WHERE text = ?1",
                    [t],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(e) = e {
                known.insert(t.clone(), embed::from_blob(&e));
            }
        }
        let missing: Vec<String> = texts
            .iter()
            .filter(|t| !known.contains_key(*t))
            .cloned()
            .collect();
        if !missing.is_empty() {
            for (t, e) in missing.iter().zip(embed.embed_docs(&missing)?) {
                self.conn.execute(
                    "INSERT OR REPLACE INTO theme_embedding (text, embedding) VALUES (?1, ?2)",
                    params![t, embed::to_blob(&e)],
                )?;
                known.insert(t.clone(), e);
            }
        }
        Ok(texts.iter().map(|t| known[t].clone()).collect())
    }
}

/// Text of a document by extension (`pdftotext` for PDFs). Returns (title, text).
pub fn read_document(path: &Path) -> Result<(String, String)> {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let title = path
        .file_name()
        .map_or("document".into(), |n| n.to_string_lossy().into_owned());
    let text = match ext.as_str() {
        "pdf" => {
            let out = Command::new("pdftotext")
                .args(["-enc", "UTF-8"])
                .arg(path)
                .arg("-")
                .output()
                .context("running pdftotext (install poppler-utils)")?;
            if !out.status.success() {
                bail!(
                    "pdftotext failed on {}: {}",
                    path.display(),
                    String::from_utf8_lossy(&out.stderr).trim()
                );
            }
            // pdftotext separates paragraphs with single newlines and pages with \f.
            String::from_utf8_lossy(&out.stdout)
                .replace('\u{c}', "\n\n")
                .lines()
                .map(str::trim_end)
                .collect::<Vec<_>>()
                .join("\n")
        }
        "html" | "htm" => html_to_text(&std::fs::read_to_string(path)?).replace('\n', "\n\n"),
        _ => std::fs::read_to_string(path)
            .with_context(|| format!("reading {} as text", path.display()))?,
    };
    Ok((title, text))
}

/// Expand directories into the documents inside them (recursively, by extension).
pub fn expand_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for p in paths {
        if p.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(p)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|e| {
                    !e.file_name()
                        .is_some_and(|n| n.to_string_lossy().starts_with('.'))
                })
                .collect();
            entries.sort();
            let files: Vec<PathBuf> = entries.iter().filter(|e| e.is_file()).cloned().collect();
            let dirs: Vec<PathBuf> = entries.into_iter().filter(|e| e.is_dir()).collect();
            out.extend(files.into_iter().filter(|f| {
                f.extension().is_some_and(|e| {
                    DOC_EXTENSIONS.contains(&e.to_string_lossy().to_lowercase().as_str())
                })
            }));
            out.extend(expand_paths(&dirs)?);
        } else if p.is_file() {
            out.push(p.clone());
        } else {
            bail!("no such file or directory: {}", p.display());
        }
    }
    Ok(out)
}

/// Read, chunk and embed documents into the corpus. Returns (documents, chunks) added.
pub fn add_documents(
    cfg: &Config,
    embed: &EmbedClient,
    paths: &[PathBuf],
) -> Result<(usize, usize)> {
    let mut corpus = Corpus::open(cfg)?;
    let (mut docs, mut chunks_total) = (0, 0);
    for path in expand_paths(paths)? {
        let (title, text) = match read_document(&path) {
            Ok(x) => x,
            Err(e) => {
                tracing::warn!("skipping {}: {e:#}", path.display());
                continue;
            }
        };
        let chunks = chunk_text(&text, cfg.profile.chunk_chars);
        if chunks.is_empty() {
            tracing::warn!("skipping {}: no text", path.display());
            continue;
        }
        let embeddings = embed.embed_docs(&chunks)?;
        let key = std::fs::canonicalize(&path)
            .unwrap_or(path.clone())
            .display()
            .to_string();
        corpus.put_document(&key, &title, text.chars().count(), &chunks, &embeddings)?;
        tracing::info!("{key}: {} chunks", chunks.len());
        docs += 1;
        chunks_total += chunks.len();
    }
    Ok((docs, chunks_total))
}

// ---- distillation -----------------------------------------------------------------------

const DISTILL_MAP_SYSTEM: &str = "\
You help build a compact professional profile of the document's author, used later to \
decide which statements at conferences matter to them. From the document, extract themes:
- interest: topics the author wants to learn about or follows closely
- capability: skills, tools, results or resources the author can offer others
- goal: what the author is currently trying to achieve (role search, collaborators, funding, ...)
- problem: open problems the author is working on
Each theme: a short title (max 8 words) and a one-sentence description concrete enough to \
recognise a related statement. Prefer specific themes over generic ones (\"speculative \
decoding for LLM inference\" over \"AI\"). Only use what the document supports.";

const DISTILL_MERGE_SYSTEM: &str = "\
You merge candidate themes, extracted from several documents by the same author, into one \
curated profile. Merge duplicates and near-duplicates, drop vague or one-off themes, keep \
the most specific wording. Return at most 20 themes, each with a short lowercase id slug \
(a-z, 0-9, hyphens; reuse an existing id when a theme matches one), a kind, a title (max 8 \
words) and a one-sentence description. Also write a 2–3 sentence summary of who the author \
is professionally.";

fn theme_schema(with_id: bool, max_items: usize) -> Value {
    let mut props = serde_json::Map::new();
    if with_id {
        props.insert("id".into(), json!({"type": "string", "maxLength": 40}));
    }
    props.insert(
        "kind".into(),
        json!({"type": "string", "enum": ThemeKind::ALL}),
    );
    props.insert("title".into(), json!({"type": "string", "maxLength": 80}));
    props.insert(
        "description".into(),
        json!({"type": "string", "maxLength": 260}),
    );
    let required: Vec<&str> = props.keys().map(String::as_str).collect();
    json!({
        "type": "object",
        "properties": {
            "summary": {"type": "string", "maxLength": 600},
            "themes": {"type": "array", "maxItems": max_items, "items": {
                "type": "object",
                "properties": props,
                "required": required,
                "additionalProperties": false,
            }},
        },
        "required": ["summary", "themes"],
        "additionalProperties": false,
    })
}

#[derive(Debug, Clone, Deserialize)]
struct Candidate {
    #[serde(default)]
    id: String,
    kind: String,
    title: String,
    description: String,
}

#[derive(Debug, Clone, Deserialize)]
struct DistillOut {
    #[serde(default)]
    summary: String,
    #[serde(default)]
    themes: Vec<Candidate>,
}

/// Propose a profile from the corpus with `model` (local LLM or Claude). Weights and the
/// name are carried over from `current` for themes whose id survives.
pub fn distill(cfg: &Config, model: &dyn JsonModel, current: Option<&Profile>) -> Result<Profile> {
    let corpus = Corpus::open(cfg)?;
    let docs = corpus.documents_text()?;
    if docs.is_empty() {
        bail!("the corpus is empty; add documents with `tl profile add <files>`");
    }
    let budget = model.max_input_chars();
    // Map: themes per document part.
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut summaries: Vec<String> = Vec::new();
    for (title, text) in &docs {
        let parts = split_for_budget(text, budget);
        for (i, part) in parts.iter().enumerate() {
            tracing::info!("distilling {title} ({}/{})", i + 1, parts.len());
            let user = format!("Document: {title}\n\n{part}");
            let v = model.json(
                "profile-distill",
                DISTILL_MAP_SYSTEM,
                &user,
                &theme_schema(false, 8),
                1500,
            )?;
            let out: DistillOut = serde_json::from_value(v).context("distill output")?;
            summaries.push(out.summary);
            candidates.extend(out.themes);
        }
    }
    // Reduce: merge (in rounds if the list is long).
    let existing: String = current
        .map(|p| {
            p.themes
                .iter()
                .map(|t| format!("- {} ({}): {}", t.id, t.kind.as_str(), t.title))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    let mut merged: DistillOut;
    loop {
        let listing: Vec<String> = candidates
            .iter()
            .map(|c| format!("- {} | {} | {}", c.kind, c.title, c.description))
            .collect();
        let batch_size = listing
            .iter()
            .scan(0usize, |acc, l| {
                *acc += l.len() + 1;
                Some(*acc)
            })
            .take_while(|&n| n < budget.saturating_sub(4000))
            .count()
            .max(2);
        let batch: Vec<String> = listing.iter().take(batch_size).cloned().collect();
        let mut user = String::new();
        if !existing.is_empty() {
            user.push_str(&format!(
                "Existing profile themes (reuse their ids):\n{existing}\n\n"
            ));
        }
        user.push_str(&format!(
            "Per-document summaries:\n{}\n\nCandidate themes (kind | title | description):\n{}",
            summaries
                .iter()
                .filter(|s| !s.is_empty())
                .map(|s| format!("- {}", truncate_chars(s, 400)))
                .collect::<Vec<_>>()
                .join("\n"),
            batch.join("\n")
        ));
        merged = serde_json::from_value(model.json(
            "profile-merge",
            DISTILL_MERGE_SYSTEM,
            &user,
            &theme_schema(true, 20),
            3000,
        )?)
        .context("merge output")?;
        if batch_size >= candidates.len() {
            break;
        }
        // Fold the merged result back in and continue with the rest.
        let rest = candidates.split_off(batch_size);
        candidates = merged.themes.clone();
        candidates.extend(rest);
        summaries = vec![merged.summary.clone()];
    }

    let mut profile = Profile {
        name: current.map(|p| p.name.clone()).unwrap_or_default(),
        summary: merged.summary.trim().to_string(),
        themes: Vec::new(),
    };
    for c in merged.themes {
        let Some(kind) = ThemeKind::parse(&c.kind) else {
            continue;
        };
        let mut id = slug(if c.id.trim().is_empty() {
            &c.title
        } else {
            &c.id
        });
        while profile.themes.iter().any(|t| t.id == id) {
            id.push_str("-2");
        }
        let weight = current.and_then(|p| p.theme(&id)).map_or(1.0, |t| t.weight);
        profile.themes.push(Theme {
            id,
            kind,
            title: c.title.trim().to_string(),
            description: c.description.trim().to_string(),
            weight,
        });
    }
    profile.validate()?;
    Ok(profile)
}

/// Split text into parts of at most `budget` characters, on paragraph boundaries.
fn split_for_budget(text: &str, budget: usize) -> Vec<String> {
    let budget = budget.saturating_sub(2000).max(2000);
    if text.chars().count() <= budget {
        return vec![text.to_string()];
    }
    chunk_text(text, budget)
}

// ---- interview ---------------------------------------------------------------------------

/// Answers to the profile interview (`tl profile interview`, or the UI's Profile tab).
/// Each list holds one theme per entry, in your own words.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct InterviewAnswers {
    pub name: String,
    /// Who you are, in a sentence or two.
    pub about: String,
    pub interests: Vec<String>,
    pub capabilities: Vec<String>,
    pub goals: Vec<String>,
    pub problems: Vec<String>,
}

/// The questions, in order, with the theme kind each list answer becomes.
pub const INTERVIEW: [(ThemeKind, &str); 4] = [
    (
        ThemeKind::Interest,
        "What do you want to learn about or follow closely? (topics, techniques, debates)",
    ),
    (
        ThemeKind::Capability,
        "What can you offer others? (skills, tools you built, results, data, resources)",
    ),
    (
        ThemeKind::Goal,
        "What are you trying to achieve right now? (a new role, collaborators, users, funding)",
    ),
    (
        ThemeKind::Problem,
        "Which open problems are you working on, that a speaker might help with?",
    ),
];

impl InterviewAnswers {
    pub fn list(&self, kind: ThemeKind) -> &[String] {
        match kind {
            ThemeKind::Interest => &self.interests,
            ThemeKind::Capability => &self.capabilities,
            ThemeKind::Goal => &self.goals,
            ThemeKind::Problem => &self.problems,
        }
    }

    pub fn list_mut(&mut self, kind: ThemeKind) -> &mut Vec<String> {
        match kind {
            ThemeKind::Interest => &mut self.interests,
            ThemeKind::Capability => &mut self.capabilities,
            ThemeKind::Goal => &mut self.goals,
            ThemeKind::Problem => &mut self.problems,
        }
    }
}

const EXPAND_SYSTEM: &str = "\
You help someone describe their professional themes so that statements at conferences can \
be matched to them. For each numbered theme, written in their own words, write one sentence \
(at most 30 words) saying concretely what it covers, including closely related terms a \
speaker might use. Stay faithful to their wording; do not add claims about them.";

/// Add the interview answers to `current` (or start a new profile). Each answer becomes a
/// theme titled in the person's own words; when `model` is given, it writes a fuller
/// description per new theme (which helps matching). Existing themes are kept.
pub fn from_answers(
    answers: &InterviewAnswers,
    current: Option<&Profile>,
    model: Option<&dyn JsonModel>,
) -> Result<Profile> {
    let mut p = current.cloned().unwrap_or_default();
    if !answers.name.trim().is_empty() {
        p.name = answers.name.trim().to_string();
    }
    if !answers.about.trim().is_empty() {
        p.summary = answers.about.trim().to_string();
    }
    let first_new = p.themes.len();
    for (kind, _) in INTERVIEW {
        for raw in answers.list(kind) {
            let line = raw.trim().trim_start_matches(['-', '*', '•']).trim();
            if line.is_empty() {
                continue;
            }
            let title = if line.split_whitespace().count() > 10 {
                line.split_whitespace()
                    .take(8)
                    .collect::<Vec<_>>()
                    .join(" ")
                    + "…"
            } else {
                line.to_string()
            };
            let mut id = slug(&title.replace('…', ""));
            if p.themes
                .iter()
                .any(|t| t.title.eq_ignore_ascii_case(&title))
            {
                continue;
            }
            while p.themes.iter().any(|t| t.id == id) {
                id.push_str("-2");
            }
            p.themes.push(Theme {
                id,
                kind,
                title,
                description: line.to_string(),
                weight: 1.0,
            });
        }
    }
    if let Some(model) = model
        && p.themes.len() > first_new
    {
        let new = &p.themes[first_new..];
        let mut user = String::new();
        if !p.summary.is_empty() {
            user.push_str(&format!("About them: {}\n\n", p.summary));
        }
        user.push_str("Themes:\n");
        for (i, t) in new.iter().enumerate() {
            user.push_str(&format!(
                "{}. ({}) {}\n",
                i + 1,
                t.kind.as_str(),
                t.description
            ));
        }
        let schema = json!({
            "type": "object",
            "properties": {"themes": {"type": "array", "maxItems": new.len(), "items": {
                "type": "object",
                "properties": {"n": {"type": "integer"}, "description": {"type": "string", "maxLength": 260}},
                "required": ["n", "description"],
                "additionalProperties": false,
            }}},
            "required": ["themes"],
            "additionalProperties": false,
        });
        match model.json("profile-interview", EXPAND_SYSTEM, &user, &schema, 1500) {
            Ok(v) => {
                for t in v["themes"].as_array().into_iter().flatten() {
                    let (Some(n), Some(d)) = (t["n"].as_u64(), t["description"].as_str()) else {
                        continue;
                    };
                    let d = d.trim();
                    if let Some(theme) = (n as usize)
                        .checked_sub(1)
                        .and_then(|k| p.themes.get_mut(first_new + k))
                        && !d.is_empty()
                    {
                        theme.description = d.to_string();
                    }
                }
            }
            Err(e) => {
                tracing::warn!("could not expand theme descriptions ({e:#}); keeping your wording")
            }
        }
    }
    p.validate()?;
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Profile {
        toml::from_str(
            r#"
            name = "Ada"
            summary = "Inference engineer."
            [[theme]]
            id = "spec-decoding"
            kind = "interest"
            title = "Speculative decoding"
            description = "Draft-model and self-speculative decoding for LLM inference."
            [[theme]]
            id = "rust-audio"
            kind = "capability"
            title = "Rust audio pipelines"
            description = "Real-time ASR and diarization in Rust on CPU."
            weight = 1.5
            [[theme]]
            id = "old"
            kind = "goal"
            title = "Old goal"
            description = "Disabled."
            weight = 0
            "#,
        )
        .unwrap()
    }

    #[test]
    fn profile_roundtrip_and_render() {
        let p = sample();
        p.validate().unwrap();
        assert_eq!(p.themes[0].weight, 1.0, "default weight");
        let back: Profile = toml::from_str(&p.to_toml().unwrap()).unwrap();
        assert_eq!(back, p);
        let r = p.render();
        assert!(r.contains("About me: Inference engineer."));
        assert!(r.contains("Interests:\n- [spec-decoding] Speculative decoding:"));
        assert!(r.contains("Capabilities (what I can offer):\n- [rust-audio]"));
        assert!(!r.contains("Old goal"), "weight 0 themes are left out");
        assert_eq!(r, p.render(), "deterministic");
    }

    #[test]
    fn interview_answers_become_themes() {
        let a = InterviewAnswers {
            name: "Ada".into(),
            about: "Inference engineer in Zurich.".into(),
            interests: vec!["- Speculative decoding".into(), "".into()],
            capabilities: vec!["Rust audio pipelines".into()],
            goals: vec!["Find a senior ML systems role in Zurich or remote, ideally on inference infrastructure".into()],
            problems: vec![],
        };
        let p = from_answers(&a, Some(&sample()), None).unwrap();
        assert_eq!(p.summary, "Inference engineer in Zurich.");
        // "Speculative decoding" and "Rust audio pipelines" already exist (same titles).
        assert_eq!(p.themes.len(), sample().themes.len() + 1);
        let goal = p.themes.last().unwrap();
        assert_eq!(goal.kind, ThemeKind::Goal);
        assert!(goal.title.ends_with('…') && goal.title.split_whitespace().count() == 8);
        assert!(goal.description.starts_with("Find a senior"));
        assert!(goal.id.starts_with("find-a-senior"));
        let fresh = from_answers(&a, None, None).unwrap();
        assert_eq!(fresh.themes[0].id, "speculative-decoding");
        assert_eq!(fresh.themes.len(), 3);
    }

    #[test]
    fn rejects_bad_ids() {
        let mut p = sample();
        p.themes[1].id = "spec-decoding".into();
        assert!(p.validate().is_err());
        p.themes[1].id = "Bad Id".into();
        assert!(p.validate().is_err());
    }

    #[test]
    fn corpus_stores_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.profile.dir = dir.path().into();
        let mut c = Corpus::open(&cfg).unwrap();
        let chunks = vec!["first part".to_string(), "second part".to_string()];
        let embs = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        c.put_document("/x/cv.md", "cv.md", 21, &chunks, &embs)
            .unwrap();
        c.put_document("/x/cv.md", "cv.md", 21, &chunks, &embs)
            .unwrap();
        assert_eq!(c.docs().unwrap().len(), 1, "re-adding replaces");
        assert_eq!(c.chunks().unwrap().len(), 2);
        assert_eq!(
            c.documents_text().unwrap()[0].1,
            "first part\n\nsecond part"
        );
        assert_eq!(c.remove("/x").unwrap(), 1);
        assert!(c.chunks().unwrap().is_empty());
    }
}
