//! Local web UI (M3): before (priming), during (transcript, speaker map, highlight or
//! comment for Claude, marks), after (final report, transcript, removing part of it,
//! cross-session search, export).
//!
//! A small synchronous HTTP server on localhost. POSTs must carry `X-TL: 1` (a custom
//! header, so other web pages cannot forge requests without a CORS preflight we never
//! grant) and the Host must be local (no DNS rebinding).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response, Server};

use crate::config::Config;
use crate::course::{self, Course};
use crate::pipeline::{self, Analyzer, LiveOptions, LiveState};
use crate::prime::{self, PrimeRequest};
use crate::profile::{Corpus, Profile};
use crate::store::Store;
use crate::{report, search};

const INDEX: &str = include_str!("ui/index.html");

pub struct App {
    cfg: Config,
    pub live: Arc<LiveState>,
    live_thread: Mutex<Option<thread::JoinHandle<()>>>,
    /// Created on first use (loads the profile and connects to the model servers).
    analyzer: Mutex<Option<Arc<Analyzer>>>,
}

impl App {
    pub fn new(cfg: &Config, live: Arc<LiveState>) -> Arc<Self> {
        Arc::new(Self {
            cfg: cfg.clone(),
            live,
            live_thread: Mutex::new(None),
            analyzer: Mutex::new(None),
        })
    }

    fn analyzer(&self) -> Result<Arc<Analyzer>> {
        let mut a = self.analyzer.lock().unwrap();
        if a.is_none() {
            *a = Some(Arc::new(Analyzer::new(&self.cfg, false, true, None, None)?));
        }
        Ok(a.as_ref().unwrap().clone())
    }

    /// Drop the cached analyzer so the next use loads the new profile (or model choice).
    fn profile_changed(&self) {
        *self.analyzer.lock().unwrap() = None;
    }

    fn session_path(&self, id: &str) -> Result<PathBuf> {
        if id.is_empty()
            || !id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
            || id.contains("..")
        {
            bail!("bad session id {id:?}");
        }
        let p = self.cfg.storage.sessions_dir.join(format!("{id}.sqlite"));
        if !p.exists() {
            bail!("no session {id}");
        }
        Ok(p)
    }

    fn store(&self, id: &str) -> Result<Store> {
        Store::open(&self.session_path(id)?)
    }
}

/// Serve until the process exits. Returns the bound address once listening.
pub fn spawn(app: Arc<App>) -> Result<String> {
    let server = Server::http(&app.cfg.ui.bind)
        .map_err(|e| anyhow!("cannot listen on {}: {e}", app.cfg.ui.bind))?;
    let addr = server
        .server_addr()
        .to_ip()
        .map_or(app.cfg.ui.bind.clone(), |a| a.to_string());
    thread::Builder::new().name("http".into()).spawn(move || {
        for req in server.incoming_requests() {
            let app = app.clone();
            thread::spawn(move || handle(&app, req));
        }
    })?;
    Ok(format!("http://{addr}/"))
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).unwrap()
}

fn json_response(status: u16, v: &Value) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_string(v.to_string())
        .with_status_code(status)
        .with_header(header("Content-Type", "application/json; charset=utf-8"))
        .with_header(header("Cache-Control", "no-store"))
}

fn handle(app: &App, mut req: Request) {
    let host_ok = req
        .headers()
        .iter()
        .find(|h| h.field.equiv("Host"))
        .map(|h| {
            let host = h.value.as_str();
            let name = host.rsplit_once(':').map_or(host, |(n, _)| n);
            matches!(name, "localhost" | "127.0.0.1" | "[::1]")
        })
        .unwrap_or(false);
    if !host_ok {
        let _ = req.respond(json_response(403, &json!({"error": "local access only"})));
        return;
    }
    let url = req.url().to_string();
    let (path, query) = url.split_once('?').unwrap_or((&url, ""));
    let q = parse_query(query);
    let method = req.method().clone();

    if method == Method::Get && (path == "/" || path == "/index.html") {
        let page = INDEX.replace("{{VERSION}}", crate::VERSION);
        let _ = req.respond(
            Response::from_string(page)
                .with_header(header("Content-Type", "text/html; charset=utf-8"))
                .with_header(header("Cache-Control", "no-store")),
        );
        return;
    }
    if method == Method::Get && path == "/api/report.md" {
        let r = q
            .get("id")
            .context("missing id")
            .and_then(|id| Ok((id.clone(), report::render(&app.store(id)?)?)));
        let _ = match r {
            Ok((id, md)) => req.respond(
                Response::from_string(md)
                    .with_header(header("Content-Type", "text/markdown; charset=utf-8"))
                    .with_header(header(
                        "Content-Disposition",
                        &format!("attachment; filename=\"{id}.md\""),
                    )),
            ),
            Err(e) => req.respond(json_response(400, &json!({"error": format!("{e:#}")}))),
        };
        return;
    }

    let body: Value = if method == Method::Post {
        let csrf = req
            .headers()
            .iter()
            .any(|h| h.field.equiv("X-TL") && h.value.as_str() == "1");
        if !csrf {
            let _ = req.respond(json_response(403, &json!({"error": "missing X-TL header"})));
            return;
        }
        let mut s = String::new();
        let _ = req.as_reader().read_to_string(&mut s);
        serde_json::from_str(&s).unwrap_or(Value::Null)
    } else {
        Value::Null
    };

    let result = route(app, &method, path, &q, &body);
    let resp = match result {
        Ok(v) => json_response(200, &v),
        Err(e) => {
            tracing::warn!("{path}: {e:#}");
            json_response(400, &json!({"error": format!("{e:#}")}))
        }
    };
    let _ = req.respond(resp);
}

fn s<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    v[k].as_str().with_context(|| format!("missing {k}"))
}

fn strings(v: &Value) -> Vec<String> {
    match v {
        Value::Array(a) => a
            .iter()
            .filter_map(|x| x.as_str())
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect(),
        Value::String(s) => s
            .lines()
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn route(
    app: &App,
    method: &Method,
    path: &str,
    q: &HashMap<String, String>,
    body: &Value,
) -> Result<Value> {
    let qid = || q.get("id").map(String::as_str).context("missing id");
    match (method, path) {
        (Method::Get, "/api/status") => {
            let profile = Profile::load(&app.cfg).ok().flatten();
            let docs = Corpus::open(&app.cfg)
                .and_then(|c| c.docs())
                .map(|d| d.len())
                .unwrap_or(0);
            let llm = crate::llm::LlamaClient::new(&app.cfg.llm)?.healthy();
            let embed = crate::embed::EmbedClient::new(&app.cfg.embed)?.healthy();
            let cloud = crate::cloud::CloudClient::from_config(&app.cfg)?.is_some();
            Ok(json!({
                "live": app.live.snapshot(),
                "llm": llm,
                "embed": embed,
                // Claude usable now: credentials, and not switched to the local model.
                "cloud": cloud,
                "cloud_credentials": app.cfg.cloud.enabled
                    && crate::cloud::CloudClient::has_credentials(),
                "choice": crate::cloud::choice(&app.cfg),
                "models": crate::cloud::MODELS
                    .iter()
                    .map(|(id, label)| json!({"id": id, "label": label}))
                    .collect::<Vec<_>>(),
                "efforts": crate::cloud::EFFORTS,
                "llm_server": {
                    "settings": crate::model_servers::llm_settings(&app.cfg),
                    // Restart still due: the server tl started runs with older settings.
                    "pending": crate::model_servers::llm_settings_pending(&app.cfg),
                },
                "spent_process_usd": crate::cloud::process_spend_usd(),
                "budget_usd": app.cfg.cloud.session_budget_usd,
                "hit_score": app.cfg.profile.hit_score,
                "profile": profile.map(|p| json!({"name": p.name, "themes": p.themes.len()})),
                "corpus_docs": docs,
            }))
        }
        (Method::Get, "/api/sessions") => Ok(json!(search::list_sessions(&app.cfg))),
        (Method::Get, "/api/courses") => Ok(json!(search::list_courses(&app.cfg))),
        (Method::Get, "/api/session") => {
            session_json(app, qid()?, q.get("seg").and_then(|x| x.parse().ok()))
        }
        (Method::Get, "/api/search") => {
            let query = q.get("q").map(String::as_str).unwrap_or("");
            let hits = match q.get("id").map(String::as_str) {
                Some("all") | None => search::search_all(&app.cfg, query, 20),
                Some(id) => search::search_session(&app.session_path(id)?, query, 50)?,
            };
            Ok(json!(hits))
        }
        (Method::Post, "/api/speaker") => {
            let store = app.store(s(body, "id")?)?;
            let slot = body["slot"].as_u64().context("missing slot")? as usize;
            let name = s(body, "name")?.trim();
            if name.is_empty() {
                bail!("empty name");
            }
            store.set_speaker(slot, name)?;
            Ok(json!({"ok": true}))
        }
        (Method::Post, "/api/label") => {
            let store = app.store(s(body, "id")?)?;
            store.set_label(
                body["item"].as_i64().context("missing item")?,
                s(body, "label")?,
            )?;
            Ok(json!({"ok": true}))
        }
        (Method::Post, "/api/mark") => {
            let id = s(body, "id")?;
            let store = app.store(id)?;
            let snap = app.live.snapshot();
            let t = match body["t"].as_f64() {
                Some(t) => t,
                None if snap.running && snap.session_id.as_deref() == Some(id) => snap.position,
                None => store.last_segments(1)?.first().map_or(0.0, |s| s.t_end),
            };
            let mid = store.add_mark(t, body["note"].as_str().unwrap_or("").trim())?;
            Ok(json!({"id": mid, "t": t}))
        }
        (Method::Post, "/api/debrief") => {
            let store = app.store(s(body, "id")?)?;
            let a = app.analyzer()?;
            let esc = a
                .escalator()
                .context("Claude is not available: set ANTHROPIC_API_KEY, or pick a Claude model in the header")?;
            let d = esc.debrief(&store)?;
            let path = app.session_path(s(body, "id")?)?.with_extension("md");
            std::fs::write(path, report::render(&store)?)?;
            Ok(d)
        }
        (Method::Get, "/api/notes") => {
            let store = app.store(qid()?)?;
            Ok(json!({"notes": store.manual_notes()?}))
        }
        (Method::Post, "/api/notes") => {
            let store = app.store(s(body, "id")?)?;
            store.set_manual_notes(body["notes"].as_str().unwrap_or(""))?;
            Ok(json!({"ok": true}))
        }
        // The final pass, by Claude when `cloud::route` allows and otherwise the local LLM.
        // `notes` (optional) replaces the stored notes first. Finalizing the session that
        // is still live ends the lecture: the mic stops capturing immediately, and
        // finalize waits for the pipeline to drain, so the report covers the whole talk.
        (Method::Post, "/api/finalize") => {
            let id = s(body, "id")?;
            let notes = body["notes"].as_str().map(str::to_string);
            let snap = app.live.snapshot();
            if snap.running && snap.session_id.as_deref() == Some(id) {
                app.live.request_stop();
            }
            let path = app.session_path(id)?;
            crate::finalize::finalize(&app.cfg, &path, notes.as_deref(), true)
        }
        // A request about the talk, during it or after: a highlighted passage (`t0`, `t1`),
        // a `comment`, or both, and optionally `reply_to` — the stored turn this one answers,
        // so a conversation can continue under its answer. Finalizing folds the conversation
        // into the report.
        (Method::Post, "/api/ask") => {
            let path = app.session_path(s(body, "id")?)?;
            let comment = body["comment"].as_str().unwrap_or("");
            let passage = body["t0"].as_f64().zip(body["t1"].as_f64());
            let reply_to = body["reply_to"].as_i64();
            crate::ask::ask(&app.cfg, &path, comment, passage, reply_to, true)
        }
        // This lesson's Claude setting: `allow` true (even if its course is offline), false
        // (offline), or null (follow the course).
        (Method::Post, "/api/session/cloud") => {
            let store = app.store(s(body, "id")?)?;
            let allow = match body.get("allow") {
                Some(Value::Bool(b)) => Some(*b),
                Some(Value::Null) => None,
                _ => bail!("allow must be true, false or null"),
            };
            store.set_cloud_override(allow)?;
            Ok(json!({"ok": true, "cloud_override": allow}))
        }
        // Remove part of the transcript and everything derived from it. `to` absent means
        // up to the end. Nothing changes unless `dry_run` is explicitly false.
        (Method::Post, "/api/session/remove") => {
            let id = s(body, "id")?;
            let snap = app.live.snapshot();
            if snap.running && snap.session_id.as_deref() == Some(id) {
                bail!("this session is still recording: stop it first");
            }
            let path = app.session_path(id)?;
            let from = body["from"].as_f64().context("missing from (seconds)")?;
            let dry_run = body["dry_run"].as_bool().unwrap_or(true);
            let r = crate::removal::remove_range(&app.cfg, &path, from, body["to"].as_f64(), dry_run)?;
            Ok(serde_json::to_value(r)?)
        }
        // The header's model picker: Claude Haiku / Sonnet / Opus and effort, or the
        // local LLM. Applies from the next call, also inside a running session.
        (Method::Post, "/api/choice") => {
            let c: crate::cloud::Choice =
                serde_json::from_value(body.clone()).context("provider, model, effort")?;
            crate::cloud::set_choice(&app.cfg, &c)?;
            // The cached analyzer decided at creation whether it has a cloud client.
            app.profile_changed();
            Ok(json!({"choice": c}))
        }
        // The header's local LLM settings: context and KV cache type. A server tl started
        // restarts with them now if idle, else before its next request.
        (Method::Post, "/api/llm-server") => {
            let mut s = crate::model_servers::llm_settings(&app.cfg);
            let num = |k: &str| body[k].as_u64().map(|n| u32::try_from(n).unwrap_or(u32::MAX));
            if let Some(n) = num("ctx_size") {
                s.ctx_size = n;
            }
            if let Some(n) = num("parallel") {
                s.parallel = n;
            }
            if let Some(k) = body["kv_cache"].as_str() {
                s.kv_cache = k.to_string();
            }
            let applied = crate::model_servers::set_llm_settings(&app.cfg, &s)?;
            Ok(json!({"settings": s, "status": applied.code(), "message": applied.message()}))
        }
        // Manually run the digest now, on whatever windows are waiting (the During
        // tab's "Digest now" button). Returns how many spans were digested.
        (Method::Post, "/api/digest") => {
            let id = s(body, "id")?;
            let mut store = app.store(id)?;
            let pending = store.unfinished_windows()?;
            if pending.is_empty() {
                return Ok(json!({
                    "digested": 0,
                    "message": "nothing new since the last digest; waiting for the next stretch of speech"
                }));
            }
            crate::model_servers::ensure_for_work()?;
            let analyzer = Analyzer::for_session(&app.cfg, &store)?;
            if analyzer.llm.is_none() {
                bail!("llama-server not reachable at {}", app.cfg.llm.url);
            }
            let spans = pipeline::cut_spans(pending, app.cfg.digest.secs);
            let mut stats = pipeline::ExtractStats::default();
            for span in &spans {
                analyzer.digest(&mut store, span, &mut stats)?;
            }
            tracing::info!(
                "manual digest of {id}: {} spans, {} failed",
                stats.done,
                stats.failed
            );
            Ok(json!({
                "digested": stats.done,
                "failed": stats.failed,
                "message": if stats.done > 0 {
                    format!("{} digest(s) run", stats.done)
                } else {
                    "the digest failed; see the server log".into()
                }
            }))
        }
        // Every prepared course (even before its first lesson), for the pickers.
        (Method::Get, "/api/course-list") => Ok(json!(search::course_overview(&app.cfg))),
        // One course's full preset: pages, recording rules, vocabulary, speakers.
        (Method::Get, "/api/course") => {
            let slug = q.get("slug").context("missing slug")?;
            let c = Course::load(&app.cfg, slug)?
                .with_context(|| format!("no course {slug:?} in {}", app.cfg.storage.courses_dir.display()))?;
            Ok(serde_json::to_value(c)?)
        }
        // The course scheduled at this moment (in a slot or starting within
        // AUTO_ASSIGN_SOON_MINUTES), for auto-assigning a new live session. The UI
        // pre-selects it and lets the user confirm or change it.
        (Method::Get, "/api/course/now") => {
            let found = course::course_for_now(&app.cfg, &chrono::Local::now());
            match found {
                Some((c, in_progress, slot)) => Ok(json!({
                    "course": c, "in_progress": in_progress, "slot": slot,
                })),
                None => Ok(json!({"course": null, "in_progress": false, "slot": ""})),
            }
        }
        // "Prepare course": fetch the event pages now and open or extend the course's
        // preset with what they say — URLs, recording rules, vocabulary, speakers.
        // These are per-course; sessions never re-enter them.
        (Method::Post, "/api/course/prepare") => {
            let slug = s(body, "slug")?.trim().to_string();
            // An offline course stays off Claude here too, whatever the ticks say.
            let offline = Course::load(&app.cfg, &slug)?.is_some_and(|c| c.offline);
            let req = PrimeRequest {
                title: body["title"]
                    .as_str()
                    .map(str::to_string)
                    .filter(|s| !s.trim().is_empty()),
                urls: strings(&body["urls"]),
                rules_urls: strings(&body["rules_urls"]),
                // Speakers named here are added to the course permanently.
                speakers: strings(&body["speakers"]),
                languages: strings(&body["languages"]),
                // The vocabulary tally is kept under the course slug.
                tag: Some(slug.clone()),
                course: Some(slug.clone()),
                cloud_hooks: !offline && body["cloud_hooks"].as_bool().unwrap_or(false),
            };
            let use_cloud =
                !offline && body["cloud"].as_bool().unwrap_or(app.cfg.priming.use_cloud);
            let mut p = if use_cloud {
                let c = crate::cloud::CloudClient::require(&app.cfg)?;
                prime::prime(&app.cfg, &c, &req)?
            } else {
                if !req.urls.is_empty() {
                    crate::model_servers::ensure_llm()?;
                }
                let c = crate::llm::LlamaClient::new(&app.cfg.llm)?;
                if !c.healthy() && !req.urls.is_empty() {
                    bail!("llama-server is not running (scripts/start-servers.sh)");
                }
                prime::prime(&app.cfg, &c, &req)?
            };
            if let Some(profile) = Profile::load(&app.cfg)? {
                let cloud = if req.cloud_hooks {
                    Some(crate::cloud::CloudClient::require(&app.cfg)?)
                } else {
                    None
                };
                if let Err(e) = prime::shortlist(&app.cfg, &mut p, &profile, cloud.as_ref()) {
                    tracing::warn!("shortlist: {e:#}");
                }
            }
            let c = Course::open_for_prime(&app.cfg, &slug, &p)?;
            tracing::info!(
                "course {}: {} words in the shared preset, {} pages",
                c.slug,
                c.vocabulary.len(),
                c.urls.len()
            );
            Ok(json!({"course": c}))
        }
        // Open a new, empty course preset (no pages read yet) so sessions can be
        // assigned to it right away; "Prepare course" in the Before tab extends it
        // later without overwriting the title.
        (Method::Post, "/api/course/create") => {
            let slug = s(body, "slug")?.trim().to_string();
            let title = body["title"].as_str().unwrap_or("").trim().to_string();
            let c = Course::create(&app.cfg, &slug, &title)?;
            tracing::info!("course {}: opened empty (title {title:?})", c.slug);
            Ok(json!({"course": c}))
        }
        // Assign sessions to a course — e.g. lessons recorded before their course
        // existed — or remove them from it (`course: null`). One batch, one call.
        (Method::Post, "/api/sessions/course") => {
            let ids: Vec<String> = match &body["ids"] {
                Value::Array(a) => a
                    .iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect(),
                _ => bail!("missing ids (array of session ids)"),
            };
            if ids.is_empty() {
                bail!("no sessions given");
            }
            let course = match body
                .get("course")
                .context("missing course (a slug, or null to remove the course)")?
            {
                Value::Null => None,
                Value::String(s) if s.trim().is_empty() => None,
                Value::String(s) => Some(s.trim().to_string()),
                _ => bail!("course must be a slug or null"),
            };
            if let Some(slug) = &course
                && Course::load(&app.cfg, slug)?.is_none()
            {
                bail!(
                    "no course {slug:?} in {} (create it first)",
                    app.cfg.storage.courses_dir.display()
                );
            }
            let mut assigned = 0;
            for id in &ids {
                let store = app.store(id)?;
                store.set_course(course.as_deref())?;
                // `course: null` means the user chose "keep unassigned": those lessons go
                // to the bottom list of the Courses page; joining a course clears the mark.
                store.set_kept_unassigned(course.is_none())?;
                assigned += 1;
            }
            tracing::info!(
                "course {:?}: {assigned} session(s) assigned",
                course.as_deref().unwrap_or("<none>")
            );
            Ok(json!({"ok": true, "assigned": assigned, "course": course}))
        }
        // Rename a session (its title) from the Courses tab.
        (Method::Post, "/api/session/title") => {
            let id = s(body, "id")?;
            let title = s(body, "title")?.trim();
            if title.is_empty() {
                bail!("empty title");
            }
            app.store(id)?.set_title(title)?;
            Ok(json!({"ok": true, "id": id, "title": title}))
        }
        // Rename a course (title and/or slug). A slug change moves the preset file and
        // re-points the lessons that belonged to the old slug.
        (Method::Post, "/api/course/rename") => {
            let slug = s(body, "slug")?.trim().to_string();
            let mut c = Course::load(&app.cfg, &slug)?.with_context(|| {
                format!(
                    "no course {slug:?} in {}",
                    app.cfg.storage.courses_dir.display()
                )
            })?;
            let title = body["title"]
                .as_str()
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(str::to_string);
            let new_slug = body["new_slug"]
                .as_str()
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(str::to_string);
            c.rename(&app.cfg, new_slug.as_deref(), title.as_deref())?;
            if c.slug != slug {
                for sess in search::list_sessions(&app.cfg) {
                    if sess.course.as_deref() == Some(slug.as_str()) {
                        app.store(&sess.id)?.set_course(Some(&c.slug))?;
                    }
                }
                tracing::info!("course renamed: {slug} -> {}", c.slug);
            }
            Ok(json!({"course": c}))
        }
        // Set a course's weekly schedule, e.g. "Mon 14:00-16:00, Wed 14:00-16:00"
        // (empty clears it). Slots drive auto-assignment and the calendar.
        (Method::Post, "/api/course/schedule") => {
            let slug = s(body, "slug")?.trim().to_string();
            let mut c = Course::load(&app.cfg, &slug)?.with_context(|| {
                format!("no course {slug:?} in {}", app.cfg.storage.courses_dir.display())
            })?;
            let text = body["schedule"].as_str().unwrap_or("");
            c.set_schedule(&app.cfg, text)?;
            tracing::info!("course {slug}: schedule set to {}", c.schedule_text());
            Ok(json!({"course": c}))
        }
        // Activate / deactivate a course: inactive ones are not auto-assigned and
        // are hidden from the calendar.
        (Method::Post, "/api/course/active") => {
            let slug = s(body, "slug")?.trim().to_string();
            let active = body["active"].as_bool().context("missing active (bool)")?;
            let mut c = Course::load(&app.cfg, &slug)?.with_context(|| {
                format!("no course {slug:?} in {}", app.cfg.storage.courses_dir.display())
            })?;
            c.set_active(&app.cfg, active)?;
            tracing::info!("course {slug}: active = {active}");
            Ok(json!({"course": c}))
        }
        // Mark a course offline: its lessons never go to Claude, unless one is explicitly
        // allowed. Applies at once, also to the lessons it already has.
        (Method::Post, "/api/course/offline") => {
            let slug = s(body, "slug")?.trim().to_string();
            let offline = body["offline"].as_bool().context("missing offline (bool)")?;
            let mut c = Course::load(&app.cfg, &slug)?.with_context(|| {
                format!("no course {slug:?} in {}", app.cfg.storage.courses_dir.display())
            })?;
            c.set_offline(&app.cfg, offline)?;
            tracing::info!("course {slug}: offline = {offline}");
            Ok(json!({"course": c}))
        }
        // Start a lesson. The course supplies everything per-course (pages, recording
        // rules, vocabulary, speaker list); the session adds only its date
        // (automatic), an optional title, notes, and the speakers present today —
        // a selection from the course's list plus optional temporary additions.
        (Method::Post, "/api/live/start") => {
            if app.live.running.load(std::sync::atomic::Ordering::Relaxed) {
                bail!("a live session is already running");
            }
            let course_slug = body["course"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            // No course chosen: auto-assign the one scheduled at this moment, if
            // any. The response says so (`course_auto`), so the UI can flag it as
            // auto-assigned rather than user-confirmed.
            let auto = course_slug.is_none()
                .then(|| course::course_for_now(&app.cfg, &chrono::Local::now()))
                .flatten();
            let course_slug = course_slug.or_else(|| auto.as_ref().map(|(c, _, _)| c.slug.clone()));
            let course = match &course_slug {
                Some(slug) => Some(
                    Course::load(&app.cfg, slug)?.with_context(|| {
                        format!(
                            "no course {slug:?} in {} (prepare one in the Before tab)",
                            app.cfg.storage.courses_dir.display()
                        )
                    })?,
                ),
                None => None,
            };
            // The recording rules are per-course now; the ack covers this session.
            if course
                .as_ref()
                .is_some_and(|c| c.rules.recording != "allowed")
                && !body["rules_ack"].as_bool().unwrap_or(false)
            {
                bail!("confirm that you have read the recording rules first");
            }
            let title = body["title"]
                .as_str()
                .map(str::to_string)
                .filter(|s| !s.trim().is_empty());
            // Speakers expected in this session: the given selection (course names plus
            // "Name, Affiliation" additions for this session only); absent means all
            // the course's speakers.
            let speakers = match body.get("speakers") {
                Some(v) => strings(v),
                None => course
                    .as_ref()
                    .map(|c| c.speakers.iter().map(|s| s.name.clone()).collect())
                    .unwrap_or_default(),
            };
            let prime = course
                .as_ref()
                .map(|c| c.prime_for_lesson(title.clone(), &speakers));
            let opts = LiveOptions {
                title,
                notes: body["notes"]
                    .as_str()
                    .map(str::to_string)
                    .filter(|s| !s.trim().is_empty()),
                prime,
                course: course_slug,
                language: body["language"]
                    .as_str()
                    .map(str::to_string)
                    .filter(|s| !s.is_empty()),
                keep_audio: body["keep_audio"].as_bool().unwrap_or(false),
                no_cloud: body["no_cloud"].as_bool().unwrap_or(false),
                allow_cloud: body["allow_cloud"].as_bool().unwrap_or(false),
                ..Default::default()
            };
            start_live(app, opts)?;
            Ok(json!({
                "ok": true,
                "course_auto": auto.as_ref().map(|(c, in_progress, slot)| json!({
                    "slug": c.slug, "in_progress": in_progress, "slot": slot,
                })),
            }))
        }
        (Method::Post, "/api/live/stop") => {
            app.live.request_stop();
            Ok(json!({"ok": true}))
        }
        // Pause's other side: continue listening into an existing (paused or ended)
        // live session. Title, language and priming come from the session itself.
        (Method::Post, "/api/live/resume") => {
            let id = s(body, "id")?;
            if app.live.running.load(std::sync::atomic::Ordering::Relaxed) {
                bail!("a live session is already running");
            }
            let path = app.session_path(&id)?;
            let meta = app.store(&id)?.session()?;
            if meta.source_mode != "mic" {
                bail!("only live sessions can be resumed");
            }
            // Keep retaining the audio when the session kept it so far.
            let keep_audio = meta
                .source_path
                .as_deref()
                .is_some_and(|p| p.ends_with(".wav"));
            start_live(
                app,
                LiveOptions {
                    db: Some(path),
                    resume: true,
                    keep_audio,
                    ..Default::default()
                },
            )?;
            Ok(json!({"ok": true}))
        }
        (Method::Get, "/api/profile") => {
            let p = Profile::load(&app.cfg)?;
            let docs = Corpus::open(&app.cfg)?.docs()?;
            Ok(json!({"profile": p, "docs": docs, "path": Profile::path(&app.cfg)}))
        }
        (Method::Post, "/api/profile/interview") => {
            let answers: crate::profile::InterviewAnswers =
                serde_json::from_value(body.clone()).context("interview answers")?;
            let llm = if body["expand"].as_bool().unwrap_or(true) {
                if let Err(e) = crate::model_servers::ensure_llm() {
                    tracing::warn!("llama-server: {e:#}");
                }
                let c = crate::llm::LlamaClient::new(&app.cfg.llm)?;
                c.healthy().then_some(c)
            } else {
                None
            };
            let current = Profile::load(&app.cfg)?;
            let p = crate::profile::from_answers(
                &answers,
                current.as_ref(),
                llm.as_ref().map(|c| c as &dyn crate::llm::JsonModel),
            )?;
            p.save(&app.cfg)?;
            app.profile_changed();
            Ok(json!({"profile": p}))
        }
        (Method::Post, "/api/profile") => {
            let p: Profile = serde_json::from_value(body["profile"].clone()).context("profile")?;
            p.save(&app.cfg)?;
            app.profile_changed();
            Ok(json!({"profile": p}))
        }
        _ => Err(anyhow!("not found: {path}")),
    }
}

/// Start a live session in the background (used by the UI's Start button).
pub fn start_live(app: &App, opts: LiveOptions) -> Result<()> {
    let live = app.live.clone();
    live.stop.store(false, std::sync::atomic::Ordering::Relaxed);
    live.running
        .store(true, std::sync::atomic::Ordering::Relaxed);
    let cfg = app.cfg.clone();
    let handle = thread::Builder::new().name("live".into()).spawn(move || {
        match pipeline::live_session(&cfg, &opts, live.clone()) {
            Ok(out) => tracing::info!("live session saved: {}", out.report_path.display()),
            Err(e) => {
                tracing::error!("live session failed: {e:#}");
                live.set_error(format!("{e:#}"));
            }
        }
        live.running
            .store(false, std::sync::atomic::Ordering::Relaxed);
    })?;
    *app.live_thread.lock().unwrap() = Some(handle);
    Ok(())
}

/// Wait for a live session started with `start_live` to finish.
pub fn join_live(app: &App) {
    if let Some(h) = app.live_thread.lock().unwrap().take() {
        let _ = h.join();
    }
}

fn session_json(app: &App, id: &str, after_seg: Option<i64>) -> Result<Value> {
    let store = app.store(id)?;
    let meta = store.session()?;
    let segments = match after_seg {
        Some(n) => store.segments_after(n, 2000)?,
        None => store.segments()?,
    };
    let mut talk: HashMap<usize, f64> = HashMap::new();
    for s in store.segments()? {
        *talk.entry(s.slot).or_default() += s.t_end - s.t_start;
    }
    let speakers: Vec<Value> = store
        .speakers()?
        .into_iter()
        .map(|s| {
            json!({"slot": s.slot, "name": s.name, "source": s.source, "confidence": s.confidence,
                        "talk": talk.get(&s.slot).copied().unwrap_or(0.0)})
        })
        .collect();
    let items: Vec<Value> = store
        .items()?
        .into_iter()
        .map(|i| json!({"id": i.id, "window_id": i.window_id, "kind": i.kind, "text": i.text, "slot": i.slot,
                        "t0": i.spans.t0, "t1": i.spans.t1, "segs": i.spans.segment_ids,
                        "rel": i.relevance, "escalated": i.escalated}))
        .collect();
    let windows: Vec<Value> = store
        .windows()?
        .into_iter()
        .map(|w| json!({"id": w.id, "t0": w.t_start, "t1": w.t_end, "summary": w.summary_line, "status": w.status}))
        .collect();
    let segs: Vec<Value> = segments
        .into_iter()
        .map(|s| json!({"id": s.id, "slot": s.slot, "t0": s.t_start, "t1": s.t_end, "text": s.text, "overlap": s.overlap}))
        .collect();
    let (spent, _) = store.cloud_spend(None)?;
    // Who would do this lesson's work now, and why not Claude. A setting it can't read
    // counts as local, like the call itself would.
    let (route, route_why) = match crate::cloud::route(&app.cfg, &store) {
        Ok(crate::cloud::Route::Claude) => ("claude", None),
        Ok(crate::cloud::Route::Local(why)) => ("local", Some(why)),
        Err(e) => ("local", Some(format!("{e:#}"))),
    };
    let course_offline = meta.course.as_deref().is_some_and(|slug| {
        Course::load(&app.cfg, slug)
            .ok()
            .flatten()
            .is_none_or(|c| c.offline)
    });
    Ok(json!({
        "meta": {"id": meta.id, "title": meta.title, "source_mode": meta.source_mode, "started_at": meta.started_at,
                 "duration": meta.duration_secs, "language": meta.language, "course": meta.course,
                 "event": meta.event_meta, "digest_secs": app.cfg.digest.secs,
                 "route": route, "route_why": route_why,
                 "cloud_override": store.cloud_override()?, "course_offline": course_offline},
        "speakers": speakers,
        "segments": segs,
        "items": items,
        "windows": windows,
        "marks": store.marks()?,
        "labels": store.labels()?,
        "summary": store.latest_summary()?,
        "digests": store.digests()?,
        "final": store.final_report()?,
        "notes": store.manual_notes()?,
        "debrief": store.debrief()?,
        "qa": store.qa()?,
        "cloud": {"spent": spent, "calls": store.cloud_calls()?.len()},
    }))
}

fn parse_query(q: &str) -> HashMap<String, String> {
    q.split('&')
        .filter(|kv| !kv.is_empty())
        .map(|kv| {
            let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
            (percent_decode(k), percent_decode(v))
        })
        .collect()
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = (b[i] == b'%')
            .then(|| b.get(i + 1..i + 3))
            .flatten()
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match (b[i], hex) {
            (b'%', Some(v)) => {
                out.push(v);
                i += 3;
            }
            (b'+', _) => {
                out.push(b' ');
                i += 1;
            }
            (c, _) => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_parsing() {
        let q = parse_query("id=abc-1&q=speculative+decoding%21&x");
        assert_eq!(q["id"], "abc-1");
        assert_eq!(q["q"], "speculative decoding!");
        assert_eq!(q["x"], "");
        assert_eq!(percent_decode("%E2%80%94"), "—");
        assert_eq!(percent_decode("100%"), "100%");
    }

    #[test]
    fn api_requires_local_host_and_csrf_header() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.storage.sessions_dir = dir.path().into();
        cfg.profile.dir = dir.path().join("profile");
        cfg.ui.bind = "127.0.0.1:0".into();
        let app = App::new(&cfg, Arc::new(LiveState::default()));
        let url = spawn(app.clone()).unwrap();
        let http = reqwest::blocking::Client::new();
        let r = http.get(format!("{url}api/sessions")).send().unwrap();
        assert!(r.status().is_success());
        assert_eq!(r.json::<Value>().unwrap(), json!([]));
        let r = http
            .post(format!("{url}api/live/stop"))
            .body("{}")
            .send()
            .unwrap();
        assert_eq!(r.status().as_u16(), 403);
        let r = http
            .post(format!("{url}api/live/stop"))
            .header("X-TL", "1")
            .body("{}")
            .send()
            .unwrap();
        assert!(r.status().is_success());
        let r = http
            .get(format!("{url}api/session?id=..%2Fx"))
            .send()
            .unwrap();
        assert_eq!(r.status().as_u16(), 400);
        let page = http.get(&url).send().unwrap().text().unwrap();
        assert!(page.contains(&format!(
            "<title>Talk Listener v{}</title>",
            crate::VERSION
        )));
        assert!(page.contains(&format!("v{}", crate::VERSION)));
    }

    #[test]
    fn sessions_can_be_assigned_to_a_new_or_existing_course() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.storage.sessions_dir = dir.path().join("sessions");
        cfg.storage.courses_dir = dir.path().join("courses");
        cfg.profile.dir = dir.path().join("profile");
        cfg.ui.bind = "127.0.0.1:0".into();
        // One session recorded without a course (there was no time to prepare one).
        let meta = crate::store::SessionMeta {
            id: "l1".into(),
            title: "Lesson 1".into(),
            source_mode: "file".into(),
            started_at: "2026-10-01T10:00:00Z".into(),
            ..Default::default()
        };
        Store::create(&dir.path().join("sessions/l1.sqlite"), &meta).unwrap();
        let app = App::new(&cfg, Arc::new(LiveState::default()));
        let url = spawn(app).unwrap();
        let http = reqwest::blocking::Client::new();
        let post = |path: &str, body: Value| {
            http.post(format!("{url}{path}"))
                .header("X-TL", "1")
                .json(&body)
                .send()
                .unwrap()
        };
        // Open a new empty course and assign the session to it.
        let r = post("api/course/create", json!({"slug": "rust-async", "title": "Rust async"}));
        assert_eq!(r.status().as_u16(), 200);
        let r = post("api/sessions/course", json!({"ids": ["l1"], "course": "rust-async"}));
        assert_eq!(r.status().as_u16(), 200);
        let groups = http
            .get(format!("{url}api/courses"))
            .send()
            .unwrap()
            .json::<Value>()
            .unwrap();
        assert_eq!(groups[0]["course"]["slug"], "rust-async");
        assert_eq!(groups[0]["lessons"][0]["id"], "l1");
        assert_eq!(groups[0]["lessons"][0]["kept_unassigned"], false);
        // The session's stored priming records the course too.
        let r = http
            .get(format!("{url}api/session?id=l1"))
            .send()
            .unwrap()
            .json::<Value>()
            .unwrap();
        assert_eq!(r["meta"]["course"], "rust-async");
        // An unknown course, and a duplicate create, are rejected.
        let r = post("api/sessions/course", json!({"ids": ["l1"], "course": "nope"}));
        assert_eq!(r.status().as_u16(), 400);
        let r = post("api/course/create", json!({"slug": "rust-async", "title": "again"}));
        assert_eq!(r.status().as_u16(), 400);
        // Clearing the course moves the session back to the ungrouped group.
        let r = post("api/sessions/course", json!({"ids": ["l1"], "course": Value::Null}));
        assert_eq!(r.status().as_u16(), 200);
        let groups = http
            .get(format!("{url}api/courses"))
            .send()
            .unwrap()
            .json::<Value>()
            .unwrap();
        assert!(groups[0]["course"].is_null());
        assert_eq!(groups[0]["lessons"][0]["id"], "l1");
        assert_eq!(
            groups[0]["lessons"][0]["kept_unassigned"],
            true,
            "course: null marks the lesson as explicitly kept unassigned"
        );
    }

    #[test]
    fn sessions_and_courses_can_be_renamed() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.storage.sessions_dir = dir.path().join("sessions");
        cfg.storage.courses_dir = dir.path().join("courses");
        cfg.profile.dir = dir.path().join("profile");
        cfg.ui.bind = "127.0.0.1:0".into();
        let meta = crate::store::SessionMeta {
            id: "l1".into(),
            title: "Lesson 1".into(),
            source_mode: "file".into(),
            started_at: "2026-10-01T10:00:00Z".into(),
            ..Default::default()
        };
        Store::create(&dir.path().join("sessions/l1.sqlite"), &meta).unwrap();
        let app = App::new(&cfg, Arc::new(LiveState::default()));
        let url = spawn(app).unwrap();
        let http = reqwest::blocking::Client::new();
        let post = |path: &str, body: Value| {
            http.post(format!("{url}{path}"))
                .header("X-TL", "1")
                .json(&body)
                .send()
                .unwrap()
        };
        post("api/course/create", json!({"slug": "rust-async", "title": "Rust async"}));
        post("api/sessions/course", json!({"ids": ["l1"], "course": "rust-async"}));
        // Rename the session.
        let r = post("api/session/title", json!({"id": "l1", "title": "Intro to async"}));
        assert_eq!(r.status().as_u16(), 200);
        let d = http
            .get(format!("{url}api/session?id=l1"))
            .send()
            .unwrap()
            .json::<Value>()
            .unwrap();
        assert_eq!(d["meta"]["title"], "Intro to async");
        let r = post("api/session/title", json!({"id": "l1", "title": "   "}));
        assert_eq!(r.status().as_u16(), 400, "empty title rejected");
        // Rename the course, slug included: the lesson follows the new slug.
        let r = post(
            "api/course/rename",
            json!({"slug": "rust-async", "new_slug": "async-rust", "title": "Async Rust seminar"}),
        );
        assert_eq!(r.status().as_u16(), 200);
        assert_eq!(r.json::<Value>().unwrap()["course"]["slug"], "async-rust");
        let d = http
            .get(format!("{url}api/session?id=l1"))
            .send()
            .unwrap()
            .json::<Value>()
            .unwrap();
        assert_eq!(d["meta"]["course"], "async-rust");
        assert_eq!(d["meta"]["event"]["course"], "async-rust", "the stored priming follows too");
        let ov = http
            .get(format!("{url}api/course-list"))
            .send()
            .unwrap()
            .json::<Value>()
            .unwrap();
        assert_eq!(ov[0]["slug"], "async-rust");
        assert_eq!(ov[0]["title"], "Async Rust seminar");
        assert_eq!(ov[0]["lessons"], 1);
        // Renaming to a taken slug is rejected.
        post("api/course/create", json!({"slug": "taken", "title": "Taken"}));
        let r = post("api/course/rename", json!({"slug": "async-rust", "new_slug": "taken"}));
        assert_eq!(r.status().as_u16(), 400);
    }
}
