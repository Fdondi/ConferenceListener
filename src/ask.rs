//! Follow-up questions about a talk, asked after finalizing. Claude answers from the
//! whole transcript (it fits its context, and the cached system prefix makes the next
//! questions cheap); the local LLM, whose context is small, from the final report and
//! the transcript lines that share the most words with the question. Every turn is
//! stored in the session; finalizing again folds the conversation into the report.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Result, bail};
use serde_json::{Value, json};

use crate::cloud::{CloudClient, session_chat};
use crate::config::Config;
use crate::escalate::SpeakerNames;
use crate::finalize::{clip, conversation, local_name, report_text};
use crate::fmt_ts;
use crate::llm::{JsonModel, LlamaClient};
use crate::store::{QaRow, Store};

const SYSTEM: &str = "\
You answer an attendee's follow-up questions about a talk they attended. You receive \
the report written after the talk, the attendee's own notes, and the transcript \
(speaker-attributed and timestamped; it comes from speech recognition, so expect \
misheard words): the whole of it, or only the excerpts that look related to the \
question when it is too long.

- Answer from the talk: say what the speakers said and cite the moments as [mm:ss] \
(or [h:mm:ss]), copied from the transcript.
- When the question needs background the talk did not give, explain it, and say that it \
comes from general knowledge rather than from the talk.
- If the transcript does not settle the question, say so; never invent what was said.
- When the attendee says the report is wrong or incomplete, check the transcript and \
say plainly whether they are right.
- Plain text in the attendee's language: short paragraphs or simple \"- \" lists, no \
headings. Keep it short unless asked for detail.";

/// Claude's cap for one answer (thinking included).
const CLOUD_MAX_TOKENS: u32 = 16_000;
const LOCAL_MAX_TOKENS: u32 = 1_500;

/// Ask `question` about the session in `db` (on Claude, or the local LLM — see
/// `cloud::with_fallback`); the turn is stored. Returns the answer, who wrote it, and a
/// `warning` when the local LLM stood in for Claude.
pub fn ask(cfg: &Config, db: &Path, question: &str, use_cloud: bool) -> Result<Value> {
    let question = question.trim();
    if question.is_empty() {
        bail!("empty question");
    }
    let store = Store::open(db)?;
    let names = SpeakerNames::load(&store)?;
    let lines = transcript_lines(&store, &names)?;
    if lines.is_empty() {
        bail!("this session has no transcript to ask about");
    }
    let history = store.qa()?;
    let context = context(&store, &names)?;
    let ((answer, model), warning) = crate::cloud::with_fallback(
        cfg,
        use_cloud,
        |c| claude_answer(c, &store, &context, &lines, &history, question),
        || {
            let llm = LlamaClient::connect(&cfg.llm)?;
            let budget = llm.max_input_chars().saturating_sub(SYSTEM.len());
            let mut user = clip(&context, budget / 3);
            let earlier = conversation(&history, budget / 5);
            let room = budget.saturating_sub(user.len() + earlier.len() + question.len() + 200);
            user.push_str("\nTranscript excerpts:\n");
            user.push_str(&excerpts(&lines, question, room));
            if !earlier.is_empty() {
                user.push_str("\nEarlier in this conversation:\n");
                user.push_str(&earlier);
            }
            user.push_str(&format!("\nQuestion: {question}\n"));
            let v = llm.json("ask", SYSTEM, &user, &schema(), LOCAL_MAX_TOKENS)?;
            let answer = v["answer"].as_str().unwrap_or_default().trim().to_string();
            if answer.is_empty() {
                bail!("the local model gave an empty answer");
            }
            Ok((answer, local_name(&llm)))
        },
    )?;
    let id = store.add_qa(question, &answer, &model)?;
    Ok(json!({"id": id, "question": question, "answer": answer, "model": model, "warning": warning}))
}

/// Claude gets the whole transcript in the cached system prefix and the earlier turns
/// as the conversation. Returns (answer, model).
fn claude_answer(
    c: &CloudClient,
    store: &Store,
    context: &str,
    lines: &[(f64, String)],
    history: &[QaRow],
    question: &str,
) -> Result<(String, String)> {
    let transcript: Vec<&str> = lines.iter().map(|l| l.1.as_str()).collect();
    let system = format!("{SYSTEM}\n\n{context}\nTranscript:\n{}\n", transcript.join("\n"));
    let mut messages = Vec::new();
    for t in history {
        messages.push(json!({"role": "user", "content": t.question}));
        messages.push(json!({"role": "assistant", "content": t.answer}));
    }
    messages.push(json!({"role": "user", "content": question}));
    let r = session_chat(c, store, "ask", &system, &messages, CLOUD_MAX_TOKENS)?;
    Ok((r.value.as_str().unwrap_or_default().to_string(), r.model))
}

/// Title, speakers, the final report (or the curated summary before finalizing) and
/// the attendee's notes.
fn context(store: &Store, names: &SpeakerNames) -> Result<String> {
    let mut s = format!("Talk: {}\n", store.session()?.title);
    s.push_str(&names.listing());
    match store.final_report()? {
        Some(f) => {
            s.push_str("\nReport:\n");
            s.push_str(&report_text(&f));
        }
        None => {
            if let Some(sum) = store.latest_summary()? {
                s.push_str("\nCurated summary (the talk is not finalized yet):\n");
                s.push_str(&sum);
                s.push('\n');
            }
        }
    }
    let notes = store.manual_notes()?;
    if !notes.trim().is_empty() {
        s.push_str("\nThe attendee's notes (from memory, unverified):\n");
        s.push_str(notes.trim());
        s.push('\n');
    }
    Ok(s)
}

/// The transcript as "[mm:ss] Name: text" lines: a new line at each change of speaker
/// and every ~30 s within a long turn, so that answers can cite the moment.
fn transcript_lines(store: &Store, names: &SpeakerNames) -> Result<Vec<(f64, String)>> {
    let mut out: Vec<(f64, String)> = Vec::new();
    let mut current: Option<(usize, f64)> = None; // slot, start of the current line
    for s in store.segments()? {
        match (current, out.last_mut()) {
            (Some((slot, t0)), Some(line)) if slot == s.slot && s.t_start - t0 < 30.0 => {
                line.1.push(' ');
                line.1.push_str(s.text.trim());
            }
            _ => {
                out.push((
                    s.t_start,
                    format!("[{}] {}: {}", fmt_ts(s.t_start), names.name(s.slot), s.text.trim()),
                ));
                current = Some((s.slot, s.t_start));
            }
        }
    }
    Ok(out)
}

/// The lines that share the most words with `question`, each with its neighbours, in
/// transcript order, within `room` characters.
fn excerpts(lines: &[(f64, String)], question: &str, room: usize) -> String {
    let words: Vec<String> = question
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 4)
        .map(str::to_lowercase)
        .collect();
    let mut scored: Vec<(usize, usize)> = lines
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let low = l.1.to_lowercase();
            (words.iter().filter(|w| low.contains(w.as_str())).count(), i)
        })
        .filter(|(n, _)| *n > 0)
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut keep = BTreeSet::new();
    let mut used = 0;
    for (_, i) in scored {
        for j in i.saturating_sub(1)..=(i + 1).min(lines.len() - 1) {
            let len = lines[j].1.len() + 1;
            if !keep.contains(&j) && used + len <= room {
                used += len;
                keep.insert(j);
            }
        }
    }
    if keep.is_empty() {
        return "(no transcript line shares words with the question)\n".into();
    }
    let mut out = String::new();
    let mut prev: Option<usize> = None;
    for j in keep {
        if prev.is_some_and(|p| p + 1 != j) {
            out.push_str("…\n");
        }
        out.push_str(&lines[j].1);
        out.push('\n');
        prev = Some(j);
    }
    out
}

fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {"answer": {"type": "string", "maxLength": 4000}},
        "required": ["answer"],
        "additionalProperties": false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::tests::{client_for, mock_api};
    use crate::store::tests::{meta, seg};

    fn text_reply(text: &str) -> Value {
        let mut r = crate::cloud::tests::reply("");
        r["content"][1]["text"] = json!(text);
        r
    }

    fn session() -> Store {
        let store = Store::create_in_memory(&meta()).unwrap();
        store.insert_segment(&seg(0, 0.0, 4.0, "We cache the KV blocks.")).unwrap();
        store.insert_segment(&seg(0, 4.0, 8.0, "Paging keeps them small.")).unwrap();
        store.insert_segment(&seg(1, 8.0, 12.0, "How big is a block?")).unwrap();
        store.insert_segment(&seg(0, 40.0, 44.0, "Sixteen tokens per block.")).unwrap();
        store
    }

    #[test]
    fn transcript_lines_group_turns_and_cut_long_ones() {
        let store = session();
        let names = SpeakerNames::load(&store).unwrap();
        let lines = transcript_lines(&store, &names).unwrap();
        let text: Vec<&str> = lines.iter().map(|l| l.1.as_str()).collect();
        assert_eq!(
            text,
            [
                "[00:00] S0: We cache the KV blocks. Paging keeps them small.",
                "[00:08] S1: How big is a block?",
                "[00:40] S0: Sixteen tokens per block.",
            ]
        );
        let ex = excerpts(&lines, "what about paging?", 1000);
        assert!(ex.contains("Paging") && ex.contains("How big"), "{ex}");
        assert!(!ex.contains("Sixteen"), "only the match and its neighbours: {ex}");
    }

    #[test]
    fn claude_gets_transcript_and_history() {
        let dir = tempfile::tempdir().unwrap();
        let (url, seen) = mock_api(vec![text_reply("Sixteen tokens [00:40].")]);
        let c = client_for(&url, dir.path());
        let store = session();
        store.add_qa("What is paged?", "The KV blocks [00:00].", "claude-opus-5-5").unwrap();
        let names = SpeakerNames::load(&store).unwrap();
        let lines = transcript_lines(&store, &names).unwrap();
        let history = store.qa().unwrap();
        let ctx = context(&store, &names).unwrap();
        let (answer, model) =
            claude_answer(&c, &store, &ctx, &lines, &history, "How big?").unwrap();
        assert_eq!(answer, "Sixteen tokens [00:40].");
        assert_eq!(model, "claude-opus-5-5");
        let req = &seen.lock().unwrap()[0];
        assert!(req["system"][0]["text"].as_str().unwrap().contains("[00:40] S0: Sixteen"));
        let roles: Vec<&str> = req["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["user", "assistant", "user"]);
        assert!(req["output_config"].get("format").is_none());
        assert_eq!(store.cloud_calls().unwrap().len(), 1, "logged in the session");
    }
}
