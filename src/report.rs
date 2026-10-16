//! Markdown session report: the final reconciled report (or the curated summary while
//! it is not finalized yet), moments worth remembering, items that matter to me,
//! speakers, marks, the attendee's manual notes and the full speaker-attributed
//! transcript.

use std::collections::HashMap;
use std::fmt::Write;

use anyhow::Result;

use crate::fmt_ts;
use crate::store::{ItemRow, SegmentRow, SpeakerRow, Store};

const FOR_ME_ITEMS: usize = 12;
/// Items below this relevance are left out of "For me".
const FOR_ME_MIN: f64 = 0.3;

pub fn render(store: &Store) -> Result<String> {
    let meta = store.session()?;
    let speakers = store.speakers()?;
    let segments = store.segments()?;
    let windows = store.windows()?;
    let items = store.items()?;
    let digests = store.digests()?;
    let final_report = store.final_report()?;
    let by_id: HashMap<i64, &SegmentRow> = segments.iter().map(|s| (s.id, s)).collect();
    let by_item: HashMap<i64, &ItemRow> = items.iter().map(|i| (i.id, i)).collect();
    let names: HashMap<usize, &SpeakerRow> = speakers.iter().map(|s| (s.slot, s)).collect();
    let label = |slot: usize| -> String {
        match names.get(&slot).and_then(|s| s.name.as_deref()) {
            Some(n) => format!("{n} (S{slot})"),
            None => format!("S{slot}"),
        }
    };
    let evidence = |it: &ItemRow| -> String {
        it.spans
            .segment_ids
            .iter()
            .filter_map(|id| by_id.get(id))
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };

    let mut md = String::new();
    writeln!(md, "# {}\n", meta.title)?;
    if let Some(src) = &meta.source_path {
        writeln!(md, "- **Source:** `{src}` ({})", meta.source_mode)?;
    }
    writeln!(md, "- **Processed:** {}", meta.started_at)?;
    if let Some(d) = meta.duration_secs {
        writeln!(md, "- **Duration:** {}", fmt_ts(d))?;
    }
    let models = [
        ("ASR", &meta.asr_model),
        ("diarizer", &meta.diar_model),
        ("LLM", &meta.llm_model),
    ]
    .iter()
    .filter_map(|(k, v)| v.as_ref().map(|v| format!("{k} `{v}`")))
    .collect::<Vec<_>>();
    if !models.is_empty() {
        writeln!(md, "- **Models:** {}", models.join(", "))?;
    }
    let done = windows.iter().filter(|w| w.status == "done").count();
    let failed = windows.iter().filter(|w| w.status == "failed").count();
    write!(
        md,
        "- **Digests:** {} ({} windows covered",
        digests.len(),
        done
    )?;
    if failed > 0 {
        write!(md, ", {failed} failed")?;
    }
    if done < windows.len() {
        write!(md, "; run `tl extract` to complete")?;
    }
    writeln!(md, ")")?;
    if let Some(lang) = &meta.language {
        writeln!(md, "- **Language:** {lang}")?;
    }
    let calls = store.cloud_calls()?;
    if !calls.is_empty() {
        let cost: f64 = calls.iter().map(|c| c.cost_usd).sum();
        writeln!(
            md,
            "- **Cloud:** {} calls, ${cost:.3} (every request is in the session's `cloud_call` table)",
            calls.len()
        )?;
    }
    writeln!(md)?;

    let prime: Option<crate::prime::Prime> = serde_json::from_value(meta.event_meta.clone()).ok();
    if let Some(p) = prime
        .as_ref()
        .filter(|p| !p.title.is_empty() || !p.speakers.is_empty())
    {
        if !p.abstract_text.is_empty() {
            writeln!(md, "> {}\n", p.abstract_text.replace('\n', " "))?;
        }
        if !p.rules.recording.is_empty() && p.rules.recording != "unclear"
            || !p.rules.summary.is_empty()
        {
            writeln!(
                md,
                "_Recording rules: {}_\n",
                p.rules_text().replace('\n', " ")
            )?;
        }
    }

    // Final reconciled report (finalize pass), or the cloud debrief for older sessions.
    if let Some(f) = &final_report {
        writeln!(md, "## Final\n")?;
        if let Some(s) = f["summary"].as_str().filter(|s| !s.is_empty()) {
            writeln!(md, "{s}\n")?;
        }
        if let Some(kps) = f["key_points"].as_array().filter(|a| !a.is_empty()) {
            writeln!(md, "**Key points**\n")?;
            for (i, kp) in kps.iter().enumerate() {
                let refs: Vec<String> = kp["item_ids"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|id| id.as_i64().and_then(|id| by_item.get(&id)))
                    .map(|it| format!("[{}]", fmt_ts(it.spans.t0)))
                    .collect();
                writeln!(
                    md,
                    "{}. {}{}{}",
                    i + 1,
                    kp["text"].as_str().unwrap_or(""),
                    if refs.is_empty() {
                        String::new()
                    } else {
                        format!(" {}", refs.join(" "))
                    },
                    if kp["source"].as_str() == Some("notes") {
                        " _(from my notes)_"
                    } else {
                        ""
                    }
                )?;
            }
            writeln!(md)?;
        }
        let kept = |key: &str| -> Vec<&ItemRow> {
            f[key]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|id| id.as_i64().and_then(|id| by_item.get(&id)).copied())
                .collect()
        };
        let quotes = kept("keep_quotes");
        if !quotes.is_empty() {
            writeln!(md, "**Quotes**\n")?;
            for q in quotes {
                writeln!(md, "> {}", q.text)?;
                writeln!(
                    md,
                    ">\n> — {}, [{}]\n",
                    q.slot.map_or("?".into(), label),
                    fmt_ts(q.spans.t0)
                )?;
            }
        }
        let questions = kept("keep_questions");
        if !questions.is_empty() {
            writeln!(md, "**Questions**\n")?;
            for q in questions {
                writeln!(
                    md,
                    "- {} → {} [{}]",
                    q.text,
                    q.slot.map_or("the panel".into(), label),
                    fmt_ts(q.spans.t0)
                )?;
            }
            writeln!(md)?;
        }
        if let Some(fs) = f["follow_ups"].as_array().filter(|a| !a.is_empty()) {
            writeln!(md, "**Follow-ups**\n")?;
            for fu in fs {
                writeln!(md, "- [ ] {}", fu.as_str().unwrap_or(""))?;
            }
            writeln!(md)?;
        }
    } else if let Some(d) = store.debrief()? {
        writeln!(md, "## Debrief\n")?;
        if let Some(s) = d["summary"].as_str() {
            writeln!(md, "{s}\n")?;
        }
        if let Some(ts) = d["takeaways"].as_array().filter(|a| !a.is_empty()) {
            writeln!(md, "**Takeaways**\n")?;
            for (i, t) in ts.iter().enumerate() {
                let refs: Vec<String> = t["item_ids"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|id| id.as_i64().and_then(|id| by_item.get(&id)))
                    .map(|it| format!("[{}]", fmt_ts(it.spans.t0)))
                    .collect();
                writeln!(
                    md,
                    "{}. {} {}",
                    i + 1,
                    t["text"].as_str().unwrap_or(""),
                    refs.join(" ")
                )?;
            }
            writeln!(md)?;
        }
        if let Some(hs) = d["hooks"].as_array().filter(|a| !a.is_empty()) {
            writeln!(md, "**Who to talk to**\n")?;
            for h in hs {
                let who = h["slot"]
                    .as_u64()
                    .map(|s| label(s as usize))
                    .unwrap_or_else(|| h["speaker"].as_str().unwrap_or("?").to_string());
                writeln!(md, "- **{who}:** {}", h["hook"].as_str().unwrap_or(""))?;
                if let Some(o) = h["opener"].as_str().filter(|o| !o.is_empty()) {
                    writeln!(md, "  - Opener: “{o}”")?;
                }
            }
            writeln!(md)?;
        }
        if let Some(fs) = d["follow_ups"].as_array().filter(|a| !a.is_empty()) {
            writeln!(md, "**Follow-ups**\n")?;
            for f in fs {
                writeln!(md, "- [ ] {}", f.as_str().unwrap_or(""))?;
            }
            writeln!(md)?;
        }
    }

    // The curated summary while the session is not finalized yet; the final report
    // replaces it once it exists.
    if final_report.is_none()
        && let Some(d) = digests.last()
    {
        writeln!(md, "## Summary\n")?;
        writeln!(md, "{}\n", d.summary)?;
    }

    // For me (profile relevance, M2)
    let mut mine: Vec<&ItemRow> = items
        .iter()
        .filter(|i| matches!(i.kind.as_str(), "claim" | "ask" | "quote" | "question"))
        .filter(|i| i.for_me().is_some_and(|f| f >= FOR_ME_MIN))
        .collect();
    if !mine.is_empty() {
        mine.sort_by(|a, b| {
            b.for_me()
                .unwrap_or(0.0)
                .total_cmp(&a.for_me().unwrap_or(0.0))
        });
        // A quote over the same words as a higher-ranked item adds nothing.
        let mut shown: Vec<&ItemRow> = Vec::new();
        for it in mine {
            let dup = it.kind == "quote"
                && shown.iter().any(|o| {
                    o.spans
                        .segment_ids
                        .iter()
                        .any(|id| it.spans.segment_ids.contains(id))
                });
            if !dup {
                shown.push(it);
            }
        }
        writeln!(md, "## For me\n")?;
        for (i, it) in shown.iter().take(FOR_ME_ITEMS).enumerate() {
            let themes = it
                .relevance
                .get("themes")
                .and_then(|t| t.as_object())
                .map(|m| m.keys().cloned().collect::<Vec<_>>().join(", "))
                .unwrap_or_default();
            writeln!(
                md,
                "{}. **{}** {} — {} at [{}] · for me {:.2}{}",
                i + 1,
                capitalize(&it.kind),
                it.text,
                it.slot.map_or("?".into(), label),
                fmt_ts(it.spans.t0),
                it.for_me().unwrap_or(0.0),
                if themes.is_empty() {
                    String::new()
                } else {
                    format!(" ({themes})")
                }
            )?;
            if let Some(why) = it.rel_str("why") {
                writeln!(md, "   - _{why}_")?;
            }
            writeln!(md, "   > {}", evidence(it))?;
        }
        writeln!(md)?;
    }

    // Notes from the cloud during the session
    let notes: Vec<&ItemRow> = items
        .iter()
        .filter(|i| matches!(i.kind.as_str(), "takeaway" | "hook"))
        .collect();
    if !notes.is_empty() {
        writeln!(md, "## Notes\n")?;
        for it in notes {
            write!(md, "- *{}* [{}] {}", it.kind, fmt_ts(it.spans.t0), it.text)?;
            if it.kind == "question" {
                write!(md, " → {}", it.slot.map_or("the panel".into(), label))?;
            }
            writeln!(md)?;
            if let Some(o) = it.rel_str("opener").filter(|o| !o.is_empty()) {
                writeln!(md, "  - Opener: “{o}”")?;
            }
        }
        writeln!(md)?;
    }

    // Speakers
    let mut talk: HashMap<usize, f64> = HashMap::new();
    for s in &segments {
        *talk.entry(s.slot).or_default() += s.t_end - s.t_start;
    }
    writeln!(md, "## Speakers\n")?;
    writeln!(md, "| Slot | Name | Source | Talk time |")?;
    writeln!(md, "|---|---|---|---|")?;
    for sp in &speakers {
        writeln!(
            md,
            "| S{} | {} | {} | {} |",
            sp.slot,
            sp.name.as_deref().unwrap_or("—"),
            sp.source.as_deref().unwrap_or("—"),
            fmt_ts(talk.get(&sp.slot).copied().unwrap_or(0.0))
        )?;
    }
    writeln!(md)?;

    // Moments: the quotes, claims and questions the digests kept, in order.
    let mut moments: Vec<&ItemRow> = items
        .iter()
        .filter(|i| matches!(i.kind.as_str(), "claim" | "ask" | "quote" | "question"))
        .collect();
    moments.sort_by(|a, b| a.spans.t0.total_cmp(&b.spans.t0));
    if !moments.is_empty() {
        writeln!(md, "## Moments\n")?;
        for it in &moments {
            let who = it.slot.map_or("?".into(), label);
            let extra = match it.kind.as_str() {
                "question" => format!(" → {who}"),
                _ => {
                    let mut e = format!(" · importance {:.1}", it.importance());
                    if let Some(f) = it.for_me() {
                        e.push_str(&format!(" · for me {f:.2}"));
                    }
                    e
                }
            };
            writeln!(
                md,
                "- *{}* [{}] {}{extra}",
                it.kind,
                fmt_ts(it.spans.t0),
                it.text
            )?;
            if let Some(why) = it.rel_str("why").filter(|w| !w.is_empty()) {
                writeln!(md, "  - _{why}_")?;
            }
            writeln!(md, "  > {}", evidence(it))?;
        }
        writeln!(md)?;
    }

    let marks = store.marks()?;
    if !marks.is_empty() {
        writeln!(md, "## Marked moments\n")?;
        for m in marks {
            let ctx: String = segments
                .iter()
                .filter(|s| s.t_end >= m.t - 15.0 && s.t_start <= m.t)
                .map(|s| s.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            writeln!(
                md,
                "- [{}] {}{}",
                fmt_ts(m.t),
                if m.note.is_empty() {
                    "(no note)"
                } else {
                    &m.note
                },
                if ctx.is_empty() {
                    String::new()
                } else {
                    format!(" — “{ctx}”")
                }
            )?;
        }
        writeln!(md)?;
    }

    // The attendee's manual notes, as pasted (the final report above reconciles them).
    let notes = store.manual_notes()?;
    if !notes.trim().is_empty() {
        writeln!(md, "## My notes\n")?;
        writeln!(md, "{}\n", notes.trim())?;
    }

    // Transcript: consecutive segments of one speaker form a paragraph.
    writeln!(md, "## Transcript\n")?;
    let mut i = 0;
    while i < segments.len() {
        let slot = segments[i].slot;
        let start = segments[i].t_start;
        let mut text = Vec::new();
        while i < segments.len() && segments[i].slot == slot {
            let s = &segments[i];
            text.push(if s.overlap {
                format!("{} ⟨overlap⟩", s.text)
            } else {
                s.text.clone()
            });
            i += 1;
        }
        writeln!(
            md,
            "**[{}] {}:** {}\n",
            fmt_ts(start),
            label(slot),
            text.join(" ")
        )?;
    }
    Ok(md)
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    c.next().map_or_else(String::new, |f| {
        f.to_uppercase().collect::<String>() + c.as_str()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::tests::{item, meta, seg};

    #[test]
    fn report_has_all_sections() {
        let mut s = Store::create_in_memory(&meta()).unwrap();
        let a = s
            .insert_segment(&seg(0, 0.0, 2.0, "Welcome, our first speaker is Ada."))
            .unwrap();
        let b = s
            .insert_segment(&seg(1, 2.0, 6.0, "We halved inference latency."))
            .unwrap();
        s.insert_segment(&seg(1, 6.0, 8.0, "Come talk to me."))
            .unwrap();
        s.propose_speaker(1, "Ada", 0.6, "moderator-intro").unwrap();
        let w = s.insert_window(0.0, 8.0, a, b + 1).unwrap();
        let mut q = item(w, "quote", "We halved inference latency.", vec![b], 0.5);
        q.slot = Some(1);
        let mut c = item(w, "claim", "Latency was halved.", vec![b], 0.9);
        c.slot = Some(1);
        s.store_digest_result(0.0, 8.0, w, &[w], "Ada introduced her results.", &[c, q])
            .unwrap();
        s.insert_window(8.0, 9.0, b + 2, b + 2).unwrap();

        let md = render(&s).unwrap();
        assert!(md.starts_with("# Test session"));
        assert!(md.contains("| S1 | Ada | moderator-intro | 00:06 |"));
        assert!(md.contains("- **Digests:** 1 (1 windows covered"));
        assert!(md.contains("## Summary\n\nAda introduced her results."));
        assert!(md.contains("## Moments"));
        assert!(md.contains("- *claim* [00:00] Latency was halved."));
        assert!(md.contains("  > We halved inference latency."));
        assert!(md.contains("**[00:02] Ada (S1):** We halved inference latency. Come talk to me."));
        assert!(!md.contains("## For me"), "no relevance scores yet");
        assert!(!md.contains("## Top items"), "spam sections are gone");
    }

    #[test]
    fn final_report_replaces_summary_and_keeps_quotes() {
        let mut s = Store::create_in_memory(&meta()).unwrap();
        let a = s
            .insert_segment(&seg(1, 0.0, 4.0, "We need Rust help."))
            .unwrap();
        let w = s.insert_window(0.0, 4.0, a, a).unwrap();
        let mut ask = item(w, "claim", "Needs Rust help", vec![a], 0.6);
        ask.slot = Some(1);
        s.store_digest_result(0.0, 4.0, w, &[w], "Panel intro.", &[ask])
            .unwrap();
        let id = s.items().unwrap()[0].id;
        s.set_manual_notes("Ada wants Rust; email her?").unwrap();
        s.set_final_report(&serde_json::json!({
            "summary": "Ada asked for Rust help.",
            "key_points": [{"text": "Offer help.", "item_ids": [id], "source": "transcript"},
                           {"text": "Email her.", "item_ids": [], "source": "notes"}],
            "keep_quotes": [id],
            "keep_questions": [],
            "follow_ups": ["Email S1"]
        }))
        .unwrap();
        let md = render(&s).unwrap();
        assert!(md.contains("## Final\n\nAda asked for Rust help."));
        assert!(md.contains("1. Offer help. [00:00]"));
        assert!(md.contains("2. Email her. _(from my notes)_"));
        assert!(md.contains("**Quotes**\n\n> Needs Rust help"));
        assert!(md.contains("- [ ] Email S1"));
        assert!(md.contains("## My notes\n\nAda wants Rust; email her?"));
        assert!(!md.contains("## Summary"), "final replaces the running summary");
    }

    #[test]
    fn report_shows_relevance_notes_and_debrief() {
        let mut s = Store::create_in_memory(&meta()).unwrap();
        let a = s
            .insert_segment(&seg(1, 0.0, 4.0, "We need Rust help."))
            .unwrap();
        let w = s.insert_window(0.0, 4.0, a, a).unwrap();
        let mut ask = item(w, "ask", "Needs Rust help", vec![a], 0.6);
        ask.slot = Some(1);
        ask.relevance.insert("for_me".into(), 0.85.into());
        ask.relevance
            .insert("why".into(), "your Rust ASR work".into());
        ask.relevance
            .insert("themes".into(), serde_json::json!({"rust": 0.85}));
        s.store_window_result(w, "x", &[ask]).unwrap();
        let id = s.items().unwrap()[0].id;
        let mut hook = item(w, "hook", "S1 said they need Rust help", vec![a], 0.6);
        hook.relevance.insert("opener".into(), "Hi!".into());
        s.insert_item(&hook).unwrap();
        s.add_mark(3.0, "ask later").unwrap();
        s.set_debrief(&serde_json::json!({"summary": "Short.", "takeaways": [{"text": "Offer help.", "item_ids": [id]}],
            "hooks": [{"slot": 1, "speaker": "S1", "hook": "Rust", "opener": "Hello"}], "follow_ups": ["Email S1"]}))
            .unwrap();
        let md = render(&s).unwrap();
        assert!(md.contains("## Debrief\n\nShort."));
        assert!(md.contains("1. Offer help. [00:00]"));
        assert!(md.contains("- [ ] Email S1"));
        assert!(md.contains(
            "## For me\n\n1. **Ask** Needs Rust help — S1 at [00:00] · for me 0.85 (rust)"
        ));
        assert!(md.contains("   - _your Rust ASR work_"));
        assert!(md.contains("- *hook* [00:00] S1 said they need Rust help\n  - Opener: “Hi!”"));
        assert!(md.contains("## Marked moments\n\n- [00:03] ask later — “We need Rust help.”"));
    }
}
