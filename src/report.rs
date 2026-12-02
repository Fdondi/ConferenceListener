//! Markdown session report: the final reconciled report (or the curated summary while
//! it is not finalized yet), moments worth remembering, items that matter to me,
//! speakers, marks, the attendee's manual notes and the full speaker-attributed
//! transcript.

use std::collections::HashMap;
use std::fmt::Write;

use anyhow::Result;

use crate::fmt_ts;
use crate::store::{DigestRow, ItemRow, RecordingRow, SegmentRow, SpeakerRow, Store};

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
    let recordings = store.recordings()?;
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
    if let Some(c) = &meta.course {
        writeln!(md, "- **Course:** `{c}` (the preset shared with the course's lessons)")?;
    }
    writeln!(md, "- **Processed:** {}", meta.started_at)?;
    if let Some(d) = meta.duration_secs {
        writeln!(md, "- **Duration:** {}", fmt_ts(d))?;
    }
    // A session resumed with `tl live --resume` is one lecture in several capture runs.
    if recordings.len() > 1 {
        let parts = recordings
            .iter()
            .map(|r| recording_span(r))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(md, "- **Recorded:** {} runs ({parts})", recordings.len())?;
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
    // Digests are the local LLM's work: a lecture Claude reads has none, and needs none.
    let done = windows.iter().filter(|w| w.status == "done").count();
    let failed = windows.iter().filter(|w| w.status == "failed").count();
    if !digests.is_empty() || failed > 0 {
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
    }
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
        // Both passes carry the talk's full account as `summary`; Claude additionally writes
        // the organized talk (its own section below). Older reports hold ids of the local
        // LLM's items instead of the `questions` and `quotes` Claude writes now.
        if let Some(s) = f["summary"].as_str().filter(|s| !s.is_empty()) {
            writeln!(md, "{s}\n")?;
        }
        let kept = |key: &str| -> Vec<&ItemRow> {
            f[key]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|id| id.as_i64().and_then(|id| by_item.get(&id)).copied())
                .collect()
        };
        if let Some(qs) = f["questions"].as_array().filter(|a| !a.is_empty()) {
            writeln!(md, "**Questions worth asking**\n")?;
            for q in qs {
                write!(md, "- {}", q["text"].as_str().unwrap_or(""))?;
                if let Some(to) = q["to"].as_str().filter(|s| !s.is_empty()) {
                    write!(md, " → {to}")?;
                }
                if let Some(at) = q["at"].as_str().filter(|s| !s.is_empty()) {
                    write!(md, " [{at}]")?;
                }
                writeln!(md)?;
                if let Some(why) = q["why"].as_str().filter(|s| !s.is_empty()) {
                    writeln!(md, "  - _{why}_")?;
                }
            }
            writeln!(md)?;
        } else {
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
        }
        if let Some(kps) = f["key_points"].as_array().filter(|a| !a.is_empty()) {
            writeln!(md, "**Key points**\n")?;
            for (i, kp) in kps.iter().enumerate() {
                let mut refs: Vec<String> = kp["item_ids"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|id| id.as_i64().and_then(|id| by_item.get(&id)))
                    .map(|it| format!("[{}]", fmt_ts(it.spans.t0)))
                    .collect();
                if let Some(at) = kp["at"].as_str().filter(|s| !s.is_empty()) {
                    refs.push(format!("[{at}]"));
                }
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
        if let Some(es) = f["explanations"].as_array().filter(|a| !a.is_empty()) {
            writeln!(md, "**Explained**\n")?;
            for e in es {
                writeln!(
                    md,
                    "- **{}:** {}",
                    e["topic"].as_str().unwrap_or(""),
                    e["text"].as_str().unwrap_or("")
                )?;
            }
            writeln!(md)?;
        }
        if let Some(qs) = f["quotes"].as_array().filter(|a| !a.is_empty()) {
            writeln!(md, "**Quotes**\n")?;
            for q in qs {
                writeln!(md, "> {}", q["text"].as_str().unwrap_or(""))?;
                writeln!(
                    md,
                    ">\n> — {}, [{}]\n",
                    q["who"].as_str().unwrap_or("?"),
                    q["at"].as_str().unwrap_or("?")
                )?;
            }
        } else {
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
        }
        if let Some(fs) = f["follow_ups"].as_array().filter(|a| !a.is_empty()) {
            writeln!(md, "**Follow-ups**\n")?;
            for fu in fs {
                writeln!(md, "- [ ] {}", fu.as_str().unwrap_or(""))?;
            }
            writeln!(md)?;
        }
        // The organized talk: the full account, cleaned up and structured (cloud pass).
        if let Some(o) = f["organized"].as_str().filter(|s| !s.is_empty()) {
            writeln!(md, "## The talk, organized\n")?;
            writeln!(md, "{o}\n")?;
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

    // The curated abstract while the session is not finalized yet (the full account is
    // inline in the transcript, as each digest's added text); the final report replaces it.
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

    // What the attendee highlighted, commented and asked, with the answers.
    let qa = store.qa()?;
    if !qa.is_empty() {
        writeln!(md, "## Questions and comments\n")?;
        for t in &qa {
            writeln!(md, "**Q:** {}\n", t.question.trim())?;
            writeln!(md, "{}\n", t.answer.trim())?;
            writeln!(md, "_— {}_\n", t.model)?;
        }
    }

    // Transcript: consecutive segments of one speaker form a paragraph. In a resumed
    // session each capture run is its own section, headed by the wall-clock times it
    // was recorded and the transcript range it covers. Each digest's summary follows the
    // last segment it covers.
    writeln!(md, "## Transcript\n")?;
    let mut next_digest = 0;
    // The capture run a segment belongs to: the last one whose audio starts at or
    // before it (runs are ordered by t_start and their audio does not overlap).
    let sections = recordings.len() > 1;
    let run_of = |t: f64| -> Option<usize> {
        if !sections {
            return None;
        }
        recordings
            .iter()
            .enumerate()
            .rev()
            .find(|(_, r)| r.t_start <= t)
            .map(|(ri, _)| ri)
    };
    let mut section: Option<usize> = None;
    let mut i = 0;
    while i < segments.len() {
        let slot = segments[i].slot;
        let start = segments[i].t_start;
        while let Some(d) = digests.get(next_digest).filter(|d| d.t_end <= start) {
            write_digest(&mut md, d)?;
            next_digest += 1;
        }
        let run = run_of(start);
        if run != section {
            // Emit a section for every run the transcript enters — including runs
            // that captured nothing transcribable: the gap is part of the story.
            let upto = run.expect("a sectioned transcript assigns every segment a run");
            for ri in section.map_or(0, |s| s + 1)..=upto {
                let r = &recordings[ri];
                writeln!(
                    md,
                    "### Recorded {} · transcript {}–{}\n",
                    recording_span(r),
                    fmt_ts(r.t_start),
                    r.t_end.map_or_else(|| "…".into(), fmt_ts)
                )?;
            }
            section = run;
        }
        let mut text = Vec::new();
        while i < segments.len()
            && segments[i].slot == slot
            && run_of(segments[i].t_start) == section
            && !digests
                .get(next_digest)
                .is_some_and(|d| d.t_end <= segments[i].t_start)
        {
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
    for d in digests.iter().skip(next_digest) {
        write_digest(&mut md, d)?;
    }
    Ok(md)
}

/// The text one digest added to the full account, set off from the transcript around it.
fn write_digest(md: &mut String, d: &DigestRow) -> Result<()> {
    writeln!(
        md,
        "> **Added at {}:** {}\n",
        fmt_ts(d.t_end),
        d.added.replace('\n', " ")
    )?;
    Ok(())
}

/// RFC 3339 → "YYYY-MM-DD HH:MM:SS" in the offset it was recorded in (the raw string
/// if it does not parse).
fn wall_clock(rfc3339: &str) -> String {
    chrono::DateTime::parse_from_rfc3339(rfc3339)
        .map(|d| d.format("%Y-%m-%d %H:%M:%S").to_string())
        .unwrap_or_else(|_| rfc3339.to_string())
}

/// Wall-clock span of one capture run ("…" when it never finished). When both ends
/// fall on the same day the end shows only the time: "… 14:00:00 – 14:30:00".
fn recording_span(r: &RecordingRow) -> String {
    let start = wall_clock(&r.started_at);
    let end = r
        .ended_at
        .as_deref()
        .map(wall_clock)
        .unwrap_or_else(|| "…".into());
    if start.len() == 19 && end.len() == 19 && start[..10] == end[..10] {
        format!("{start} – {}", &end[11..])
    } else {
        format!("{start} – {end}")
    }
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
        s.store_digest_result(0.0, 8.0, w, &[w], "Ada introduced her results.", "Ada introduced her results.", &[c, q])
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
    fn transcript_is_split_into_recording_sections() {
        let s = Store::create_in_memory(&meta()).unwrap();
        // First capture run: 00:00–00:04 of the transcript.
        let r1 = s.start_recording(0.0, "2026-10-16T14:00:00+02:00").unwrap();
        s.insert_segment(&seg(0, 0.0, 4.0, "First part.")).unwrap();
        s.finish_recording(r1, "2026-10-16T14:30:00+02:00", 240.0)
            .unwrap();
        // Resumed run that captured nothing transcribable: still its own section.
        let r2 = s.start_recording(240.0, "2026-10-16T15:10:00+02:00").unwrap();
        s.finish_recording(r2, "2026-10-16T15:12:00+02:00", 260.0)
            .unwrap();
        // A later resume: its audio lands at 00:04:20.
        let r3 = s.start_recording(260.0, "2026-10-16T16:01:00+02:00").unwrap();
        s.insert_segment(&seg(0, 270.0, 275.0, "Second part.")).unwrap();
        s.finish_recording(r3, "2026-10-16T16:40:00+02:00", 320.0)
            .unwrap();

        let md = render(&s).unwrap();
        assert!(md.contains("- **Recorded:** 3 runs (2026-10-16 14:00:00 – 14:30:00, 2026-10-16 15:10:00 – 15:12:00, 2026-10-16 16:01:00 – 16:40:00)"));
        assert!(md.contains(
            "### Recorded 2026-10-16 14:00:00 – 14:30:00 · transcript 00:00–04:00\n\n**[00:00] S0:** First part."
        ));
        assert!(md.contains(
            "### Recorded 2026-10-16 15:10:00 – 15:12:00 · transcript 04:00–04:20\n\n### Recorded 2026-10-16 16:01:00 – 16:40:00 · transcript 04:20–05:20\n\n**[04:30] S0:** Second part."
        ));
    }

    #[test]
    fn single_recording_is_not_split() {
        let s = Store::create_in_memory(&meta()).unwrap();
        let r1 = s.start_recording(0.0, "2026-10-16T14:00:00+02:00").unwrap();
        s.insert_segment(&seg(0, 0.0, 4.0, "Only part.")).unwrap();
        s.finish_recording(r1, "2026-10-16T14:30:00+02:00", 240.0)
            .unwrap();
        let md = render(&s).unwrap();
        assert!(!md.contains("### Recorded"), "one run is just the transcript");
        assert!(!md.contains("**Recorded:**"));
        assert!(md.contains("**[00:00] S0:** Only part."));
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
        s.store_digest_result(0.0, 4.0, w, &[w], "Panel intro.", "Panel intro.", &[ask])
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
    fn final_report_with_organized_talk_renders_it_as_its_own_section() {
        let mut s = Store::create_in_memory(&meta()).unwrap();
        let a = s
            .insert_segment(&seg(1, 0.0, 4.0, "We need Rust help."))
            .unwrap();
        let w = s.insert_window(0.0, 4.0, a, a).unwrap();
        let mut ask = item(w, "claim", "Needs Rust help", vec![a], 0.6);
        ask.slot = Some(1);
        s.store_digest_result(0.0, 4.0, w, &[w], "Panel intro.", "Panel intro.", &[ask])
            .unwrap();
        let id = s.items().unwrap()[0].id;
        s.set_final_report(&serde_json::json!({
            "organized": "## Intro\n\n[00:00] S1: We need Rust help.",
            "key_points": [{"text": "Offer help.", "item_ids": [id], "source": "transcript"}],
            "explanations": [],
            "keep_quotes": [],
            "keep_questions": [],
            "follow_ups": []
        }))
        .unwrap();
        let md = render(&s).unwrap();
        // The organized talk gets its own section, after the Final block.
        assert!(md.contains("## The talk, organized\n\n## Intro\n\n[00:00] S1: We need Rust help."));
        // No summary line in the Final section (organized replaces it).
        assert!(!md.contains("## Final\n\nAda asked"), "no summary when organized is present");
        // Key points still render.
        assert!(md.contains("1. Offer help. [00:00]"));
        assert!(!md.contains("## Summary"), "final replaces the running summary");
    }

    #[test]
    fn claudes_report_shows_questions_first_and_its_own_quotes() {
        let s = Store::create_in_memory(&meta()).unwrap();
        s.insert_segment(&seg(0, 0.0, 4.0, "We need Rust help.")).unwrap();
        s.set_final_report(&serde_json::json!({
            "organized": "## Intro\n\n[00:00] S0: We need Rust help.",
            "summary": "A plea for Rust help.",
            "questions": [{"text": "Which part first?", "to": "Ada", "at": "00:02", "why": "It sets the plan."}],
            "key_points": [{"text": "Offer help.", "at": "00:03", "source": "transcript"}],
            "quotes": [{"text": "We need Rust help.", "who": "Ada", "at": "00:01"}],
            "explanations": [],
            "follow_ups": []
        }))
        .unwrap();
        let md = render(&s).unwrap();
        assert!(md.contains("## Final\n\nA plea for Rust help.\n\n**Questions worth asking**"));
        assert!(md.contains("- Which part first? → Ada [00:02]\n  - _It sets the plan._"));
        assert!(md.contains("1. Offer help. [00:03]"));
        assert!(md.contains("> We need Rust help.\n>\n> — Ada, [00:01]"));
        assert!(md.find("Questions worth asking").unwrap() < md.find("Key points").unwrap());
        assert!(md.contains("## The talk, organized"));
    }

    #[test]
    fn a_lecture_without_digests_does_not_ask_for_them() {
        let s = Store::create_in_memory(&meta()).unwrap();
        let a = s.insert_segment(&seg(0, 0.0, 4.0, "Hello.")).unwrap();
        s.insert_window(0.0, 4.0, a, a).unwrap();
        let md = render(&s).unwrap();
        assert!(!md.contains("**Digests:**"), "{md}");
    }

    #[test]
    fn summaries_sit_between_the_stretches_they_cover() {
        let mut s = Store::create_in_memory(&meta()).unwrap();
        let a = s.insert_segment(&seg(0, 0.0, 4.0, "First stretch.")).unwrap();
        let b = s.insert_segment(&seg(0, 4.0, 8.0, "Still first.")).unwrap();
        let c = s.insert_segment(&seg(0, 8.0, 12.0, "Second stretch.")).unwrap();
        let d = s.insert_segment(&seg(0, 12.0, 16.0, "The tail.")).unwrap();
        let w1 = s.insert_window(0.0, 8.0, a, b).unwrap();
        let w2 = s.insert_window(8.0, 12.0, c, c).unwrap();
        s.store_digest_result(0.0, 8.0, w1, &[w1], "Summary one.", "Summary one.", &[]).unwrap();
        s.store_digest_result(8.0, 12.0, w2, &[w2], "Summary two.", "Summary one. Summary two.", &[]).unwrap();
        let _ = d;
        let md = render(&s).unwrap();
        let transcript = &md[md.find("## Transcript").unwrap()..];
        // The one speaker's paragraph is split where a summary goes.
        assert!(transcript.contains(
            "**[00:00] S0:** First stretch. Still first.\n\n> **Added at 00:08:** Summary one.\n\n**[00:08] S0:** Second stretch.\n\n> **Added at 00:12:** Summary two.\n\n**[00:12] S0:** The tail."
        ), "{transcript}");
    }

    #[test]
    fn a_summary_past_the_last_segment_still_shows() {
        let mut s = Store::create_in_memory(&meta()).unwrap();
        let a = s.insert_segment(&seg(0, 0.0, 4.0, "Only stretch.")).unwrap();
        let w = s.insert_window(0.0, 4.0, a, a).unwrap();
        s.store_digest_result(0.0, 4.0, w, &[w], "All of it.", "All of it.", &[]).unwrap();
        let md = render(&s).unwrap();
        assert!(md.ends_with("**[00:00] S0:** Only stretch.\n\n> **Added at 00:04:** All of it.\n\n"), "{md}");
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
