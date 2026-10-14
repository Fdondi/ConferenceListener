//! Small text utilities: HTML to text, chunking, slugs, a line diff.

/// Readable text from an HTML page: drops scripts, styles and tags, keeps block structure
/// as line breaks and decodes common entities. Good enough to feed an LLM, not a browser.
pub fn html_to_text(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut out = String::with_capacity(html.len() / 3);
    let mut i = 0;
    let bytes = html.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'<' {
            // Skip whole <script>, <style>, <noscript>, <svg> and comments.
            let mut skipped = false;
            for tag in ["script", "style", "noscript", "svg", "template"] {
                if lower[i + 1..].starts_with(tag) {
                    let close = format!("</{tag}");
                    i = lower[i..].find(&close).map_or(bytes.len(), |p| i + p);
                    i = lower[i..].find('>').map_or(bytes.len(), |p| i + p + 1);
                    skipped = true;
                    break;
                }
            }
            if skipped {
                continue;
            }
            if lower[i..].starts_with("<!--") {
                i = lower[i..].find("-->").map_or(bytes.len(), |p| i + p + 3);
                continue;
            }
            let end = lower[i..].find('>').map_or(bytes.len(), |p| i + p + 1);
            let tag = lower[i + 1..end.saturating_sub(1).max(i + 1)]
                .trim_start_matches('/')
                .split(|c: char| c.is_whitespace() || c == '/' || c == '>')
                .next()
                .unwrap_or("");
            let block = matches!(
                tag,
                "p" | "div"
                    | "br"
                    | "li"
                    | "ul"
                    | "ol"
                    | "tr"
                    | "h1"
                    | "h2"
                    | "h3"
                    | "h4"
                    | "h5"
                    | "h6"
                    | "section"
                    | "article"
                    | "header"
                    | "footer"
                    | "table"
                    | "blockquote"
                    | "dd"
                    | "dt"
                    | "main"
                    | "nav"
                    | "aside"
                    | "hr"
            );
            if block {
                out.push('\n');
            } else if tag == "td" || tag == "th" {
                out.push_str(" | ");
            }
            i = end;
        } else {
            let next = html[i..].find('<').map_or(html.len(), |p| i + p);
            out.push_str(&decode_entities(&html[i..next]));
            i = next;
        }
    }
    // Collapse whitespace within lines and drop empty lines.
    out.lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(p) = rest.find('&') {
        out.push_str(&rest[..p]);
        rest = &rest[p..];
        let Some(semi) = rest[..rest.len().min(12)].find(';') else {
            out.push('&');
            rest = &rest[1..];
            continue;
        };
        let ent = &rest[1..semi];
        let decoded = match ent {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" | "#39" => Some('\''),
            "nbsp" => Some(' '),
            "ndash" => Some('–'),
            "mdash" => Some('—'),
            "hellip" => Some('…'),
            "rsquo" | "lsquo" => Some('\''),
            "rdquo" | "ldquo" => Some('"'),
            _ => ent
                .strip_prefix("#x")
                .or_else(|| ent.strip_prefix("#X"))
                .and_then(|h| u32::from_str_radix(h, 16).ok())
                .or_else(|| ent.strip_prefix('#').and_then(|d| d.parse().ok()))
                .and_then(char::from_u32),
        };
        match decoded {
            Some(c) => {
                out.push(c);
                rest = &rest[semi + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Split text into chunks of about `target` characters, on paragraph boundaries where
/// possible, then sentence boundaries, then hard cuts.
pub fn chunk_text(text: &str, target: usize) -> Vec<String> {
    let target = target.max(200);
    let mut pieces: Vec<String> = Vec::new();
    for para in text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
        let para = para.split_whitespace().collect::<Vec<_>>().join(" ");
        if para.chars().count() <= target {
            pieces.push(para);
            continue;
        }
        let mut cur = String::new();
        for sentence in split_sentences(&para) {
            if !cur.is_empty() && cur.chars().count() + sentence.chars().count() > target {
                pieces.push(std::mem::take(&mut cur));
            }
            if sentence.chars().count() > target {
                let chars: Vec<char> = sentence.chars().collect();
                for c in chars.chunks(target) {
                    pieces.push(c.iter().collect());
                }
                continue;
            }
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(sentence);
        }
        if !cur.is_empty() {
            pieces.push(cur);
        }
    }
    // Pack small pieces together up to the target.
    let mut chunks: Vec<String> = Vec::new();
    for p in pieces {
        match chunks.last_mut() {
            Some(last) if last.chars().count() + p.chars().count() + 2 <= target => {
                last.push_str("\n\n");
                last.push_str(&p);
            }
            _ => chunks.push(p),
        }
    }
    chunks
}

fn split_sentences(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let b = s.as_bytes();
    for i in 0..b.len() {
        if matches!(b[i], b'.' | b'?' | b'!') && b.get(i + 1) == Some(&b' ') {
            out.push(s[start..=i].trim());
            start = i + 1;
        }
    }
    if start < s.len() {
        out.push(s[start..].trim());
    }
    out.retain(|x| !x.is_empty());
    out
}

/// Lowercase ASCII slug, at most 40 characters.
pub fn slug(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    let out = out.trim_end_matches('-');
    let out: String = out.chars().take(40).collect();
    let out = out.trim_end_matches('-').to_string();
    if out.is_empty() {
        "session".into()
    } else {
        out
    }
}

/// First `max` characters of `s` (on a char boundary).
pub fn truncate_chars(s: &str, max: usize) -> &str {
    match s.char_indices().nth(max) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

/// Unified-style line diff (`-` old, `+` new, two lines of context).
pub fn line_diff(old: &str, new: &str) -> String {
    let a: Vec<&str> = old.lines().collect();
    let b: Vec<&str> = new.lines().collect();
    // LCS table (profiles are small).
    let mut l = vec![vec![0u32; b.len() + 1]; a.len() + 1];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            l[i][j] = if a[i] == b[j] {
                l[i + 1][j + 1] + 1
            } else {
                l[i + 1][j].max(l[i][j + 1])
            };
        }
    }
    let mut ops: Vec<(char, &str)> = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        if i < a.len() && j < b.len() && a[i] == b[j] {
            ops.push((' ', a[i]));
            i += 1;
            j += 1;
        } else if i < a.len() && (j == b.len() || l[i + 1][j] >= l[i][j + 1]) {
            ops.push(('-', a[i]));
            i += 1;
        } else {
            ops.push(('+', b[j]));
            j += 1;
        }
    }
    let near_change = |k: usize| {
        let lo = k.saturating_sub(2);
        let hi = (k + 3).min(ops.len());
        ops[lo..hi].iter().any(|o| o.0 != ' ')
    };
    let mut out = String::new();
    let mut gap = false;
    for (k, (op, line)) in ops.iter().enumerate() {
        if *op != ' ' || near_change(k) {
            if gap {
                out.push_str("…\n");
                gap = false;
            }
            out.push(*op);
            out.push(' ');
            out.push_str(line);
            out.push('\n');
        } else {
            gap = !out.is_empty();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_to_text_keeps_structure() {
        let html = r#"<html><head><style>p{}</style><script>var x="<p>";</script></head>
            <body><h1>Panel &amp; Q&amp;A</h1><p>Speakers:<br>Ada&nbsp;Lovelace &#8211; Analytical</p>
            <!-- hidden --><ul><li>No recording</li><li>Photos OK</li></ul></body></html>"#;
        let t = html_to_text(html);
        assert_eq!(
            t,
            "Panel & Q&A\nSpeakers:\nAda Lovelace – Analytical\nNo recording\nPhotos OK"
        );
    }

    #[test]
    fn chunks_respect_target() {
        let para = "This is a sentence. ".repeat(30);
        let text = format!("Short intro.\n\n{para}\n\nAnother paragraph.");
        let chunks = chunk_text(&text, 200);
        assert!(chunks.iter().all(|c| c.chars().count() <= 200));
        assert!(chunks[0].starts_with("Short intro."));
        assert!(chunks.last().unwrap().ends_with("Another paragraph."));
        assert!(chunks.len() > 2);
    }

    #[test]
    fn slugs_and_truncation() {
        assert_eq!(slug("AMI ES2004a — kick-off!"), "ami-es2004a-kick-off");
        assert_eq!(slug("***"), "session");
        assert_eq!(truncate_chars("héllo", 2), "hé");
        assert_eq!(truncate_chars("hi", 5), "hi");
    }

    #[test]
    fn diff_marks_changes() {
        let d = line_diff("a\nb\nc\n", "a\nB\nc\nd\n");
        assert!(d.contains("- b\n+ B\n"));
        assert!(d.contains("+ d"));
        assert!(line_diff("x\n", "x\n").is_empty());
    }
}
