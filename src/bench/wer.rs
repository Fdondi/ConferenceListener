//! Word error rate with light normalization (case, punctuation).

#[derive(Debug, Clone, PartialEq)]
pub struct WerResult {
    pub ref_words: usize,
    pub substitutions: usize,
    pub deletions: usize,
    pub insertions: usize,
}

impl WerResult {
    pub fn wer(&self) -> f64 {
        (self.substitutions + self.deletions + self.insertions) as f64
            / self.ref_words.max(1) as f64
    }
}

pub fn normalize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '\'' {
                c
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

pub fn compute(reference: &str, hypothesis: &str) -> WerResult {
    let r = normalize(reference);
    let h = normalize(hypothesis);
    // dp[j] = (cost, subs, dels, ins) aligning r[..i] with h[..j]
    let mut prev: Vec<(usize, usize, usize, usize)> = (0..=h.len()).map(|j| (j, 0, 0, j)).collect();
    for i in 1..=r.len() {
        let mut cur = vec![(i, 0, i, 0); h.len() + 1];
        for j in 1..=h.len() {
            let sub = if r[i - 1] == h[j - 1] { 0 } else { 1 };
            let d = prev[j - 1];
            let diag = (d.0 + sub, d.1 + sub, d.2, d.3);
            let u = prev[j];
            let del = (u.0 + 1, u.1, u.2 + 1, u.3);
            let l = cur[j - 1];
            let ins = (l.0 + 1, l.1, l.2, l.3 + 1);
            cur[j] = [diag, del, ins].into_iter().min_by_key(|x| x.0).unwrap();
        }
        prev = cur;
    }
    let (_, s, d, i) = prev[h.len()];
    WerResult {
        ref_words: r.len(),
        substitutions: s,
        deletions: d,
        insertions: i,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_after_normalization() {
        assert_eq!(compute("Hello, World!", "hello world").wer(), 0.0);
    }

    #[test]
    fn counts_edit_types() {
        let r = compute("the cat sat on the mat", "the bat sat on mat");
        assert_eq!((r.substitutions, r.deletions, r.insertions), (1, 1, 0));
        assert!((r.wer() - 2.0 / 6.0).abs() < 1e-9);
        let r = compute("a b c", "a x b c");
        assert_eq!((r.substitutions, r.deletions, r.insertions), (0, 0, 1));
    }

    #[test]
    fn empty_hypothesis() {
        let r = compute("one two three", "");
        assert_eq!(r.deletions, 3);
        assert_eq!(r.wer(), 1.0);
    }
}
