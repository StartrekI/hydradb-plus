//! Cypher's `=~`: Java's `Pattern.matches`, the whole string against the
//! pattern, run on the `regex` crate. The two dialects agree on most syntax
//! but not on defaults: Java's `\d`, `\w`, `\s` and `\b` are ASCII, `.` stops
//! at every line terminator (not only `\n`), and `(?i)` folds ASCII letters
//! only (`'CAFÉ' =~ '(?i)café'` is false). Each is translated to the regex
//! that means the same; a construct the crate cannot express (lookaround,
//! backreferences, `\p{…}`, flags other than a leading `i`/`s`) is refused
//! rather than run with a different meaning.

use std::cell::RefCell;
use std::collections::VecDeque;

use regex::Regex;

/// Compiled patterns per thread: `=~` usually has one constant pattern
/// evaluated on every row.
const CACHE_CAPACITY: usize = 64;

thread_local! {
    static CACHE: RefCell<VecDeque<(String, Result<Regex, String>)>> =
        const { RefCell::new(VecDeque::new()) };
}

/// Whether `text` matches `pattern` as a whole, as Java's
/// `Pattern.matches(pattern, text)`; `Err` with the reason for a pattern
/// that is invalid or uses what is not supported.
pub(crate) fn matches(text: &str, pattern: &str) -> Result<bool, String> {
    CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let position = cache.iter().position(|(cached, _)| cached == pattern);
        let entry = match position {
            Some(position) => cache.remove(position).expect("found above"),
            None => (pattern.to_string(), compile(pattern)),
        };
        let result = entry
            .1
            .as_ref()
            .map(|regex| regex.is_match(text))
            .map_err(Clone::clone);
        cache.push_front(entry);
        cache.truncate(CACHE_CAPACITY);
        result
    })
}

fn compile(pattern: &str) -> Result<Regex, String> {
    let translated = translate(pattern)?;
    Regex::new(&format!(r"\A(?:{translated})\z")).map_err(|err| format!("Invalid Regex: {err}"))
}

const LINE_TERMINATORS: &str = r"\n\r\u{85}\u{2028}\u{2029}";

/// The `regex` crate pattern meaning what `pattern` means to Java.
fn translate(pattern: &str) -> Result<String, String> {
    let unsupported = |what: &str| Err(format!("regular expression {what} is not supported"));
    let chars: Vec<char> = pattern.chars().collect();
    let mut at = 0;
    let (mut ignore_case, mut dot_all) = (false, false);
    // A leading `(?is)`; Java's other flags change what the crate's mean.
    if chars.starts_with(&['(', '?']) {
        let mut end = 2;
        while end < chars.len() && chars[end].is_ascii_alphabetic() {
            end += 1;
        }
        if chars.get(end) == Some(&')') {
            for flag in &chars[2..end] {
                match flag {
                    'i' => ignore_case = true,
                    's' => dot_all = true,
                    other => return unsupported(&format!("flag (?{other})")),
                }
            }
            at = end + 1;
        }
    }
    let mut out = String::new();
    let mut in_class = false;
    while at < chars.len() {
        let c = chars[at];
        at += 1;
        // A range inside a class, `a-z`; under (?i) its letters' other case
        // joins it (`A-Z`), as Java's ASCII case folding has it.
        if in_class && c.is_ascii_alphanumeric() && chars.get(at) == Some(&'-') {
            if let Some(&hi) = chars.get(at + 1).filter(|hi| hi.is_ascii_alphanumeric()) {
                out.extend([c, '-', hi]);
                if ignore_case {
                    for letter in (c..=hi).filter(char::is_ascii_alphabetic) {
                        if !(c..=hi).contains(&flip_case(letter)) {
                            out.push(flip_case(letter));
                        }
                    }
                }
                at += 2;
                continue;
            }
        }
        match c {
            '\\' => {
                let Some(&next) = chars.get(at) else {
                    return Err("Invalid Regex: a trailing backslash".to_string());
                };
                at += 1;
                match next {
                    'd' => out.push_str(if in_class { "0-9" } else { "[0-9]" }),
                    'D' => out.push_str("[^0-9]"),
                    'w' => out.push_str(if in_class {
                        "a-zA-Z0-9_"
                    } else {
                        "[a-zA-Z0-9_]"
                    }),
                    'W' => out.push_str("[^a-zA-Z0-9_]"),
                    's' => out.push_str(if in_class {
                        r" \t\n\x0B\f\r"
                    } else {
                        r"[ \t\n\x0B\f\r]"
                    }),
                    'S' => out.push_str(r"[^ \t\n\x0B\f\r]"),
                    'b' if in_class => return unsupported(r"\b inside a character class"),
                    'b' => out.push_str(r"(?-u:\b)"),
                    'B' => out.push_str(r"(?-u:\B)"),
                    'A' | 'z' if !in_class => out.extend(['\\', next]),
                    't' | 'n' | 'r' | 'f' => out.extend(['\\', next]),
                    'a' => out.push_str(r"\x07"),
                    'e' => out.push_str(r"\x1B"),
                    'x' | 'u' => {
                        let digits = if next == 'x' { 2 } else { 4 };
                        let hex: String =
                            chars.get(at..at + digits).unwrap_or(&[]).iter().collect();
                        if hex.len() != digits || !hex.chars().all(|h| h.is_ascii_hexdigit()) {
                            return unsupported(&format!(r"escape \{next} of this form"));
                        }
                        at += digits;
                        out.push_str(&format!(r"\x{{{hex}}}"));
                    }
                    'Q' => {
                        let start = at;
                        while at < chars.len()
                            && !(chars[at] == '\\' && chars.get(at + 1) == Some(&'E'))
                        {
                            at += 1;
                        }
                        let quoted: String = chars[start..at].iter().collect();
                        at = (at + 2).min(chars.len());
                        for q in quoted.chars() {
                            push_literal(&mut out, q, ignore_case, in_class);
                        }
                    }
                    other if other.is_ascii_alphanumeric() => {
                        return unsupported(&format!(r"escape \{other}"));
                    }
                    other => push_literal(&mut out, other, ignore_case, in_class),
                }
            }
            '[' if !in_class => {
                in_class = true;
                out.push('[');
                if chars.get(at) == Some(&'^') {
                    out.push('^');
                    at += 1;
                }
                // A leading `]` is a literal in both dialects.
                if chars.get(at) == Some(&']') {
                    out.push_str(r"\]");
                    at += 1;
                }
            }
            '[' => return unsupported("nested character class"),
            ']' if in_class => {
                in_class = false;
                out.push(']');
            }
            '.' if !in_class => {
                if dot_all {
                    out.push_str("(?s:.)");
                } else {
                    out.push_str(&format!("[^{LINE_TERMINATORS}]"));
                }
            }
            '(' if !in_class && chars.get(at) == Some(&'?') => {
                // Only groups that capture nothing new or are named.
                let rest: String = chars[at..].iter().take(3).collect();
                if rest.starts_with("?:") {
                    out.push_str("(?:");
                    at += 2;
                } else if rest.starts_with("?<")
                    && !rest.starts_with("?<=")
                    && !rest.starts_with("?<!")
                {
                    out.push_str("(?<");
                    at += 2;
                } else {
                    return unsupported("group (? … ) of this kind");
                }
            }
            // Java's `$` also matches before a final line terminator; at the
            // pattern's end the whole-string match makes them the same.
            '$' if !in_class => {
                let rest: String = chars[at..].iter().collect();
                if !rest.chars().all(|r| r == ')' || r == '$') {
                    return unsupported("$ before the end of the pattern");
                }
                out.push('$');
            }
            '-' | '~' | '&' if in_class => {
                if c == '&' && chars.get(at) == Some(&'&') {
                    out.push_str("&&");
                    at += 1;
                } else {
                    out.push('\\');
                    out.push(c);
                }
            }
            '-' if !in_class => out.push('-'),
            c => push_literal_or_meta(&mut out, c, ignore_case, in_class),
        }
    }
    if in_class {
        return Err("Invalid Regex: an unclosed character class".to_string());
    }
    Ok(out)
}

fn flip_case(letter: char) -> char {
    if letter.is_ascii_lowercase() {
        letter.to_ascii_uppercase()
    } else {
        letter.to_ascii_lowercase()
    }
}

/// A character Java reads as itself, escaped if the crate would not.
fn push_literal(out: &mut String, c: char, ignore_case: bool, in_class: bool) {
    if ignore_case && c.is_ascii_alphabetic() {
        if in_class {
            out.extend([c, flip_case(c)]);
        } else {
            out.extend(['[', c, flip_case(c), ']']);
        }
    } else {
        // The crate's own escaping: its metacharacters only (`\<`, `\,`
        // mean something else to it, or nothing).
        out.push_str(&regex::escape(c.encode_utf8(&mut [0; 4])));
    }
}

/// A character outside an escape: Java's metacharacters are the crate's;
/// anything else is a literal.
fn push_literal_or_meta(out: &mut String, c: char, ignore_case: bool, in_class: bool) {
    let meta = if in_class {
        matches!(c, '^')
    } else {
        matches!(c, '^' | '|' | '?' | '*' | '+' | '(' | ')' | '{' | '}')
    };
    if meta {
        out.push(c);
    } else {
        push_literal(out, c, ignore_case, in_class);
    }
}

#[cfg(test)]
mod tests {
    use super::matches;

    /// Each answer is Neo4j 5.26's (Java's `Pattern.matches`).
    #[test]
    fn patterns_match_as_java_does() {
        for (text, pattern, expected) in [
            ("abc", "a.c", true),
            ("abc", "a", false),
            ("abc", ".*b.*", true),
            ("abc", "b", false),
            ("ABC", "(?i)abc", true),
            ("CAFÉ", "(?i)café", false),
            ("Café", "(?i)CAFé", true),
            ("a\nb", "a.b", false),
            ("a\rb", "a.b", false),
            ("a\nb", "(?s)a.b", true),
            ("٣", r"\d", false),
            ("7", r"\d", true),
            ("é", r"\w", false),
            ("a b", r"a\sb", true),
            ("a.c", r"a\.c", true),
            ("aXc", r"a\.c", false),
            ("", "", true),
            ("x", "", false),
            ("a+b", r"\Qa+b\E", true),
            ("aab", r"\Qa+b\E", false),
            ("<a>", r"\<a\>", true),
            ("M", "(?i)[a-z]", true),
            ("-", "[a-c-]", true),
            ("b", "[^a]", true),
            ("]", "[]a]", true),
            ("ab", "(?:a)(?<n>b)", true),
            ("ab", "ab$", true),
            ("a", "a|b", true),
            ("aaa", "a{2,3}", true),
            ("A", r"\x41", true),
            ("A", r"\u0041", true),
            ("hi you", r"hi\b.*", true),
        ] {
            assert_eq!(
                matches(text, pattern),
                Ok(expected),
                "{text:?} =~ {pattern:?}"
            );
        }
    }

    #[test]
    fn what_cannot_mean_the_same_is_refused() {
        for pattern in [
            r"(ab)\1",
            "a(?=b)b",
            "a(?!b)",
            r"\p{Alpha}",
            "(?m)a",
            "a(?i)b",
            "a$b",
            "[",
            r"\",
        ] {
            assert!(matches("ab", pattern).is_err(), "{pattern:?}");
        }
    }
}
