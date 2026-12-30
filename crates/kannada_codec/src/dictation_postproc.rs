//! Deterministic post-processing for Kannada voice dictation (Issue #5).
//!
//! Handles spoken Kannada punctuation triggers, safe leading filler cleanup,
//! and an optional runtime Kanglish (Kannada script -> Latin English) toggle.

/// Options controlling runtime dictation text cleanup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostProcOptions {
    /// Replace spoken Kannada punctuation phrases (e.g. `ಪೂರ್ಣವಿರಾಮ` -> `.`).
    pub spoken_punctuation: bool,
    /// Strip hesitation fillers only when they appear at the start of an utterance.
    pub strip_leading_fillers: bool,
    /// Convert common Kannada-transliterated English loanwords into Latin script.
    pub kanglish_to_english: bool,
}

impl Default for PostProcOptions {
    fn default() -> Self {
        Self {
            spoken_punctuation: true,
            strip_leading_fillers: true,
            kanglish_to_english: false,
        }
    }
}

const SPOKEN_PUNCTUATION: &[(&str, &str)] = &[
    ("ಪ್ರಶ್ನಾರ್ಥಕ ಚಿಹ್ನೆ", "?"),
    ("ಆಶ್ಚರ್ಯ ಸೂಚಕ", "!"),
    ("ಪೂರ್ಣವಿರಾಮ", "."),
    ("ಅಲ್ಪವಿರಾಮ", ","),
    ("ಹೊಸ ಸಾಲು", "\n"),
];

const SAFE_START_FILLERS: &[&str] = &["ಉಮ್", "ಹೂಂ", "ಹ್ಮ್", "ಆಆ"];

const KANGLISH_RUNTIME_MAP: &[(&str, &str)] = &[
    ("ಫ್ಲಿಪ್ಕಾರ್ಟ್", "Flipkart"),
    ("ಅಮೆಜಾನ್", "Amazon"),
    ("ಅಮೆಝಾನ್", "Amazon"),
    ("ಟಿಕ್ ಟಾಕ್", "TikTok"),
    ("ಇಂಟರ್ನೆಟ್", "internet"),
    ("ಕಂಪ್ಯೂಟರ್", "computer"),
    ("ಡೆಡ್ಲೈನ್", "deadline"),
    ("ಪ್ರಾಜೆಕ್ಟ್", "project"),
    ("ಮೀಟಿಂಗ್", "meeting"),
    ("ಮೆಸೇಜ್", "message"),
    ("ಮೊಬೈಲ್", "mobile"),
    ("ಲೋಕಾಲಿಟಿ", "locality"),
    ("ವಿಡಿಯೋ", "video"),
    ("ವೀಡಿಯೋ", "video"),
    ("ಆಫೀಸ್", "office"),
    ("ಟಿಕೆಟ್", "ticket"),
    ("ಟ್ರಾಫಿಕ್", "traffic"),
    ("ಬ್ಯಾಂಕ್", "bank"),
    ("ಫೋಟೋ", "photo"),
    ("ಫೋನ್", "phone"),
    ("ಕಾಲ್", "call"),
    ("ಟೈಮ್", "time"),
    ("ಬೈಕ್", "bike"),
    ("ಕಾರ್", "car"),
    ("ಬಸ್", "bus"),
];

/// Apply deterministic post-processing rules to a raw Kannada ASR transcript.
pub fn post_process_dictation(raw: &str, opts: PostProcOptions) -> String {
    let mut text = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return text;
    }

    if opts.strip_leading_fillers {
        loop {
            let mut changed = false;
            for &filler in SAFE_START_FILLERS {
                if let Some(rest) = text.strip_prefix(filler) {
                    let trimmed = rest.trim_start();
                    if !trimmed.is_empty() && rest.starts_with(char::is_whitespace) {
                        text = trimmed.to_string();
                        changed = true;
                        break;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    if opts.spoken_punctuation {
        for &(phrase, sym) in SPOKEN_PUNCTUATION {
            text = text.replace(phrase, sym);
        }
        for sym in [".", ",", "?", "!"] {
            let spaced = format!(" {sym}");
            while text.contains(&spaced) {
                text = text.replace(&spaced, sym);
            }
        }
        while text.contains(" \n") {
            text = text.replace(" \n", "\n");
        }
        while text.contains("\n ") {
            text = text.replace("\n ", "\n");
        }
    }

    if opts.kanglish_to_english {
        text = text
            .split('\n')
            .map(|line| {
                line.split(' ')
                    .map(|tok| {
                        let lead_end = tok
                            .find(|c: char| !matches!(c, '"' | '\'' | '(' | '['))
                            .unwrap_or(tok.len());
                        let prefix = &tok[..lead_end];
                        let rest = &tok[lead_end..];
                        let trimmed =
                            rest.trim_end_matches(['.', ',', '?', '!', '।', '"', '\'', ')', ']']);
                        let suffix = &rest[trimmed.len()..];
                        for &(kn, en) in KANGLISH_RUNTIME_MAP {
                            if trimmed == kn {
                                return format!("{prefix}{en}{suffix}");
                            }
                        }
                        tok.to_string()
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect::<Vec<_>>()
            .join("\n");
    }

    let mut result = text.trim().to_string();
    // Auto-append '?' for clear Kannada question cues when no ending punctuation exists.
    if !result.is_empty()
        && !matches!(
            result.chars().last(),
            Some('.' | '?' | '!' | '।' | ',' | ';' | ':')
        )
    {
        let q_words = [
            "ಯಾರು",
            "ಏನು",
            "ಎಲ್ಲಿ",
            "ಯಾವಾಗ",
            "ಯಾಕೆ",
            "ಹೇಗೆ",
            "ಎಷ್ಟು",
            "ಹೌದಾ",
            "ಗೊತ್ತಾ",
            "ಇದೆಯಾ",
            "ಅಲ್ವಾ",
            "ಬರ್ತೀಯಾ",
            "ಮಾಡ್ತೀಯಾ",
        ];
        if result.split_whitespace().any(|w| q_words.contains(&w)) {
            result.push('?');
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replaces_spoken_punctuation_and_fixes_spacing() {
        let out = post_process_dictation(
            "ನಮಸ್ಕಾರ ಅಲ್ಪವಿರಾಮ ಇವತ್ತು ಮೀಟಿಂಗ್ ಇದೆ ಪೂರ್ಣವಿರಾಮ ಹೊಸ ಸಾಲು ಧನ್ಯವಾದಗಳು ಪ್ರಶ್ನಾರ್ಥಕ ಚಿಹ್ನೆ",
            PostProcOptions::default(),
        );
        assert_eq!(out, "ನಮಸ್ಕಾರ, ಇವತ್ತು ಮೀಟಿಂಗ್ ಇದೆ.\nಧನ್ಯವಾದಗಳು?");
    }

    #[test]
    fn strips_leading_fillers_only_when_followed_by_speech() {
        let out = post_process_dictation("ಉಮ್ ಹೂಂ ನಾಳೆ ಬರ್ತೀನಿ", PostProcOptions::default());
        assert_eq!(out, "ನಾಳೆ ಬರ್ತೀನಿ");

        let single = post_process_dictation("ಹೂಂ", PostProcOptions::default());
        assert_eq!(single, "ಹೂಂ");
    }

    #[test]
    fn toggles_kanglish_runtime_conversion() {
        let input = "ಫ್ಲಿಪ್ಕಾರ್ಟ್ ಮತ್ತು ಅಮೆಜಾನ್ ಮೀಟಿಂಗ್";
        let off = post_process_dictation(input, PostProcOptions::default());
        assert_eq!(off, input);

        let on = post_process_dictation(
            input,
            PostProcOptions {
                kanglish_to_english: true,
                ..Default::default()
            },
        );
        assert_eq!(on, "Flipkart ಮತ್ತು Amazon meeting");

        // Must NOT corrupt longer Kannada words containing loanword prefixes (e.g. ಕಾರ್ inside ಕಾರ್ಯಕ್ರಮ).
        let safe = post_process_dictation(
            "ಕಾರ್ಯಕ್ರಮ ಚೆನ್ನಾಗಿತ್ತು",
            PostProcOptions {
                kanglish_to_english: true,
                ..Default::default()
            },
        );
        assert_eq!(safe, "ಕಾರ್ಯಕ್ರಮ ಚೆನ್ನಾಗಿತ್ತು");

        // Must handle newlines and wrapped quotes/brackets cleanly.
        let nl = post_process_dictation(
            "ನಮಸ್ಕಾರ ಹೊಸ ಸಾಲು (ಅಮೆಜಾನ್) ಫ್ಲಿಪ್ಕಾರ್ಟ್।",
            PostProcOptions {
                kanglish_to_english: true,
                ..Default::default()
            },
        );
        assert_eq!(nl, "ನಮಸ್ಕಾರ\n(Amazon) Flipkart।");
    }

    #[test]
    fn appends_question_mark_for_clear_kannada_questions() {
        assert_eq!(
            post_process_dictation("ನೀವು ಎಲ್ಲಿ ಹೋಗುತ್ತಿದ್ದೀರಿ", PostProcOptions::default()),
            "ನೀವು ಎಲ್ಲಿ ಹೋಗುತ್ತಿದ್ದೀರಿ?"
        );
        assert_eq!(
            post_process_dictation("ಇದು ಚೆನ್ನಾಗಿದೆ.", PostProcOptions::default()),
            "ಇದು ಚೆನ್ನಾಗಿದೆ."
        );
    }
}
