#!/usr/bin/env python3
"""Unified Kannada Text, Sandhi, Phonetic, Register & Hallucination Audit Rules.

Consolidates all proven linguistic and ASR-hygiene guards from across Mallige:
  - `kannada_grammar.py`: NFC/matra healing, Vibhakti & Sandhi stemming, phonetic keys
  - `fix_sandhi_with_gemini.py`: MID_SWARA_RE (mid-word Swaras) & DOUBLE_MARK_RE
  - `repair_audit_v4.py`: repetition loop & Whisper low-Kannada hallucination guard
  - `compute_dialect_differences.py`: formal vs colloquial vs Kanglish markers
  - `homophone_context_resolver.py`: minimal-pair & near-homophone folding
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter

from kannada_grammar import candidate_stems, normalize_kannada, phonetic_key

MID_SWARA_RE = re.compile(r"[\u0C82\u0C83\u0CBE-\u0CCD][\u0C85-\u0C94]")
DOUBLE_MARK_RE = re.compile(r"\u0CCD\u0CCD|[\u0CBE-\u0CCC]{2}")
DANGLING_MATRA_RE = re.compile(r"^[\u0C82\u0C83\u0CBE-\u0CCD]")
KN_RE = re.compile(r"[\u0C80-\u0CFF]")
LATIN_RE = re.compile(r"[A-Za-z]{2,}")

# Common Kannada script acronyms that validly chain Swaras inside abbreviations
KNOWN_KN_ACRONYMS = {
    "ಬಿಪಿಎಲ್", "ಇವಿಎಂ", "ಜೆಡಿಎಸ್", "ಆರ್ಟಿಪಿಸಿಆರ್", "ಡಿಎಸ್ಎಲ್ಆರ್",
    "ಸಿಎನ್ಎಸ್", "ಐವಿಎಫ್", "ಎಸ್ಡಿಎಂ", "ಎಂಆರ್ಐ", "ಜಿಎಸ್ಟಿ", "ಎಚ್ಆರ್",
    "ಕೆಪಿಸಿಸಿ", "ಯುಪಿಐ", "ಓಟಿಪಿ", "ಪಿಡಿಎಫ್", "ಸಿಇಒ",
}

KANGLISH_LOANWORDS = {
    "ಆಫೀಸ್", "ಟೈಮ್", "ಕಾಲ್", "ಪ್ರಾಬ್ಲಮ್", "ಮೀಟಿಂಗ್", "ಫೋನ್", "ವಿಡಿಯೋ",
    "ಕಂಪ್ಯೂಟರ್", "ಬಸ್", "ಟ್ರೈನ್", "ಚಾರ್ಜ್", "ಮೆಸೇಜ್", "ಲಾಗಿನ್", "ಅಪ್ಲೋಡ್",
    "ಡೌನ್ಲೋಡ್", "ಸಿಗ್ನಲ್", "ನೆಟ್ವರ್ಕ್", "ರೋಡ್", "ಹಾಸ್ಪಿಟಲ್", "ಸ್ಕೂಲ್", "ಕಾಲೇಜ್",
}
FORMAL_ENDINGS = ("ತ್ತದೆ", "ತ್ತವೆ", "ಇದ್ದಾರೆ", "ಇದ್ದರು", "ಆಗಿದೆ", "ಎಂದು", "ಅಲ್ಲದೆ", "ಹಾಗೂ")
SPOKEN_MARKERS = ("ತೈತಿ", "ಅಂತ", "ಆಗ್ತಾ", "ಮಾಡ್ತಾ", "ಬರ್ತಾ", "ಹೋಗ್ತಾ", "ನಮ್", "ಅವ್ರು", "ಇವ್ರು", "ಕಣೋ", "ರೀ")

_EXTRA_PHONETIC_FOLDS = str.maketrans({
    "ಟ": "ತ", "ಠ": "ತ", "ಡ": "ದ", "ಢ": "ದ",
    "ೆ": "ಿ", "ೊ": "ು",
    "ಂ": "", "ಃ": "",
})


def kn_ratio(text: str) -> float:
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return 0.0
    return sum("\u0C80" <= c <= "\u0CFF" for c in letters) / len(letters)


def repetition_loop_detected(text: str) -> bool:
    """Detect ASR decoding loops (3+ consecutive identical words or consecutive AB-AB-AB bigrams)."""
    toks = normalize_kannada(text).split()
    if len(toks) >= 3:
        for i in range(len(toks) - 2):
            if toks[i] == toks[i + 1] == toks[i + 2]:
                return True
    if len(toks) >= 6:
        for i in range(len(toks) - 5):
            if toks[i] == toks[i + 2] == toks[i + 4] and toks[i + 1] == toks[i + 3] == toks[i + 5]:
                return True
    return False


def clean_whisper_hypothesis(hyp: str, whisper_lang: str = "") -> str:
    """Drop Whisper hallucinations (looping or non-Kannada garbage unless verified English)."""
    t = unicodedata.normalize("NFC", hyp or "").strip()
    if not t or repetition_loop_detected(t):
        return ""
    if kn_ratio(t) < 0.40 and whisper_lang != "en":
        return ""
    return t


def audit_sandhi_and_marks(text: str) -> list[str]:
    """Return grammar/encoding issues: 'double_mark', 'mid_swara', 'dangling_matra'."""
    t = normalize_kannada(text)
    flags: list[str] = []
    if not t:
        return flags
    if DANGLING_MATRA_RE.match(t):
        flags.append("dangling_matra")
    if DOUBLE_MARK_RE.search(t):
        flags.append("double_mark")
    for tok in t.split():
        if MID_SWARA_RE.search(tok):
            if not any(tok.startswith(acr) for acr in KNOWN_KN_ACRONYMS):
                flags.append("mid_swara")
                break
    return flags


def phonetic_skeleton(word: str) -> str:
    k = phonetic_key(re.sub(r"[^\u0C80-\u0CFF]", "", word or ""))
    k = k.translate(_EXTRA_PHONETIC_FOLDS)
    return re.sub(r"(.)\u0CCD\1", r"\1", k)


def is_phonetic_pair(a: str, b: str) -> bool:
    if not a or not b or a == b:
        return False
    if not (KN_RE.search(a) and KN_RE.search(b)):
        return False
    sa, sb = phonetic_skeleton(a), phonetic_skeleton(b)
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    if min(len(sa), len(sb)) >= 4 and abs(len(sa) - len(sb)) <= 1:
        return difflib.SequenceMatcher(None, sa, sb).ratio() >= 0.80
    return False


def is_kanglish_pair(a: str, b: str) -> bool:
    return bool((re.search(r"[A-Za-z]", a) and KN_RE.search(b)) or (KN_RE.search(a) and re.search(r"[A-Za-z]", b)))


def classify_register(text: str) -> dict[str, bool]:
    t = normalize_kannada(text)
    words = t.split()
    return {
        "kanglish": bool(LATIN_RE.search(t) or (set(words) & KANGLISH_LOANWORDS)),
        "formal": any(w.endswith(FORMAL_ENDINGS) or w in FORMAL_ENDINGS for w in words),
        "colloquial": any(m in t for m in SPOKEN_MARKERS),
    }


__all__ = [
    "DOUBLE_MARK_RE",
    "KN_RE",
    "MID_SWARA_RE",
    "audit_sandhi_and_marks",
    "candidate_stems",
    "classify_register",
    "clean_whisper_hypothesis",
    "is_kanglish_pair",
    "is_phonetic_pair",
    "kn_ratio",
    "normalize_kannada",
    "phonetic_key",
    "phonetic_skeleton",
    "repetition_loop_detected",
]
