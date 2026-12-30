"""Build unified read-only `ml/data/mallige_lexicon.db` without modifying legacy DBs.

Tables:
  - `words(word TEXT PRIMARY KEY, source TEXT)`  <- open_kannada_wordlist.txt (Alar + 32-district)
  - `dialects(variant TEXT PRIMARY KEY, standard TEXT, region TEXT)` <- dialect_lexicon_v3.json
  - `loanwords(kn TEXT PRIMARY KEY, en TEXT)` <- core Kanglish runtime pairs
"""

from __future__ import annotations

import json
import sqlite3
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "ml/data"
WORDLIST = DATA_DIR / "open_kannada_wordlist.txt"
DIALECT_JSON = DATA_DIR / "dialect_lexicon_v3.json"
OUT_DB = DATA_DIR / "mallige_lexicon.db"

CORE_LOANWORDS = [
    ("ಫ್ಲಿಪ್ಕಾರ್ಟ್", "Flipkart"),
    ("ಅಮೆಜಾನ್", "Amazon"),
    ("ಮೀಟಿಂಗ್", "meeting"),
    ("ಆಫೀಸ್", "office"),
    ("ಪ್ರಾಜೆಕ್ಟ್", "project"),
    ("ಇಮೇಲ್", "email"),
    ("ಮೆಸೇಜ್", "message"),
    ("ಫೋನ್", "phone"),
    ("ಕಂಪ್ಯೂಟರ್", "computer"),
    ("ಇಂಟರ್ನೆಟ್", "internet"),
    ("ಸಾಫ್ಟ್ವೇರ್", "software"),
    ("ಡೌನ್ಲೋಡ್", "download"),
    ("ಅಪ್ಲೋಡ್", "upload"),
    ("ಲಾಗಿನ್", "login"),
    ("ಪಾಸ್ವರ್ಡ್", "password"),
    ("ವಾಟ್ಸಾಪ್", "WhatsApp"),
    ("ಯೂಟ್ಯೂಬ್", "YouTube"),
    ("ಗೂಗಲ್", "Google"),
]


def main() -> None:
    if not WORDLIST.is_file():
        raise FileNotFoundError(f"Missing {WORDLIST}; run ml/build_open_lexicon.py first.")

    tmp_db = OUT_DB.with_suffix(".db.tmp")
    tmp_db.unlink(missing_ok=True)
    conn = sqlite3.connect(str(tmp_db))
    try:
        conn.executescript(
            """
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE words (word TEXT PRIMARY KEY, source TEXT NOT NULL);
            CREATE TABLE dialects (variant TEXT PRIMARY KEY, standard TEXT NOT NULL, region TEXT NOT NULL);
            CREATE TABLE loanwords (kn TEXT PRIMARY KEY, en TEXT NOT NULL);
            """
        )
        words = [
            (unicodedata.normalize("NFC", line.strip()), "merged_alar_32district")
            for line in WORDLIST.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        conn.executemany("INSERT OR IGNORE INTO words (word, source) VALUES (?, ?)", words)

        dialect_rows: list[tuple[str, str, str]] = []
        if DIALECT_JSON.is_file():
            raw = json.loads(DIALECT_JSON.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, str):
                        dialect_rows.append((k, v, "general"))
                    elif isinstance(v, dict):
                        std = str(v.get("standard") or v.get("canonical") or "")
                        reg = str(v.get("region") or v.get("dialect") or "general")
                        if std:
                            dialect_rows.append((k, std, reg))
        conn.executemany(
            "INSERT OR IGNORE INTO dialects (variant, standard, region) VALUES (?, ?, ?)",
            dialect_rows,
        )
        conn.executemany(
            "INSERT OR IGNORE INTO loanwords (kn, en) VALUES (?, ?)",
            CORE_LOANWORDS,
        )
        conn.commit()
        counts = {
            "words": conn.execute("SELECT COUNT(*) FROM words").fetchone()[0],
            "dialects": conn.execute("SELECT COUNT(*) FROM dialects").fetchone()[0],
            "loanwords": conn.execute("SELECT COUNT(*) FROM loanwords").fetchone()[0],
        }
    finally:
        conn.close()

    tmp_db.replace(OUT_DB)
    counts["db_mb"] = round(OUT_DB.stat().st_size / (1024 * 1024), 2)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
