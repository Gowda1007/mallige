"""Merge open-source Kannada dictionary (knadh/alar) into a clean deduplicated wordlist.

Downloads Alar YAML/JSON strictly from upstream GitHub (no copyright-restricted dumps)
and prints coverage stats against `ml/data/kannada_32district_lexicon.db` without
overwriting the bundled DB unless `--write-db` is passed.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALAR_URL = "https://raw.githubusercontent.com/alar-dict/data/master/alar.yml"
DEFAULT_DB = ROOT / "ml/data/kannada_32district_lexicon.db"
DEFAULT_OUT = ROOT / "ml/data/open_kannada_wordlist.txt"


def is_kannada_word(word: str) -> bool:
    return bool(word) and any("\u0c80" <= ch <= "\u0cff" for ch in word)


def fetch_alar_entries(url: str = ALAR_URL) -> list[str]:
    print(f"[alar] Fetching {url}...", flush=True)
    raw = urllib.request.urlopen(url, timeout=60).read().decode("utf-8", errors="replace")
    words: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if line.startswith("  entry:"):
            val = line.split(":", 1)[1].strip().strip('"').strip("'")
            val = unicodedata.normalize("NFC", val)
            if is_kannada_word(val):
                words.append(val)
    return sorted(set(words))


def load_existing_db_words(db_path: Path) -> set[str]:
    if not db_path.is_file():
        return set()
    conn = sqlite3.connect(str(db_path))
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        existing: set[str] = set()
        for tbl in tables:
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tbl})")]
            for col in cols:
                if "word" in col.lower() or "term" in col.lower() or "lemma" in col.lower():
                    for (val,) in conn.execute(f"SELECT DISTINCT {col} FROM {tbl} WHERE {col} IS NOT NULL"):
                        if isinstance(val, str) and is_kannada_word(val):
                            existing.add(unicodedata.normalize("NFC", val.strip()))
        return existing
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    alar_words = fetch_alar_entries()
    existing = load_existing_db_words(args.db)
    new_words = [w for w in alar_words if w not in existing]
    print(json.dumps({
        "alar_unique_entries": len(alar_words),
        "existing_db_entries": len(existing),
        "new_entries": len(new_words),
    }, indent=2))
    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(sorted(existing | set(alar_words))) + "\n", encoding="utf-8")
        print(f"[out] Wrote merged wordlist to {args.out}")


if __name__ == "__main__":
    main()
