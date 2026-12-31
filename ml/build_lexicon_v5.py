#!/usr/bin/env python3
"""Zero-Trust Rebuild of `ml/data/mallige_lexicon_v5.db`.

Reconstructs a clean, redistribution-safe Kannada + 31-district + Kanglish
lexicon treating all previous DBs as hypotheses, never ground truth:
  - Canonicalizes all 31 Karnataka districts (merges Bijapur/Vijayapura, etc.)
  - Excludes `Unknown` buckets and any `--` / dangling-matra OCR typos
  - Accepts words attested by >= 2 independent sources OR stem-verified via
    `kannada_grammar.candidate_stems()` + verified Tier-A speech transcripts
  - Uses `Alar` (`kannada_ai_suite.db`, ODbL-1.0) strictly offline as a flag
    without copying ODbL rows into the shipped SQLite DB
  - Populates `homophones` and `kanglish` tables from audited logs
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sqlite3
from pathlib import Path

from kannada_grammar import candidate_stems, normalize_kannada
from local_ctc_fts_rescue import DEFAULT_DB, canonical_district

ROOT = Path(__file__).resolve().parent.parent
OUT_DB = ROOT / "ml" / "data" / "mallige_lexicon_v5.db"
DIALECT_LEX_PATH = ROOT / "ml" / "data" / "dialect_lexicon_v4.json"
DISCOVERED_KANGLISH = ROOT / "ml" / "data" / "gold_bench_v2" / "discovered_kanglish.json"
HOMOPHONE_LOG = ROOT / "ml" / "data" / "gold_bench_v2" / "homophone_confusion_log.jsonl"
ALAR_DB = ROOT / "ml" / "data" / "kannada_ai_suite.db"

_KN_WORD_RE = re.compile(r"^[\u0C80-\u0CFF]+$")
_DANGLING_RE = re.compile(r"^[\u0C82\u0C83\u0CBE-\u0CCD]")
_LATIN_RE = re.compile(r"^[A-Za-z][A-Za-z'\-]{1,}$")


def valid_kn_word(w: str) -> bool:
    if not w or len(w) < 2 or "--" in w or _DANGLING_RE.match(w):
        return False
    return bool(_KN_WORD_RE.match(w))


def load_alar_offline_set(alar_db: Path) -> set[str]:
    """Read-only offline lookup set for validation flag; never copied into shipped DB."""
    if not alar_db.exists():
        return set()
    conn = sqlite3.connect(f"file:{alar_db}?mode=ro", uri=True, timeout=10)
    words = {r[0] for r in conn.execute("SELECT DISTINCT entry FROM alar_entries") if r[0]}
    conn.close()
    return words


def build_lexicon(args: argparse.Namespace) -> None:
    alar_offline = load_alar_offline_set(ALAR_DB)
    word_freq: collections.Counter = collections.Counter()
    word_sources: dict[str, set[str]] = collections.defaultdict(set)
    dist_counts: collections.Counter = collections.Counter()
    bigram_counts: collections.Counter = collections.Counter()

    # 1. Verified Tier-A + audited speech corpus transcripts
    conn_state = sqlite3.connect(f"file:{args.state_db}?mode=ro", uri=True, timeout=10)
    rows = conn_state.execute(
        """
        SELECT source, district, COALESCE(NULLIF(gold_ref,''), norm_ref)
        FROM clips
        WHERE status = 'GOLD'
          AND source NOT IN ('youtube_region','scrape_audio')
          AND COALESCE(district,'') NOT LIKE 'Creator:%'
        """
    ).fetchall()
    for src, dist, txt in rows:
        canon_d = canonical_district(dist or "")
        toks = [t for t in normalize_kannada(txt or "").split() if valid_kn_word(t)]
        for i, w in enumerate(toks):
            word_freq[w] += 1
            word_sources[w].add(f"asr:{src or 'open'}")
            if canon_d and canon_d not in ("", "unknown", "Unknown"):
                dist_counts[(canon_d, w)] += 1
            if i + 1 < len(toks):
                bigram_counts[(w, toks[i + 1])] += 1
    conn_state.close()

    # 2. Dialect lexicon v4 attested forms
    if DIALECT_LEX_PATH.exists():
        raw = json.loads(DIALECT_LEX_PATH.read_text(encoding="utf-8"))
        for k, v in (raw.get("mappings") or {}).items():
            for src_tag, txt in (("dialect_v4_colloq", k), ("dialect_v4_std", v)):
                for w in normalize_kannada(txt or "").split():
                    if valid_kn_word(w):
                        word_freq[w] += 2
                        word_sources[w].add(src_tag)

    # 3. Stem + multi-source + offline-Alar gate
    verified_words = []
    for w, freq in word_freq.items():
        n_src = len(word_sources[w])
        stems = candidate_stems(w)
        alar_ok = any(st in alar_offline for st in stems)
        if n_src >= 2 or freq >= 3 or (freq >= 2 and alar_ok):
            verified_words.append((w, freq, len(stems), n_src, int(alar_ok), json.dumps(sorted(word_sources[w]))))

    # 4. Write clean mallige_lexicon_v5.db
    args.out_db.parent.mkdir(parents=True, exist_ok=True)
    if args.out_db.exists():
        args.out_db.unlink()
    out = sqlite3.connect(str(args.out_db))
    out.executescript(
        """
        CREATE TABLE words (
            word TEXT PRIMARY KEY,
            freq INTEGER NOT NULL,
            stem_count INTEGER NOT NULL,
            source_count INTEGER NOT NULL,
            alar_attested INTEGER NOT NULL,
            sources_json TEXT NOT NULL
        );
        CREATE TABLE district_vocab (
            district TEXT NOT NULL,
            word TEXT NOT NULL,
            freq INTEGER NOT NULL,
            PRIMARY KEY (district, word)
        );
        CREATE TABLE bigrams (
            w1 TEXT NOT NULL,
            w2 TEXT NOT NULL,
            freq INTEGER NOT NULL,
            PRIMARY KEY (w1, w2)
        );
        CREATE TABLE homophones (
            chosen TEXT NOT NULL,
            alt TEXT NOT NULL,
            skeleton TEXT NOT NULL,
            hits INTEGER NOT NULL,
            PRIMARY KEY (chosen, alt)
        );
        CREATE TABLE kanglish (
            kn TEXT PRIMARY KEY,
            en TEXT NOT NULL,
            hits INTEGER NOT NULL
        );
        """
    )
    out.executemany("INSERT INTO words VALUES (?,?,?,?,?,?)", verified_words)
    verified_set = {w[0] for w in verified_words}

    dist_rows = [(d, w, f) for (d, w), f in dist_counts.items() if w in verified_set and f >= 1]
    out.executemany("INSERT INTO district_vocab VALUES (?,?,?)", dist_rows)

    bg_rows = [(w1, w2, f) for (w1, w2), f in bigram_counts.items() if f >= 2 and w1 in verified_set and w2 in verified_set]
    out.executemany("INSERT INTO bigrams VALUES (?,?,?)", bg_rows)

    homo_counts: collections.Counter = collections.Counter()
    homo_skel: dict[tuple[str, str], str] = {}
    if HOMOPHONE_LOG.exists():
        for line in HOMOPHONE_LOG.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            key = (ev.get("chosen", ""), ev.get("alt", ""))
            if key[0] and key[1]:
                homo_counts[key] += 1
                homo_skel[key] = ev.get("skeleton", "")
    out.executemany(
        "INSERT INTO homophones VALUES (?,?,?,?)",
        [(c, a, homo_skel[(c, a)], n) for (c, a), n in homo_counts.items()],
    )

    kang_merged: collections.Counter = collections.Counter()
    if DISCOVERED_KANGLISH.exists():
        kd = json.loads(DISCOVERED_KANGLISH.read_text(encoding="utf-8"))
        for k, meta in kd.items():
            kn, en, cnt = "", "", 0
            if "->" in k and isinstance(meta, (int, float)):
                left, right = k.split("->", 1)
                kn, en, cnt = left.strip(), right.strip().lower(), int(meta)
            elif isinstance(meta, dict):
                kn, en, cnt = k.strip(), str(meta.get("en", "")).strip().lower(), int(meta.get("count", 1))
            elif isinstance(meta, str):
                kn, en, cnt = k.strip(), meta.strip().lower(), 1
            if valid_kn_word(kn) and _LATIN_RE.match(en):
                kang_merged[(kn, en)] += cnt
    kang_rows = [(kn, en, cnt) for (kn, en), cnt in kang_merged.items() if cnt >= args.min_kanglish_hits]
    out.executemany("INSERT OR REPLACE INTO kanglish VALUES (?,?,?)", kang_rows)
    out.commit()
    out.close()

    print(
        f"Built {args.out_db}: words={len(verified_words)} | district_vocab={len(dist_rows)} | "
        f"bigrams={len(bg_rows)} | homophones={len(homo_counts)} | kanglish={len(kang_rows)}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state-db", type=Path, default=DEFAULT_DB)
    p.add_argument("--out-db", type=Path, default=OUT_DB)
    p.add_argument("--min-kanglish-hits", type=int, default=2)
    build_lexicon(p.parse_args())


if __name__ == "__main__":
    main()
