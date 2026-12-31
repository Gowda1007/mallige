#!/usr/bin/env python3
"""Unified Context-Aware Kannada Audit & Multi-Teacher Resolver.

Combines ALL text, grammar, Sandhi, homophone, and hallucination checks:
  1. Multi-architecture teachers (norm_ref, TinyASR, 600M CTC, clean Whisper, MMS-1B)
  2. Whisper hallucination & repetition loop guard (`clean_whisper_hypothesis`)
  3. Sandhi, mid-word Swara & double-mark/dangling-matra checks (`audit_sandhi_and_marks`)
  4. Morphology (`candidate_stems()` + `kannada_32district_lexicon.db` + `dialect_lexicon_v4.json`)
  5. Homophone & word-level context trigram scoring (`kannada_5gram.arpa` + corpus trigrams)
  6. Non-destructive Bucket D surgical queue (`district_prompt_hint` + `audit_flags`)
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import math
import sqlite3
from pathlib import Path

from advanced_rescue_upgrades import ARPA_PATH, load_arpa_unigrams
from kannada_audit_rules import (
    KN_RE,
    audit_sandhi_and_marks,
    candidate_stems,
    clean_whisper_hypothesis,
    is_kanglish_pair,
    is_phonetic_pair,
    normalize_kannada,
    phonetic_skeleton,
    repetition_loop_detected,
)
from local_ctc_fts_rescue import DEFAULT_DB, DEFAULT_FTS_DB, canonical_district, fts_word_exists

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "ml" / "data" / "gold_bench_v2"
DIALECT_LEX_PATH = ROOT / "ml" / "data" / "dialect_lexicon_v4.json"
LEGACY_DIST_DB = ROOT / "ml" / "data" / "kannada_32district_lexicon.db"
DEFAULT_HOMOPHONE_LOG = OUT_DIR / "homophone_confusion_log.jsonl"
DEFAULT_CONTEXT_QUEUE = OUT_DIR / "context_llm_queue.jsonl"
PURGED_VOCAB_OUT = OUT_DIR / "purged_social_vocab_candidates.json"


def load_dialect_vocab(path: Path = DIALECT_LEX_PATH) -> set[str]:
    """Load all authentic colloquial + standard tokens from nested dialect_lexicon_v4.json."""
    if not path.exists():
        return set()
    raw = json.loads(path.read_text(encoding="utf-8"))
    vocab: set[str] = set()
    if isinstance(raw, dict):
        mappings = raw.get("mappings")
        if isinstance(mappings, dict):
            for k, v in mappings.items():
                for chunk in (k, v):
                    if isinstance(chunk, str):
                        for tok in normalize_kannada(chunk).split():
                            if KN_RE.search(tok):
                                vocab.add(tok)
        for sent in raw.get("sentences", []) or []:
            if isinstance(sent, str):
                for tok in normalize_kannada(sent).split():
                    if KN_RE.search(tok):
                        vocab.add(tok)
    return vocab


def load_district_hints(db_path: Path = LEGACY_DIST_DB) -> tuple[set[str], dict[str, list[str]]]:
    """Load attested Kannada stems (>=2 freq) and top-30 authentic words per canonical district."""
    stems: set[str] = set()
    hints: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    if not db_path.exists():
        return stems, {}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
    for (w,) in conn.execute("SELECT word FROM words WHERE freq >= 2 AND is_kannada = 1"):
        if w and "--" not in w:
            stems.add(w)
    for dist, w, freq in conn.execute("SELECT district, word, freq FROM district_vocab WHERE freq >= 2"):
        cd = canonical_district(dist or "")
        if cd and cd.lower() != "unknown" and w and KN_RE.search(w) and "--" not in w:
            hints[cd][w] += int(freq or 1)
    conn.close()
    top_hints = {d: [w for w, _ in c.most_common(30)] for d, c in hints.items()}
    return stems, top_hints


def build_corpus_ngram_counts(conn: sqlite3.Connection) -> tuple[collections.Counter, collections.Counter, collections.Counter]:
    """Build (unigram, bigram, trigram) counts from verified transcripts (never untrusted sources)."""
    uni: collections.Counter = collections.Counter()
    bi: collections.Counter = collections.Counter()
    tri: collections.Counter = collections.Counter()
    rows = conn.execute(
        "SELECT COALESCE(NULLIF(gold_ref,''), norm_ref) FROM clips WHERE status='GOLD' AND source NOT IN ('youtube_region','scrape_audio')"
    ).fetchall()
    for (txt,) in rows:
        toks = ["<s>"] + [t for t in normalize_kannada(txt or "").split() if t] + ["</s>"]
        for i, t in enumerate(toks):
            uni[t] += 1
            if i >= 1:
                bi[(toks[i - 1], t)] += 1
            if i >= 2:
                tri[(toks[i - 2], toks[i - 1], t)] += 1
    return uni, bi, tri


def word_attested_with_stems(
    cand: str,
    fts_conn: sqlite3.Connection | None,
    dialect_vocab: set[str],
    attested_stems: set[str],
) -> tuple[bool, bool]:
    in_fts = bool(fts_conn and fts_word_exists(fts_conn, cand))
    in_dialect = cand in dialect_vocab
    if in_fts and in_dialect:
        return True, True
    for st in candidate_stems(cand):
        if not in_fts and (st in attested_stems or (fts_conn and fts_word_exists(fts_conn, st))):
            in_fts = True
        if not in_dialect and st in dialect_vocab:
            in_dialect = True
        if in_fts and in_dialect:
            break
    return in_fts, in_dialect


def context_score_word(
    cand: str,
    prev_w: str,
    next_w: str,
    uni: collections.Counter,
    bi: collections.Counter,
    tri: collections.Counter,
    arpa_1g: dict[str, float],
    fts_conn: sqlite3.Connection | None,
    dialect_vocab: set[str],
    attested_stems: set[str],
    acoustic_votes: int,
) -> float:
    """Combined acoustic-vote + sentence-context + morphological lexicon log-score."""
    score = acoustic_votes * 2.2
    if prev_w and next_w:
        score += 2.5 * math.log1p(tri[(prev_w, cand, next_w)])
    if prev_w:
        score += 1.5 * math.log1p(bi[(prev_w, cand)])
    if next_w:
        score += 1.5 * math.log1p(bi[(cand, next_w)])
    score += 0.4 * math.log1p(uni[cand])
    if cand in arpa_1g:
        score += max(-6.0, min(0.0, arpa_1g[cand])) * 0.35 + 1.5
    in_fts, in_dialect = word_attested_with_stems(cand, fts_conn, dialect_vocab, attested_stems)
    if in_fts:
        score += 1.2
    if in_dialect:
        score += 1.0
    if audit_sandhi_and_marks(cand):
        score -= 2.5
    return round(score, 4)


def align_and_triage_clip(
    teachers: dict[str, str],
    uni: collections.Counter,
    bi: collections.Counter,
    tri: collections.Counter,
    arpa_1g: dict[str, float],
    fts_conn: sqlite3.Connection | None,
    dialect_vocab: set[str],
    attested_stems: set[str],
    min_margin: float = 1.6,
) -> tuple[str, str, list[dict], list[dict], list[str]]:
    """Return (resolved_text, bucket, homophone_events, ambiguous_events, audit_flags)."""
    cleaned = dict(teachers)
    if cleaned.get("hyp_whisper"):
        cleaned["hyp_whisper"] = clean_whisper_hypothesis(cleaned["hyp_whisper"])

    non_empty = [(name, txt.split()) for name, txt in cleaned.items() if txt and txt.strip()]
    if not non_empty:
        return "", "EMPTY", [], [], ["empty"]
    if len(non_empty) < 3:
        return " ".join(non_empty[0][1]), "D", [], [{"reason": "need_3_teachers", "have": [n for n, _ in non_empty]}], ["need_3_teachers"]

    # Fast exact-sentence consensus when 2+ teachers (>=3 total) match verbatim and pass grammar checks
    exact_sents = collections.Counter(" ".join(t) for _, t in non_empty)
    top_sent, top_sent_cnt = exact_sents.most_common(1)[0]
    if top_sent_cnt >= 2:
        flags = audit_sandhi_and_marks(top_sent)
        if repetition_loop_detected(top_sent):
            flags.append("repetition_loop")
        return top_sent, ("D" if flags else "A"), [], [], flags

    pref_order = {"hyp_whisper": 0, "hyp_ctc_600m": 1, "hyp_mms": 2, "norm_ref": 3, "hyp_tinyasr": 4}
    by_len = sorted(non_empty, key=lambda x: (len(x[1]), pref_order.get(x[0], 9)))
    anchor_name, anchor = by_len[len(by_len) // 2]
    if not anchor:
        return "", "EMPTY", [], [], ["empty"]

    slots: list[dict[str, list[str]]] = [{w: [anchor_name]} for w in anchor]
    boundary_votes = 0
    for name, toks in non_empty:
        if name == anchor_name:
            continue
        sm = difflib.SequenceMatcher(None, anchor, toks)
        has_bd_diff = False
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    slots[i1 + k].setdefault(toks[j1 + k], []).append(name)
            elif tag == "replace":
                if (i2 - i1) != (j2 - j1):
                    has_bd_diff = True
                for k in range(min(i2 - i1, j2 - j1)):
                    slots[i1 + k].setdefault(toks[j1 + k], []).append(name)
            elif tag in ("insert", "delete"):
                has_bd_diff = True
        if has_bd_diff:
            boundary_votes += 1
    # Flag boundary mismatch when no clean 2-teacher length agreement exists
    same_len_teachers = sum(1 for _, toks in non_empty if len(toks) == len(anchor))
    boundary_mismatch = boundary_votes > 0 and same_len_teachers < 2

    resolved: list[str] = []
    homophones: list[dict] = []
    ambiguous: list[dict] = []
    overall_bucket = "A"

    for i, opt_map in enumerate(slots):
        if len(opt_map) == 1:
            resolved.append(next(iter(opt_map)))
            continue

        ranked_votes = sorted(opt_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        top_w, top_voters = ranked_votes[0]
        second_w, second_voters = ranked_votes[1]
        prev_w = resolved[-1] if resolved else "<s>"
        next_w = anchor[i + 1] if i + 1 < len(anchor) else "</s>"

        if len(top_voters) >= 2 and len(top_voters) > len(second_voters) and not is_phonetic_pair(top_w, second_w):
            resolved.append(top_w)
            continue

        if is_kanglish_pair(top_w, second_w):
            pref = top_w
            for w, voters in opt_map.items():
                if "hyp_whisper" in voters:
                    pref = w
                    break
            resolved.append(pref)
            if overall_bucket == "A":
                overall_bucket = "C"
            continue

        if is_phonetic_pair(top_w, second_w):
            scored = [
                (
                    context_score_word(
                        w, prev_w, next_w, uni, bi, tri, arpa_1g, fts_conn, dialect_vocab, attested_stems, len(voters)
                    ),
                    w,
                    voters,
                )
                for w, voters in opt_map.items()
            ]
            scored.sort(reverse=True)
            best_sc, best_w, best_v = scored[0]
            runner_sc, runner_w, runner_v = scored[1]
            margin = round(best_sc - runner_sc, 4)
            event = {
                "prev": prev_w, "next": next_w,
                "chosen": best_w, "chosen_votes": best_v, "chosen_score": best_sc,
                "alt": runner_w, "alt_votes": runner_v, "alt_score": runner_sc,
                "margin": margin,
                "skeleton": phonetic_skeleton(best_w),
            }
            resolved.append(best_w)
            if margin >= min_margin:
                homophones.append(event)
                if overall_bucket == "A":
                    overall_bucket = "B"
            else:
                ambiguous.append(event)
                overall_bucket = "D"
            continue

        scored = [
            (
                context_score_word(
                    w, prev_w, next_w, uni, bi, tri, arpa_1g, fts_conn, dialect_vocab, attested_stems, len(voters)
                ),
                w,
                voters,
            )
            for w, voters in opt_map.items()
        ]
        scored.sort(reverse=True)
        resolved.append(scored[0][1])
        if len(scored) >= 2 and (scored[0][0] - scored[1][0]) < min_margin + 1.0:
            ambiguous.append({
                "prev": prev_w, "next": next_w,
                "chosen": scored[0][1], "chosen_votes": scored[0][2], "chosen_score": scored[0][0],
                "alt": scored[1][1], "alt_votes": scored[1][2], "alt_score": scored[1][0],
                "margin": round(scored[0][0] - scored[1][0], 4),
            })
            overall_bucket = "D"

    merged_text = " ".join(resolved)
    flags = audit_sandhi_and_marks(merged_text)
    if boundary_mismatch:
        flags.append("word_boundary_mismatch")
    if repetition_loop_detected(merged_text):
        flags.append("repetition_loop")
    if flags:
        # Never auto-verify Sandhi / boundary / double-mark / loop clips without LLM or review
        overall_bucket = "D"
    return merged_text, overall_bucket, homophones, ambiguous, flags


def cmd_purge_social(args: argparse.Namespace) -> None:
    """Quarantine private/scraped social rows from training while preserving isolated dialect words."""
    conn = sqlite3.connect(str(args.db), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    rows = conn.execute(
        "SELECT clip_id, source, district, COALESCE(NULLIF(gold_ref,''), norm_ref) FROM clips "
        "WHERE source IN ('youtube_region','scrape_audio') OR district LIKE 'Creator:%'"
    ).fetchall()
    vocab = collections.Counter()
    for _, _, _, txt in rows:
        for w in normalize_kannada(txt or "").split():
            if KN_RE.search(w) and len(w) >= 2 and "--" not in w:
                vocab[w] += 1
    PURGED_VOCAB_OUT.parent.mkdir(parents=True, exist_ok=True)
    PURGED_VOCAB_OUT.write_text(json.dumps(dict(vocab.most_common()), ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.dry_run and rows:
        conn.execute(
            "UPDATE clips SET status='DROPPED_SOCIAL_PURGE' "
            "WHERE source IN ('youtube_region','scrape_audio') OR district LIKE 'Creator:%'"
        )
        conn.commit()
    conn.close()
    print(f"Purged social/scraped rows: {len(rows)} quarantined | {len(vocab)} isolated vocab candidates -> {PURGED_VOCAB_OUT}")


def cmd_resolve(args: argparse.Namespace) -> None:
    conn = sqlite3.connect(str(args.db), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    fts_conn = sqlite3.connect(str(args.fts_db), timeout=30) if args.fts_db.exists() else None
    arpa_1g = load_arpa_unigrams(ARPA_PATH)
    dialect_vocab = load_dialect_vocab()
    attested_stems, district_hints = load_district_hints()
    uni, bi, tri = build_corpus_ngram_counts(conn)
    print(
        f"Loaded context: {len(uni)} uni, {len(bi)} bi, {len(tri)} tri, "
        f"{len(arpa_1g)} ARPA, {len(dialect_vocab)} dialect, {len(attested_stems)} stems"
    )

    cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
    sel_whisper = "hyp_whisper" if "hyp_whisper" in cols else "''"
    sel_mms = "hyp_mms" if "hyp_mms" in cols else "''"
    rows = conn.execute(
        f"""
        SELECT clip_id, norm_ref, hyp_tinyasr, hyp_ctc_600m, {sel_whisper}, {sel_mms}, split, district
        FROM clips
        WHERE status = 'NEEDS_LLM'
          AND source NOT IN ('youtube_region','scrape_audio')
          AND COALESCE(district,'') NOT LIKE 'Creator:%'
        LIMIT ?
        """,
        (args.limit,),
    ).fetchall()

    counts = collections.Counter()
    flag_counts = collections.Counter()
    rescued = 0
    homo_events_total = 0
    args.homophone_log.parent.mkdir(parents=True, exist_ok=True)
    with args.homophone_log.open("w", encoding="utf-8") as hlog, args.context_queue.open("w", encoding="utf-8") as qlog:
        for cid, norm_ref, h_tiny, h_ctc, h_whisp, h_mms, split, region in rows:
            canon_dist = canonical_district(region or "")
            teachers = {
                "norm_ref": norm_ref or "",
                "hyp_tinyasr": h_tiny or "",
                "hyp_ctc_600m": h_ctc or "",
                "hyp_whisper": h_whisp or "",
                "hyp_mms": h_mms or "",
            }
            merged, bucket, h_ev, a_ev, a_flags = align_and_triage_clip(
                teachers, uni, bi, tri, arpa_1g, fts_conn, dialect_vocab, attested_stems, min_margin=args.min_margin
            )
            counts[bucket] += 1
            for fl in a_flags:
                flag_counts[fl] += 1
            for ev in h_ev:
                homo_events_total += 1
                hlog.write(json.dumps({"clip_id": cid, "district": canon_dist, **ev}, ensure_ascii=False) + "\n")
            if bucket in ("A", "B", "C") and merged.strip() and not args.dry_run:
                conn.execute(
                    "UPDATE clips SET gold_ref=?, status='GOLD', llm_provider=? WHERE clip_id=?",
                    (merged, f"ctx_resolver_{bucket}", cid),
                )
                rescued += 1
            elif bucket == "D":
                qlog.write(json.dumps({
                    "clip_id": cid,
                    "split": split,
                    "district": canon_dist,
                    "district_prompt_hint": district_hints.get(canon_dist, []),
                    "audit_flags": a_flags,
                    "teachers": teachers,
                    "suggested": merged,
                    "ambiguous_slots": a_ev,
                }, ensure_ascii=False) + "\n")

    if not args.dry_run:
        conn.commit()
    conn.close()
    if fts_conn:
        fts_conn.close()
    print(
        f"Triaged {len(rows)} clips -> buckets={dict(counts)} | flags={dict(flag_counts)} "
        f"| auto_rescued={rescued} | homophones_logged={homo_events_total}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("resolve", help="Run unified audit, Sandhi & homophone resolver on NEEDS_LLM")
    r.add_argument("--db", type=Path, default=DEFAULT_DB)
    r.add_argument("--fts-db", type=Path, default=DEFAULT_FTS_DB)
    r.add_argument("--homophone-log", type=Path, default=DEFAULT_HOMOPHONE_LOG)
    r.add_argument("--context-queue", type=Path, default=DEFAULT_CONTEXT_QUEUE)
    r.add_argument("--min-margin", type=float, default=1.6)
    r.add_argument("--limit", type=int, default=60000)
    r.add_argument("--dry-run", action="store_true")

    pg = sub.add_parser("purge-social", help="Quarantine private/scraped social rows cleanly")
    pg.add_argument("--db", type=Path, default=DEFAULT_DB)
    pg.add_argument("--dry-run", action="store_true")

    args = p.parse_args()
    if args.cmd == "resolve":
        cmd_resolve(args)
    elif args.cmd == "purge-social":
        cmd_purge_social(args)


if __name__ == "__main__":
    main()
