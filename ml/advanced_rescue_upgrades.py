#!/usr/bin/env python3
"""Zero-Credit Word-Level ROVER Merge, Pure-Python ARPA Scoring, & HF Sync.

Designed for healthy CPU/RAM usage via `psutil` resource guards and
zero native C++ build dependencies (no pyctcdecode/kenlm compile needed).
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import os
import sqlite3
import tarfile
import time
from pathlib import Path

import psutil

from local_ctc_fts_rescue import (
    DEFAULT_DB,
    DEFAULT_FTS_DB,
    fts_word_exists,
    load_kanglish_maps,
    normalize_with_kanglish,
)

ROOT = Path(__file__).resolve().parent.parent
ARPA_PATH = ROOT / "ml" / "data" / "indic_conformer_ctc_int8" / "kannada_5gram.arpa"


def check_resources(min_ram_gb: float = 2.5) -> None:
    vm = psutil.virtual_memory()
    avail_gb = vm.available / (1024 ** 3)
    if avail_gb < min_ram_gb:
        raise SystemExit(f"Resource guard: only {avail_gb:.2f} GB RAM free (< {min_ram_gb} GB).")
    print(f"Resource check OK: {avail_gb:.2f} GB RAM free, CPU {psutil.cpu_percent(interval=0.2):.1f}%")


def load_arpa_unigrams(arpa_path: Path, max_entries: int = 250_000) -> dict[str, float]:
    """Load 1-gram log-probs from `kannada_5gram.arpa` in pure Python (~25 MB RAM)."""
    scores: dict[str, float] = {}
    if not arpa_path.exists():
        return scores
    in_1g = False
    with arpa_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s == "\\1-grams:":
                in_1g = True
                continue
            if in_1g:
                if s.startswith("\\"):
                    break
                parts = s.split("\t")
                if len(parts) >= 2:
                    try:
                        scores[parts[1]] = float(parts[0])
                    except ValueError:
                        pass
                    if len(scores) >= max_entries:
                        break
    return scores


def rover_word_merge(
    candidates: list[str],
    fts_conn: sqlite3.Connection | None,
    unigrams: dict[str, float],
) -> tuple[str, float]:
    """Align words across teachers against the median-length anchor and vote per word."""
    non_empty = [c.split() for c in candidates if c.strip()]
    if len(non_empty) < 2:
        return (" ".join(non_empty[0]) if non_empty else "", 0.0)

    # Anchor on the median-length hypothesis
    non_empty.sort(key=len)
    anchor = non_empty[len(non_empty) // 2]
    if not anchor:
        return ("", 0.0)

    slots: list[list[str]] = [[w] for w in anchor]
    for hyp in non_empty:
        if hyp is anchor:
            continue
        sm = difflib.SequenceMatcher(None, anchor, hyp)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag in ("equal", "replace"):
                for k in range(min(i2 - i1, j2 - j1)):
                    slots[i1 + k].append(hyp[j1 + k])

    merged: list[str] = []
    agreed = 0
    for opts in slots:
        counts = collections.Counter(opts)
        top_w, top_cnt = counts.most_common(1)[0]
        if top_cnt >= 2:
            agreed += 1
            merged.append(top_w)
        else:
            # Tie-break using FTS5 real-word check + ARPA 1-gram log-prob
            def score_word(w: str) -> tuple[int, float]:
                in_fts = 1 if (fts_conn and fts_word_exists(fts_conn, w)) else 0
                return (in_fts, unigrams.get(w, -99.0))

            merged.append(max(opts, key=score_word))

    agreement_ratio = agreed / max(len(anchor), 1)
    return (" ".join(merged), agreement_ratio)


def cmd_rover_merge(db_path: Path, fts_db: Path, min_agreement: float) -> None:
    check_resources(2.0)
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    fts_conn = sqlite3.connect(str(fts_db), timeout=30) if fts_db.exists() else None
    unigrams = load_arpa_unigrams(ARPA_PATH)
    print(f"Loaded {len(unigrams)} ARPA 1-gram scores for tie-breaking.")

    cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
    if "hyp_whisper" not in cols or "hyp_ctc_600m" not in cols:
        print("Missing teacher columns; run rescue-ctc and rescue-triple first.")
        return

    rows = conn.execute(
        "SELECT clip_id, raw_ref, hyp_tinyasr, hyp_ctc_600m, hyp_whisper FROM clips "
        "WHERE status='NEEDS_LLM' AND hyp_tinyasr != '' AND hyp_ctc_600m != '' AND hyp_whisper != ''"
    ).fetchall()
    if not rows:
        print("No 3-teacher NEEDS_LLM rows ready for ROVER merge.")
        return

    _, en_to_kn = load_kanglish_maps()
    rescued = 0
    for clip_id, raw_ref, t, c, w in rows:
        cands = [
            normalize_with_kanglish(t, en_to_kn),
            normalize_with_kanglish(c, en_to_kn),
            normalize_with_kanglish(w, en_to_kn),
            normalize_with_kanglish(raw_ref, en_to_kn),
        ]
        merged_txt, ratio = rover_word_merge(cands[:3], fts_conn, unigrams)
        if merged_txt and ratio >= min_agreement:
            conn.execute(
                "UPDATE clips SET status='GOLD', gold_ref=?, llm_provider='local_rover_3t', llm_reason=?, updated_at=? WHERE clip_id=?",
                (merged_txt, f"rover_agree_{ratio:.2f}", time.time(), clip_id),
            )
            rescued += 1
    conn.commit()
    print(f"ROVER 3-teacher word merge processed {len(rows)} clips -> rescued {rescued} GOLD clips (agreement >= {min_agreement:.0%}).")


def cmd_sync_hf(out_dir: Path, repo_id: str, private: bool) -> None:
    check_resources(1.5)
    from huggingface_hub import HfApi

    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not token:
        raise SystemExit("HF_TOKEN not set in environment or .env")

    shard_dir = out_dir / "dialect_shards"
    bundle = out_dir / "mallige_dialect_shards_v2.tar.gz"
    with tarfile.open(bundle, "w:gz") as tf:
        for jf in sorted(shard_dir.glob("*.jsonl")):
            tf.add(jf, arcname=f"dialect_shards/{jf.name}")
        gold_m = out_dir / "gold_manifest_v2.jsonl"
        if gold_m.exists():
            tf.add(gold_m, arcname="gold_manifest_v2.jsonl")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(bundle),
        path_in_repo=bundle.name,
        repo_id=repo_id,
        repo_type="dataset",
    )
    print(f"Uploaded {bundle.name} ({bundle.stat().st_size / 1024:.1f} KB) -> https://huggingface.co/datasets/{repo_id}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--fts-db", type=Path, default=DEFAULT_FTS_DB)
    sub = p.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("rover-merge")
    s1.add_argument("--min-agreement", type=float, default=0.70)
    s2 = sub.add_parser("sync-hf")
    s2.add_argument("--repo-id", required=True)
    s2.add_argument("--public", action="store_true")
    args = p.parse_args()

    if args.cmd == "rover-merge":
        cmd_rover_merge(args.db, args.fts_db, args.min_agreement)
    elif args.cmd == "sync-hf":
        cmd_sync_hf(args.db.parent, args.repo_id, private=not args.public)


if __name__ == "__main__":
    main()
