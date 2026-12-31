#!/usr/bin/env python3
"""Resumable Daily Free-LLM Quota Worker (Zero Antigravity Token Burn).

Intended to run via OS scheduler (e.g. Windows Task Scheduler daily at 06:00 IST).
Processes `NEEDS_LLM` clips from `pipeline_state.db`, rotates Kannada-capable free
providers (`Vaaya Gemma-4-26B`), checkpoints every clip, logs to `.agents/WORKLOG.jsonl`,
and exits 0 cleanly when daily quota (`429`/`402`/`403`) is hit.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

from build_gold_benchmark_v2 import DEFAULT_DB, cmd_export, cmd_verify_llm, load_dotenv

ROOT = Path(__file__).resolve().parent.parent
WORKLOG = ROOT / ".agents" / "WORKLOG.jsonl"


def append_worklog(before: int, after: int) -> None:
    WORKLOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "agent": "daily_quota_worker",
        "model": "gemini-3.1-flash-lite + google/gemma-4-26b-a4b-it:free",
        "task": "verify_needs_llm",
        "files": ["ml/data/gold_bench_v2/pipeline_state.db"],
        "summary": f"GOLD clips: {before} -> {after} (+{after - before})",
    }
    with WORKLOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--max-clips", type=int, default=500)
    args = p.parse_args()

    conn = sqlite3.connect(str(args.db), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    before = conn.execute("SELECT COUNT(*) FROM clips WHERE status='GOLD'").fetchone()[0]
    cmd_verify_llm(conn, args.max_clips)
    after = conn.execute("SELECT COUNT(*) FROM clips WHERE status='GOLD'").fetchone()[0]
    cmd_export(conn, args.db.parent)
    append_worklog(before, after)
    print(f"Daily worker done: GOLD {before} -> {after} (+{after - before})")


if __name__ == "__main__":
    main()
