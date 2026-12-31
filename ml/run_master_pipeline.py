#!/usr/bin/env python3
"""One-command Zero-Credit Master Automation Pipeline for Mallige Kannada ASR.

Chains:
  1. `build_gold_benchmark_v2.py ingest-existing`
  2. `build_gold_benchmark_v2.py pull-yodas3` (multi-shard, word-aligned, speaker-disjoint)
  3. `build_gold_benchmark_v2.py run-tinyasr` (Teacher #1)
  4. `local_ctc_fts_rescue.py build-fts` (222k kn + 2k kanglish SQLite FTS5)
  5. `local_ctc_fts_rescue.py rescue-ctc` (Teacher #2: 600M CTC INT8)
  6. `local_ctc_fts_rescue.py rescue-triple` (Teacher #3: Whisper-v3-turbo INT8)
  7. `local_ctc_fts_rescue.py export-shards` + `build_gold_benchmark_v2.py export`
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
PY = sys.executable

# Enforce healthy CPU/RAM thread caps across all child ASR processes
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")


def step(cmd: list[str]) -> None:
    print(f"\n=== RUN: {' '.join(cmd)} ===", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--yodas-shards", default="0,1,2", help="Comma-separated yodas3 shards")
    p.add_argument("--yodas-limit", type=int, default=500, help="Max new yodas3 clips per run")
    p.add_argument("--split", default="train_yodas3_kn", help="Target split name for new yodas3 clips")
    p.add_argument("--ctc-batch", type=int, default=600)
    p.add_argument("--whisper-batch", type=int, default=100)
    p.add_argument("--cool-sec", type=int, default=15, help="Cooldown pause between heavy stages")
    p.add_argument("--skip-ingest", action="store_true")
    p.add_argument("--skip-pull", action="store_true")
    args = p.parse_args()

    v2 = str(ML_DIR / "build_gold_benchmark_v2.py")
    loc = str(ML_DIR / "local_ctc_fts_rescue.py")
    adv = str(ML_DIR / "advanced_rescue_upgrades.py")

    if not args.skip_ingest:
        step([PY, v2, "ingest-existing"])
    if not args.skip_pull:
        step([PY, v2, "pull-yodas3", "--shards", args.yodas_shards, "--split", args.split, "--limit", str(args.yodas_limit)])
    import time
    step([PY, v2, "run-tinyasr", "--batch-size", "1000"])
    time.sleep(args.cool_sec)
    step([PY, loc, "build-fts"])
    step([PY, loc, "rescue-ctc", "--batch-size", str(args.ctc_batch)])
    time.sleep(args.cool_sec)
    step([PY, loc, "rescue-triple", "--batch-size", str(args.whisper_batch)])
    step([PY, adv, "rover-merge", "--min-agreement", "0.70"])
    step([PY, loc, "cluster-speakers", "--batch-size", "400"])
    step([PY, loc, "export-shards"])
    step([PY, v2, "export"])
    print("\nMaster pipeline cycle complete.", flush=True)


if __name__ == "__main__":
    main()
