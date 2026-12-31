#!/usr/bin/env python3
"""Reproducible Gold Benchmark v2 builder & resumable daily multi-LLM verifier.

Replaces noisy/truncated crowd GTs with a zero-leakage, dialect-faithful Kannada
benchmark combining:
  1. Cleaned public `indicvoices`, `vaani`, and `fleurs` slices (no `--` truncations
     or < 1.2s fragments).
  2. Unseen `espnet/yodas3` (`kn`, CC-BY-4.0) conversational/noisy YouTube audio.
  3. TinyASR acoustic cross-check + resumable multi-provider free-LLM consensus
     (`gemini`, `vaaya`, `groq`, `openrouter`, `freeai`) stored in SQLite so daily
     quota exhaustion resumes cleanly on the next run.
  4. Dual-track Kannada text normalization (`eval_normalize_kn`) + 1-page HTML
     audio reviewer for any remaining disputed clips.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sqlite3
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC_MANIFEST = ROOT / "ml" / "data" / "multi_accent_bench" / "multi_accent_manifest.jsonl"
DEFAULT_OUT_DIR = ROOT / "ml" / "data" / "gold_bench_v2"
DEFAULT_DB = DEFAULT_OUT_DIR / "pipeline_state.db"
DEFAULT_TINYASR_DIR = Path(os.environ.get("TEMP", "/tmp")) / "tinyasr"

_UNITS_MAP = {
    "ಕೆ ಜಿ": "ಕೆಜಿ",
    "ಕೆ.ಜಿ": "ಕೆಜಿ",
    "kg": "ಕೆಜಿ",
}
_NUM_MAP = {
    "0": "ಸೊನ್ನೆ", "1": "ಒಂದು", "2": "ಎರಡು", "3": "ಮೂರು", "4": "ನಾಲ್ಕು",
    "5": "ಐದು", "6": "ಆರು", "7": "ಏಳು", "8": "ಎಂಟು", "9": "ಒಂಬತ್ತು",
    "10": "ಹತ್ತು", "20": "ಇಪ್ಪತ್ತು", "30": "ಮೂವತ್ತು", "35": "ಮೂವತ್ತೈದು",
    "40": "ನಲವತ್ತು", "50": "ಐವತ್ತು", "60": "ಅರವತ್ತು", "70": "ಎಪ್ಪತ್ತು",
    "80": "ಎಂಬತ್ತು", "90": "ತೊಂಬತ್ತು", "100": "ನೂರು",
}

PROMPT_SYS = (
    "You are a Kannada ASR & dialect transcript auditor. Preserve authentic regional "
    "Kannada dialect words (e.g. ಉಳ್ಳಾಗಡ್ಡೆ, ಐತಿ, ಅಲ್ರೀ, ಹೆಂಗಸ್ರು, ಬ್ಯಾರೆ). Never replace "
    "dialect forms with Mysuru/Bengaluru standard Kannada. Fix ONLY clear crowd-worker "
    "typos, broken word spacing, false starts, or '--' truncations using the acoustic "
    "hypothesis (`hyp_tinyasr`) as a clue. If the clip is hopelessly truncated or "
    "mismatched, mark action='DROP'. Return ONLY valid JSON: "
    '{"action":"KEEP_DIALECT|REPAIR|DROP","gold_ref":"...","reason":"short"}'
)


def load_dotenv(env_path: Path = ROOT / ".env") -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_DANGLING_START_RE = re.compile(r"^[\u0CBE-\u0CCD]")
_NEWS_MARKERS = ("ಬ್ರೇಕಿಂಗ್ ನ್ಯೂಸ್", "ನಮಸ್ಕಾರ ವೀಕ್ಷಕರೇ", "ಪ್ರಮುಖ ಸುದ್ದಿಗಳು", "ನೇರ ಪ್ರಸಾರ", "ಪಬ್ಲಿಕ್ ಟಿವಿ", "ಟಿವಿ9")
_SPELLING_MAP: dict[str, str] = {}
_SPELLING_FILE = ROOT / "ml" / "data" / "spelling_normalizer.json"
if _SPELLING_FILE.exists():
    try:
        _SPELLING_MAP = json.loads(_SPELLING_FILE.read_text(encoding="utf-8")).get("mappings", {})
    except Exception:
        _SPELLING_MAP = {}


def eval_normalize_kn(text: str) -> str:
    """Normalize Kannada text for fair spoken-form WER/CER comparison."""
    s = (text or "").replace("\u200c", "").replace("\u200d", "").replace(">>", " ").strip()
    for bad_sp, good_sp in _SPELLING_MAP.items():
        if bad_sp in s:
            s = s.replace(bad_sp, good_sp)
    # Strip punctuation except '.' or ':' between digits (e.g. 12.8, 8:30)
    s = re.sub(r"(?<!\d)[.,?!:;\"'()\[\]—\-]+|[.,?!:;\"'()\[\]—\-]+(?!\d)", " ", s)
    for k, v in _UNITS_MAP.items():
        s = re.sub(rf"(?<!\S){re.escape(k)}(?!\S)", v, s, flags=re.IGNORECASE)
    tokens = [_NUM_MAP.get(tok, tok) for tok in s.split()]
    return re.sub(r"\s+", " ", " ".join(tokens)).strip()


def is_corrupt_text(text: str) -> bool:
    s = (text or "").strip()
    return len(s) < 5 or "--" in s or "—" in s or bool(_DANGLING_START_RE.match(s))


_DIALECT_TOKEN_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Uttara_Karnataka", ("ಐತಿ", "ಅಯ್ತಿ", "ಐತ್ರಿ", "ಅದಾವೆ", "ಅದವು", "ಬ್ಯಾರೆ", "ಉಳ್ಳಾಗಡ್ಡೆ", "ಮನ್ಯಾಗ", "ಹೌದಲ್ರಿ", "ಅಲ್ರಿ", "ನೋಡಕ್", "ಮಾಡ್ಯಾರ", "ಹಾಕ್ಯಾರ", "ಕುಂತೀವಿ", "ನೋಡ್ರಿ", "ಚಲೋ", "ಒಳಗ", "ಮತ್ತ", "ಮಸ್ತ್", "ಬೆಳಗಾಂ")),
    ("Kalyana_Karnataka", ("ಅಂತಂದೇಳಿ", "ನೋಡೋದಾದ್ರೆ", "ಅನ್ಸತ್ತೆ", "ಮಾಡ್ದೆ", "ರೈತ್ರ", "ಹೌದಿಲ್ಲ", "ಇಲ್ಲರಿ", "ಇಲ್ರಿ", "ಬರ್ರಿ", "ಹೋಗ್ರಿ", "ಏನ್ರಿ", "ಮಾಡ್ರಿ", "ಆಗೇತಿ", "ಹತ್ತೇತಿ", "ಬಂದಿವಿ", "ಹೋಗಿವಿ", "ಹೊಂಟೀನಿ")),
    ("Karavali_Malnad", ("ಮಾರಾಯ್ರೆ", "ಮಾರಾಯ", "ಎಂತದು", "ಎಂತಾ", "ಬಪ್ಪ", "ಹೋಪ", "ಉಂಟಲ್ಲ", "ಹೇಳುದಂದ್ರೆ", "ತೆಗೆಯಬೌದು", "ನೋಡಬೌದು", "ಬಳಸ್ತೇವೆ", "ತಂಬುಳಿ", "ಹೋಗ್ತೇನೆ", "ಎಂತಕೆ", "ಅನ್ಕೊತಿನಿ", "ಅದರಾಗೆ")),
    ("Old_Mysuru", ("ಕಣ್ರಿ", "ಕಣ್ರೀ", "ಕಣೋ", "ಅಯ್ತದೆ", "ಬತ್ತೀನಿ", "ತಗೊಂಡಿದ್ದೆ", "ಅವ್ಳು", "ನಮ್ಮಕ್ಕ", "ಮಾಡೋಲ್ಲ", "ಅಂದ್ಬಿಟ್ಟು", "ಸಖತ್ತು", "ಮೈಸೂರಲ್ಲಿ", "ಕನ್ನಡನ")),
    ("Urban_Kanglish", ("ಆಫೀಸ್", "ಮೀಟಿಂಗ್", "ಲಾಗಿನ್", "ಅಪ್ಲೋಡ್", "ಸಬ್ಸ್ಕ್ರೈಬ್", "ಪ್ರಾಬ್ಲಮ್", "ಪ್ರಾಜೆಕ್ಟ್", "ಲ್ಯಾಪ್‌ಟಾಪ್", "ಮೆಟ್ರೋ", "ಟ್ರಾಫಿಕ್", "ಬೆಂಗಳೂರಲ್ಲಿ", "ಬೆಂಗಳೂರಿನಲ್ಲಿ", "ಮಾರ್ನಿಂಗ್", "ಗ್ರೀನರಿ", "ಚಾನೆಲ್")),
]
_INGEST_LATIN_IGNORE = {"utc", "gmt", "ist", "usb", "cpu", "gpu", "led", "lcd", "atm", "upi", "gst", "emi", "km", "cm", "kg", "ml", "tv", "ok", "no"}


def classify_dialect_tag(text: str) -> str:
    """Assign a dialect-class shard tag using exact token rules (zero substring false positives)."""
    toks = re.findall(r"[\u0C80-\u0CFF]+|[A-Za-z0-9]+", text or "")
    tok_set = set(toks)
    for region, markers in _DIALECT_TOKEN_RULES[:4]:
        if any(m in tok_set for m in markers):
            return region
    latin_w = [t for t in toks if re.match(r"^[A-Za-z]{3,}$", t) and t.lower() not in _INGEST_LATIN_IGNORE]
    if len(latin_w) >= 2 or sum(1 for m in _DIALECT_TOKEN_RULES[4][1] if m in tok_set) >= 2:
        return "Urban_Kanglish"
    return "Pan-Karnataka-YT"


def char_error_rate(ref: str, hyp: str) -> float:
    a, b = list(ref.replace(" ", "")), list(hyp.replace(" ", ""))
    if not a:
        return 0.0 if not b else 1.0
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        ndp = [i]
        for j, cb in enumerate(b, 1):
            ndp.append(min(dp[j] + 1, ndp[j - 1] + 1, dp[j - 1] + (0 if ca == cb else 1)))
        dp = ndp
    return dp[-1] / len(a)


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS clips (
            clip_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            split TEXT NOT NULL,
            district TEXT NOT NULL,
            duration_sec REAL NOT NULL,
            wav_path TEXT NOT NULL,
            raw_ref TEXT NOT NULL,
            norm_ref TEXT NOT NULL,
            hyp_tinyasr TEXT DEFAULT '',
            tinyasr_cer REAL DEFAULT -1.0,
            status TEXT NOT NULL DEFAULT 'PENDING',
            llm_provider TEXT DEFAULT '',
            llm_reason TEXT DEFAULT '',
            gold_ref TEXT DEFAULT '',
            updated_at REAL DEFAULT 0.0
        )
        """
    )
    conn.commit()
    return conn


def cmd_ingest_existing(conn: sqlite3.Connection, manifest: Path) -> None:
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    kept = dropped = 0
    for idx, r in enumerate(rows):
        ref = (r.get("ref") or "").strip()
        dur = float(r.get("duration_sec") or 0.0)
        wav_rel = r.get("wav_path", "")
        wav_abs = ROOT / wav_rel
        clip_id = f"v1_{idx:04d}_{r.get('source', 'unk')}"
        bad_dur = dur < 1.2 or dur > 15.0 or not wav_abs.exists()
        status = "DROPPED_PREFILTER" if (bad_dur or is_corrupt_text(ref)) else "PENDING"
        reason = "truncation_or_duration_filter" if status == "DROPPED_PREFILTER" else ""
        if status == "PENDING":
            kept += 1
        else:
            dropped += 1
        conn.execute(
            """
            INSERT OR IGNORE INTO clips
            (clip_id, source, split, district, duration_sec, wav_path, raw_ref, norm_ref, status, llm_reason, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clip_id,
                r.get("source", "unknown"),
                r.get("split", "unknown"),
                r.get("district", "unknown"),
                dur,
                str(wav_abs),
                ref,
                eval_normalize_kn(ref),
                status,
                reason,
                time.time(),
            ),
        )
    conn.commit()
    print(f"Ingested {len(rows)} rows -> PENDING={kept}, DROPPED_PREFILTER={dropped}")


def cmd_ingest_v3_balanced(conn: sqlite3.Connection, out_dir: Path, shard_start: int, shard_end: int) -> None:
    """Ingest pruned v3_master_balanced/*.parquet shards into pipeline_state.db (split='train_v3_balanced')."""
    import polars as pl

    import hashlib

    bdir = ROOT / "ml" / "data" / "v3_master_balanced"
    wav_dir = out_dir / "wavs" / "v3_balanced"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Explicit bench-vs-train leakage guard (audio MD5 + normalized text)
    bench_md5s: set[str] = set()
    bench_texts: set[str] = set()
    for wp, nref in conn.execute("SELECT wav_path, norm_ref FROM clips WHERE split NOT LIKE 'train_%'").fetchall():
        if nref and len(nref) >= 10:
            bench_texts.add(nref)
        if wp and Path(wp).exists():
            bench_md5s.add(hashlib.md5(Path(wp).read_bytes()).hexdigest())

    kept = dropped = leaked = 0
    for sid in range(shard_start, shard_end + 1):
        pq = bdir / f"v3_balanced_{sid:04d}.parquet"
        if not pq.exists():
            continue
        df = pl.read_parquet(pq)
        for row in df.iter_rows(named=True):
            txt = (row.get("text") or "").strip()
            dur = float(row.get("duration_sec") or 0.0)
            md5 = (row.get("audio_md5") or "").strip()
            src = (row.get("source") or "v3_balanced").strip()
            dist = (row.get("district") or row.get("region_label") or "").strip()
            if not dist or dist == "unknown":
                dist = "Standard / Formal" if src in ("fleurs", "shrutilipi", "openslr79") else "unknown"
            wav_bytes = row.get("wav_bytes")
            if not md5 or not wav_bytes:
                continue
            actual_md5 = hashlib.md5(wav_bytes).hexdigest()
            norm_txt = eval_normalize_kn(txt)
            if md5 in bench_md5s or actual_md5 in bench_md5s or (len(norm_txt) >= 10 and norm_txt in bench_texts):
                leaked += 1
                continue
            clip_id = f"v3b_{md5[:16]}"
            bad_dur = dur < 1.2 or dur > 15.0
            if bad_dur or is_corrupt_text(txt):
                dropped += 1
                continue
            wav_path = wav_dir / f"{clip_id}.wav"
            if not wav_path.exists():
                wav_path.write_bytes(wav_bytes)
            conn.execute(
                """
                INSERT OR IGNORE INTO clips
                (clip_id, source, split, district, duration_sec, wav_path, raw_ref, norm_ref, status, updated_at)
                VALUES (?, ?, 'train_v3_balanced', ?, ?, ?, ?, ?, 'PENDING', ?)
                """,
                (clip_id, src, dist, dur, str(wav_path), txt, norm_txt, time.time()),
            )
            kept += 1
        conn.commit()
        print(f"Shard {sid:04d}: cumulative kept={kept}, skipped_bad={dropped}, blocked_leak={leaked}", flush=True)


def cmd_pull_yodas3(conn: sqlite3.Connection, out_dir: Path, limit: int, shards: str = "0", split_name: str = "unseen_yodas3_kn") -> None:
    import shutil
    import tarfile
    import tempfile

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found on PATH")

    wav_dir = out_dir / "wavs" / "yodas3"
    wav_dir.mkdir(parents=True, exist_ok=True)
    shard_ids = [int(s.strip()) for s in shards.split(",") if s.strip()]

    # Track existing video stems so train & benchmark splits never share a speaker/video
    existing_stems = {
        r[0].split("_")[2]
        for r in conn.execute("SELECT clip_id FROM clips WHERE source='yodas3'").fetchall()
        if len(r[0].split("_")) >= 4
    }

    added = 0
    for shard_id in shard_ids:
        if added >= limit:
            break
        url = f"https://huggingface.co/datasets/espnet/yodas3/resolve/main/data/kn/audio/{shard_id:04d}.tar"
        req = urllib.request.Request(url)
        meta_by_id: dict[str, dict[str, Any]] = {}
        with tempfile.TemporaryDirectory() as tmpdir, urllib.request.urlopen(req, timeout=120) as resp:
            with tarfile.open(fileobj=resp, mode="r|") as tf:
                for member in tf:
                    if added >= limit:
                        break
                    if member.name.endswith(".json"):
                        stem = Path(member.name).stem
                        meta_by_id[stem] = json.loads(tf.extractfile(member).read().decode("utf-8"))
                    elif member.name.endswith((".webm", ".opus", ".m4a", ".mp3", ".wav")):
                        stem = Path(member.name).stem
                        meta = meta_by_id.pop(stem, None)
                        if not meta or stem[:12] in existing_stems:
                            continue
                        segs = meta.get("transcript") or []
                        chosen = []
                        prev_end = -1
                        for seg_idx, seg in enumerate(segs):
                            st_base = int(seg.get("start") or 0)
                            txt = (seg.get("text") or "").replace(">>", " ").strip()
                            words = seg.get("words") or []
                            if words:
                                st = max(0, st_base + int(words[0].get("t") or 0) - 100)
                                end = st_base + int(words[-1].get("t") or 0) + 550
                                if seg_idx + 1 < len(segs):
                                    nxt_st = int(segs[seg_idx + 1].get("start") or end)
                                    if nxt_st > st + 1500:
                                        end = min(end, nxt_st + 150)
                                dur_ms = end - st
                            else:
                                st = st_base
                                dur_ms = int(seg.get("duration") or 0)
                            if st < prev_end or dur_ms < 1800 or dur_ms > 12000:
                                continue
                            if is_corrupt_text(txt) or len(txt) < 8 or not re.search(r"[\u0C80-\u0CFF]", txt):
                                continue
                            is_news = any(m in txt for m in _NEWS_MARKERS)
                            chosen.append((st / 1000.0, dur_ms / 1000.0, txt))
                            prev_end = st + dur_ms + 150
                            cap = 2 if is_news else 8  # throttle TV news-anchor videos
                            if len(chosen) >= cap:
                                break
                        if not chosen:
                            continue
                        src_file = Path(tmpdir) / Path(member.name).name
                        src_file.write_bytes(tf.extractfile(member).read())
                        for seg_i, (st_s, dur_s, txt) in enumerate(chosen):
                            if added >= limit:
                                break
                            clip_id = f"yodas3_kn_{stem[:12]}_{seg_i:02d}"
                            wav_path = wav_dir / f"{clip_id}.wav"
                            r = subprocess.run(
                                [ffmpeg, "-y", "-loglevel", "error", "-ss", f"{st_s:.3f}", "-t", f"{dur_s:.3f}",
                                 "-i", str(src_file), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
                                capture_output=True,
                            )
                            if r.returncode != 0 or not wav_path.exists():
                                continue
                            dialect_tag = classify_dialect_tag(txt)
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO clips
                                (clip_id, source, split, district, duration_sec, wav_path, raw_ref, norm_ref, status, updated_at)
                                VALUES (?, 'yodas3', ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                                """,
                                (clip_id, split_name, dialect_tag, dur_s, str(wav_path), txt, eval_normalize_kn(txt), time.time()),
                            )
                            added += 1
                        existing_stems.add(stem[:12])
                        conn.commit()
    print(f"Pulled {added} espnet/yodas3 (kn, CC-BY-4.0) clips from shards [{shards}] into split '{split_name}'.")


def cmd_run_tinyasr(conn: sqlite3.Connection, tinyasr_dir: Path, batch_size: int) -> None:
    bench_exe = tinyasr_dir / "target" / "release" / "examples" / "bench.exe"
    tzf = tinyasr_dir / "ta-te-kn-ml.tzf"
    vad = tinyasr_dir / "silero_vad.onnx"
    if not (bench_exe.exists() and tzf.exists() and vad.exists()):
        raise SystemExit(f"TinyASR binary/models missing in {tinyasr_dir}")

    rows = conn.execute(
        "SELECT clip_id, wav_path, norm_ref FROM clips WHERE status='PENDING' AND hyp_tinyasr='' LIMIT ?",
        (batch_size,),
    ).fetchall()
    if not rows:
        print("No PENDING clips need TinyASR cross-check.")
        return

    for i in range(0, len(rows), 250):
        chunk = rows[i : i + 250]
        cmd = [str(bench_exe), str(tzf), str(vad)] + [r[1] for r in chunk]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise SystemExit(f"bench.exe failed: {proc.stderr[-400:]}")
        preds = {}
        for line in proc.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                preds[parts[0]] = parts[2].strip()
        for clip_id, wav_path, norm_ref in chunk:
            hyp = preds.get(wav_path, "")
            hyp_norm = eval_normalize_kn(hyp)
            cer = char_error_rate(norm_ref, hyp_norm)
            new_status = "GOLD" if (hyp_norm and cer <= 0.08) else "NEEDS_LLM"
            gold_ref = norm_ref if new_status == "GOLD" else ""
            reason = f"auto_tinyasr_cer_{cer:.3f}" if new_status == "GOLD" else f"discrepancy_cer_{cer:.3f}"
            conn.execute(
                """
                UPDATE clips SET hyp_tinyasr=?, tinyasr_cer=?, status=?, gold_ref=?, llm_reason=?, updated_at=?
                WHERE clip_id=?
                """,
                (hyp, cer, new_status, gold_ref, reason, time.time(), clip_id),
            )
        conn.commit()
    print(f"Processed {len(rows)} clips with TinyASR.")


def _log_quota(provider: str, model: str, status: int, ok: bool, p_tok: int = 0, c_tok: int = 0, note: str = "") -> None:
    try:
        from ai_provider_registry import record_quota_event
        record_quota_event(provider, model, status, ok, p_tok, c_tok, note=note)
    except Exception:
        pass


def _call_openai_compat(url: str, key: str, model: str, user_msg: str) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": PROMPT_SYS},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.1,
            "max_tokens": 512,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        us = data.get("usage") or {}
        _log_quota("vaaya", model, 200, True, us.get("prompt_tokens", 0), us.get("completion_tokens", 0))
    except urllib.error.HTTPError as e:
        _log_quota("vaaya", model, e.code, False, note=str(e))
        raise
    txt = data["choices"][0]["message"]["content"].strip()
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    return json.loads(m.group(0) if m else txt)


def _call_gemini(key: str, model: str, user_msg: str) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": f"{PROMPT_SYS}\n\n{user_msg}"}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 512},
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        um = data.get("usageMetadata") or {}
        _log_quota("gemini", model, 200, True, um.get("promptTokenCount", 0), um.get("candidatesTokenCount", 0))
    except urllib.error.HTTPError as e:
        _log_quota("gemini", model, e.code, False, note=str(e))
        raise
    txt = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    return json.loads(m.group(0) if m else txt)


def cmd_verify_llm(conn: sqlite3.Connection, max_clips: int) -> None:
    # Restrict Kannada dialect auditing to Kannada-capable models only (per AGENTS.md).
    # Avoid Groq / OpenRouter generic free routers for Kannada text judgment.
    providers: list[tuple[str, Any]] = []
    if os.getenv("GEMINI_API_KEY"):
        providers.append(("gemini_flash_lite", lambda m: _call_gemini(os.environ["GEMINI_API_KEY"], "gemini-3.1-flash-lite", m)))
    if os.getenv("VAAYA_API_KEY"):
        providers.append(("vaaya_gemma", lambda m: _call_openai_compat("https://vaaya.ai/api/llm/v1/chat/completions", os.environ["VAAYA_API_KEY"], "google/gemma-4-26b-a4b-it:free", m)))

    if not providers:
        raise SystemExit("No Kannada-capable free LLM keys found (GEMINI_API_KEY / VAAYA_API_KEY)")

    cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
    sel_ctc = "hyp_ctc_600m" if "hyp_ctc_600m" in cols else "''"
    sel_wh = "hyp_whisper" if "hyp_whisper" in cols else "''"
    sel_mms = "hyp_mms" if "hyp_mms" in cols else "''"
    ctc_guard = "AND COALESCE(hyp_ctc_600m, '') != ''" if "hyp_ctc_600m" in cols else ""
    rows = conn.execute(
        f"""
        SELECT clip_id, source, district, raw_ref, hyp_tinyasr, {sel_ctc}, {sel_wh}, {sel_mms}
        FROM clips
        WHERE status='NEEDS_LLM' {ctc_guard}
        ORDER BY
            CASE WHEN split NOT LIKE 'train_%' THEN 0
                 WHEN district NOT IN ('', 'unknown', 'Standard / Formal') THEN 1
                 ELSE 2 END,
            tinyasr_cer DESC
        LIMIT ?
        """,
        (max_clips,),
    ).fetchall()
    if not rows:
        print("No NEEDS_LLM clips remaining.")
        return

    exhausted: set[str] = set()
    p_idx = 0
    done = 0
    for clip_id, source, district, raw_ref, hyp, hyp_ctc, hyp_wh, hyp_mms in rows:
        if len(exhausted) == len(providers):
            print(f"All providers hit quota after {done} clips; checkpoint saved for tomorrow's run.")
            break
        user_msg = json.dumps(
            {
                "clip_id": clip_id, "source": source, "district": district,
                "raw_ref": raw_ref, "hyp_tinyasr": hyp,
                "hyp_ctc_600m": hyp_ctc, "hyp_whisper": hyp_wh, "hyp_mms": hyp_mms,
            },
            ensure_ascii=False,
        )
        for _ in range(len(providers)):
            pname, fn = providers[p_idx % len(providers)]
            p_idx += 1
            if pname in exhausted:
                continue
            try:
                res = fn(user_msg)
                act = res.get("action", "DISPUTED")
                if act in ("KEEP_DIALECT", "REPAIR"):
                    gold = eval_normalize_kn(res.get("gold_ref") or raw_ref)
                    status = "DROPPED_LLM" if is_corrupt_text(gold) else "GOLD"
                    if status == "DROPPED_LLM":
                        gold = ""
                elif act == "DROP":
                    gold = ""
                    status = "DROPPED_LLM"
                else:
                    gold = ""
                    status = "DISPUTED"
                conn.execute(
                    "UPDATE clips SET status=?, gold_ref=?, llm_provider=?, llm_reason=?, updated_at=? WHERE clip_id=?",
                    (status, gold, pname, str(res.get("reason", ""))[:200], time.time(), clip_id),
                )
                conn.commit()
                done += 1
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 402, 403):
                    exhausted.add(pname)
                else:
                    conn.execute("UPDATE clips SET status='DISPUTED', llm_reason=? WHERE clip_id=?", (f"http_{e.code}", clip_id))
                    conn.commit()
                    break
            except Exception as e:
                conn.execute("UPDATE clips SET status='DISPUTED', llm_reason=? WHERE clip_id=?", (str(e)[:120], clip_id))
                conn.commit()
                break
    print(f"LLM verified {done} clips.")


def cmd_export(conn: sqlite3.Connection, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = conn.execute("SELECT status, COUNT(*) FROM clips GROUP BY status").fetchall()
    print("Pipeline state counts:", dict(counts))

    gold_rows = [
        r for r in conn.execute(
            "SELECT clip_id, source, split, district, duration_sec, wav_path, gold_ref, raw_ref FROM clips WHERE status='GOLD' ORDER BY clip_id"
        ).fetchall()
        if not is_corrupt_text(r[6])
    ]
    manifest_out = out_dir / "gold_manifest_v2.jsonl"
    with manifest_out.open("w", encoding="utf-8") as f:
        for cid, src, sp, dist, dur, wp, gref, rref in gold_rows:
            f.write(json.dumps({
                "clip_id": cid, "source": src, "split": sp, "district": dist,
                "duration_sec": dur, "wav_path": wp, "ref": gref, "raw_ref": rref,
            }, ensure_ascii=False) + "\n")

    disp = conn.execute(
        "SELECT clip_id, source, district, duration_sec, wav_path, raw_ref, hyp_tinyasr, llm_reason FROM clips WHERE status IN ('DISPUTED','NEEDS_LLM') LIMIT 150"
    ).fetchall()
    html_out = out_dir / "review_disputed.html"
    cards = []
    for cid, src, dist, dur, wp, rref, hyp, rsn in disp:
        cards.append(
            f"<div style='border:1px solid #ccc;padding:10px;margin:8px 0;border-radius:6px'>"
            f"<b>{html.escape(cid)}</b> | {html.escape(src)} | {html.escape(dist)} | {dur:.1f}s<br>"
            f"<audio controls src='file:///{html.escape(wp.replace(chr(92), '/'))}'></audio><br>"
            f"<b>Raw GT:</b> {html.escape(rref)}<br>"
            f"<b>TinyASR:</b> {html.escape(hyp)}<br>"
            f"<small>{html.escape(rsn)}</small></div>"
        )
    html_out.write_text(
        f"<!doctype html><html><meta charset='utf-8'><body><h2>Gold Benchmark v2 Disputed Clips ({len(disp)})</h2>{''.join(cards)}</body></html>",
        encoding="utf-8",
    )
    print(f"Exported {len(gold_rows)} GOLD clips -> {manifest_out} and {len(disp)} disputed -> {html_out}")


def cmd_ingest_openslr79(conn: sqlite3.Connection, manifest: Path, limit: int) -> None:
    """Ingest clean CC-BY-SA OpenSLR-79 Kannada read speech from the sibling workspace (leakage-guarded)."""
    import hashlib

    if not manifest.exists():
        raise SystemExit(f"OpenSLR-79 manifest not found: {manifest}")
    bench_md5s = {
        hashlib.md5(Path(wp).read_bytes()).hexdigest()
        for (wp,) in conn.execute("SELECT wav_path FROM clips WHERE split NOT LIKE 'train_%'").fetchall()
        if wp and Path(wp).exists()
    }
    added = skipped = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if added >= limit:
            break
        if not line.strip():
            continue
        r = json.loads(line)
        wav = Path(r.get("audio_filepath") or r.get("wav_path") or "")
        txt = (r.get("text") or r.get("ref") or "").strip()
        dur = float(r.get("duration") or r.get("duration_sec") or 0.0)
        if not wav.exists() or dur < 1.2 or dur > 15.0 or is_corrupt_text(txt):
            skipped += 1
            continue
        md5 = hashlib.md5(wav.read_bytes()).hexdigest()
        if md5 in bench_md5s:
            skipped += 1
            continue
        cid = f"oslr79_{md5[:16]}"
        conn.execute(
            """
            INSERT OR IGNORE INTO clips
            (clip_id, source, split, district, duration_sec, wav_path, raw_ref, norm_ref, status, updated_at)
            VALUES (?, 'openslr79', 'train_openslr79', 'Standard / Formal', ?, ?, ?, ?, 'PENDING', ?)
            """,
            (cid, dur, str(wav), txt, eval_normalize_kn(txt), time.time()),
        )
        added += 1
        if added % 100 == 0:
            conn.commit()
    conn.commit()
    print(f"Ingested {added} OpenSLR-79 clips (skipped={skipped}).")


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("ingest-existing")
    s1.add_argument("--manifest", type=Path, default=DEFAULT_SRC_MANIFEST)
    s1b = sub.add_parser("ingest-v3-balanced")
    s1b.add_argument("--shard-start", type=int, default=0)
    s1b.add_argument("--shard-end", type=int, default=1)
    s1c = sub.add_parser("ingest-openslr79")
    s1c.add_argument("--manifest", type=Path, default=ROOT.parent / "mallige tts & asr" / "manifests" / "openslr79_manifest.jsonl")
    s1c.add_argument("--limit", type=int, default=500)
    s2 = sub.add_parser("pull-yodas3")
    s2.add_argument("--limit", type=int, default=200)
    s2.add_argument("--shards", type=str, default="0")
    s2.add_argument("--split", type=str, default="unseen_yodas3_kn")
    s3 = sub.add_parser("run-tinyasr")
    s3.add_argument("--tinyasr-dir", type=Path, default=DEFAULT_TINYASR_DIR)
    s3.add_argument("--batch-size", type=int, default=200)
    s4 = sub.add_parser("verify-llm")
    s4.add_argument("--max-clips", type=int, default=100)
    sub.add_parser("export")
    args = p.parse_args()

    conn = init_db(args.db)
    if args.cmd == "ingest-existing":
        cmd_ingest_existing(conn, args.manifest)
    elif args.cmd == "ingest-v3-balanced":
        cmd_ingest_v3_balanced(conn, args.out_dir, args.shard_start, args.shard_end)
    elif args.cmd == "ingest-openslr79":
        cmd_ingest_openslr79(conn, args.manifest, args.limit)
    elif args.cmd == "pull-yodas3":
        cmd_pull_yodas3(conn, args.out_dir, args.limit, args.shards, args.split)
    elif args.cmd == "run-tinyasr":
        cmd_run_tinyasr(conn, args.tinyasr_dir, args.batch_size)
    elif args.cmd == "verify-llm":
        cmd_verify_llm(conn, args.max_clips)
    elif args.cmd == "export":
        cmd_export(conn, args.out_dir)


if __name__ == "__main__":
    main()
