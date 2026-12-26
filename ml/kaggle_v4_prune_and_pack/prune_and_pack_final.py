"""Mallige v4 Final Prune, Balance & Pack Pipeline (CPU-Only, 0 GPU Hours).

Reads all 88 audited shards (`audit_v4/audit_v4_*.parquet`) + `audit_v4/ai_repairs.jsonl`
from `nithyanandagowda/mathadu-mallige-kannada-shards-v2` via HF_TOKEN_II:
  1. Merges repaired Kannada-script transcripts (`ai_repairs.jsonl`).
  2. Deduplicates by `audio_md5` and caps over-repeated boilerplate sentences.
  3. Enforces 0 leakage against `multi_accent_manifest.jsonl` (827 held-out clips).
  4. Downsamples `Standard / Formal` to 22% while PROTECTING all regional dialects,
     computing exact balanced sampling weights across all 8 classes.
  5. Writes clean Zstd Parquet shards to `final_dataset_v4/` on HF via HF_TOKEN_II
     + `final_dataset_v4/manifest_report.json` (never overwrites v2_combined_* or audit_v4/*).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

REPO_ID = "nithyanandagowda/mathadu-mallige-kannada-shards-v2"
AUDIT_PREFIX = "audit_v4"
OUT_PREFIX = "final_dataset_v4"
REPAIRS_FILE = "audit_v4/ai_repairs.jsonl"
SHARD_SIZE = 1000
MAX_TEXT_REPEATS = 5  # cap over-repeated boilerplate sentences (protects unique dialect lines)
WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/pack_v4")
TMP_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SHARE = {
    "Standard / Formal": 0.22,
    "Kittur Karnataka": 0.20,
    "Kalyana Karnataka": 0.20,
    "Old Mysuru": 0.10,
    "Malnad & Central": 0.10,
    "Kanglish / Urban": 0.08,
    "Karavali / Coastal": 0.06,
    "Bengaluru & East": 0.04,
}

DISTRICT_TO_CLASS = {
    "belgaum": "Kittur Karnataka", "belagavi": "Kittur Karnataka",
    "dharwad": "Kittur Karnataka", "hubballi": "Kittur Karnataka",
    "gadag": "Kittur Karnataka", "haveri": "Kittur Karnataka",
    "vijayapura": "Kittur Karnataka", "bijapur": "Kittur Karnataka",
    "bagalkot": "Kittur Karnataka", "uttara kannada": "Karavali / Coastal",
    "dakshina kannada": "Karavali / Coastal", "udupi": "Karavali / Coastal",
    "mangalore": "Karavali / Coastal", "karavali": "Karavali / Coastal",
    "kalaburagi": "Kalyana Karnataka", "gulbarga": "Kalyana Karnataka",
    "bidar": "Kalyana Karnataka", "raichur": "Kalyana Karnataka",
    "koppal": "Kalyana Karnataka", "yadgir": "Kalyana Karnataka",
    "ballari": "Kalyana Karnataka", "bellary": "Kalyana Karnataka",
    "vijayanagara": "Kalyana Karnataka",
    "mysuru": "Old Mysuru", "mysore": "Old Mysuru",
    "mandya": "Old Mysuru", "hassan": "Old Mysuru",
    "chamarajanagar": "Old Mysuru", "kodagu": "Old Mysuru",
    "ramanagara": "Old Mysuru", "tumakuru": "Old Mysuru",
    "shivamogga": "Malnad & Central", "shimoga": "Malnad & Central",
    "chikkamagaluru": "Malnad & Central", "chitradurga": "Malnad & Central",
    "davanagere": "Malnad & Central",
    "bengaluru": "Bengaluru & East", "bangalore": "Bengaluru & East",
    "kolar": "Bengaluru & East", "chikkaballapur": "Bengaluru & East",
    "kanglish": "Kanglish / Urban", "urban": "Kanglish / Urban",
}


def get_secret(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient
        return (UserSecretsClient().get_secret(name) or "").strip()
    except Exception:
        return ""


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "").casefold()
    s = re.sub(r"[^\w\u0c80-\u0cff\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def map_region(district: str, source: str, text: str) -> str:
    d = (district or "").strip().lower()
    src = (source or "").strip().lower()
    if "kanglish" in src or "kanglish" in d:
        return "Kanglish / Urban"
    for k, v in DISTRICT_TO_CLASS.items():
        if k in d:
            return v
    if any(x in src for x in ("fleurs", "news", "wiki", "formal", "standard", "openslr")):
        return "Standard / Formal"
    return "Standard / Formal"


def main() -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    hf_rw = get_secret("HF_TOKEN_II")
    if not hf_rw:
        raise RuntimeError("Missing HF_TOKEN_II Kaggle Secret.")

    api = HfApi(token=hf_rw)
    files = api.list_repo_files(REPO_ID, repo_type="dataset")
    shards = sorted(f for f in files if re.fullmatch(rf"{AUDIT_PREFIX}/audit_v4_\d+\.parquet", f))
    if not shards:
        raise RuntimeError("No audit_v4 shards found on HF.")

    # Load 827-clip eval leak guard
    ev_p = hf_hub_download(repo_id=REPO_ID, filename="multi_accent_manifest.jsonl", repo_type="dataset", token=hf_rw)
    eval_refs = {norm_text(json.loads(l).get("ref", "")) for l in Path(ev_p).read_text(encoding="utf-8").splitlines() if l.strip()}

    # Load AI repairs if present
    repairs: dict[tuple[str, int], dict] = {}
    if REPAIRS_FILE in files:
        rp = hf_hub_download(repo_id=REPO_ID, filename=REPAIRS_FILE, repo_type="dataset", token=hf_rw)
        for line in Path(rp).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            repairs[(r["shard"], int(r["row"]))] = r
        print(f"[pack] Loaded {len(repairs)} repair records from {REPAIRS_FILE}", flush=True)

    seen_md5: set[str] = set()
    text_counts: Counter = Counter()
    class_counts: Counter = Counter()
    class_hours: Counter = Counter()
    stats: Counter = Counter()

    buffer: list[dict] = []
    out_shard_idx = 0

    def flush_buffer() -> None:
        nonlocal buffer, out_shard_idx
        if not buffer:
            return
        name = f"final_v4_{out_shard_idx:04d}.parquet"
        lp = TMP_DIR / name
        pq.write_table(pa.Table.from_pylist(buffer), lp, compression="zstd")
        api.upload_file(path_or_fileobj=str(lp), path_in_repo=f"{OUT_PREFIX}/{name}", repo_id=REPO_ID, repo_type="dataset")
        lp.unlink(missing_ok=True)
        print(f"[pack] Uploaded {OUT_PREFIX}/{name} ({len(buffer)} rows)", flush=True)
        out_shard_idx += 1
        buffer = []

    for s_idx, sh in enumerate(shards, 1):
        p = hf_hub_download(repo_id=REPO_ID, filename=sh, repo_type="dataset", token=hf_rw, local_dir=str(TMP_DIR))
        rows = pq.read_table(p).to_pylist()
        Path(p).unlink(missing_ok=True)

        for r_idx, r in enumerate(rows):
            rep = repairs.get((sh, r_idx))
            if rep and rep.get("drop"):
                stats["dropped_ai"] += 1
                continue
            text = (rep.get("text") if rep else None) or r.get("rnnt_text") or r.get("orig_text") or ""
            text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()
            if not text or len(text.split()) < 2:
                stats["dropped_short_empty"] += 1
                continue
            nt = norm_text(text)
            if not nt or nt in eval_refs or r.get("eval_leak"):
                stats["dropped_eval_leak"] += 1
                continue
            dur = float(r.get("duration_sec") or 0.0)
            if dur < 0.8 or dur > 35.0:
                stats["dropped_bad_dur"] += 1
                continue
            wb = r.get("wav_bytes")
            if not wb:
                stats["dropped_no_audio"] += 1
                continue
            md5 = hashlib.md5(wb).hexdigest()
            if md5 in seen_md5:
                stats["dropped_dup_md5"] += 1
                continue
            seen_md5.add(md5)

            reg = map_region(r.get("district", ""), r.get("source", ""), text)
            # Prune over-repeated boilerplate templates (allow more repeats in rare regions)
            if reg == "Standard / Formal" and text_counts[nt] >= MAX_TEXT_REPEATS:
                stats["dropped_repeat_std"] += 1
                continue
            if reg != "Standard / Formal" and text_counts[nt] >= MAX_TEXT_REPEATS * 2:
                stats["dropped_repeat_reg"] += 1
                continue
            text_counts[nt] += 1

            class_counts[reg] += 1
            class_hours[reg] += dur / 3600.0
            stats["kept"] += 1
            buffer.append({
                "source": r.get("source", ""),
                "district": r.get("district", ""),
                "region_label": reg,
                "text": text,
                "duration_sec": dur,
                "sfx_trimmed": bool(r.get("sfx_trimmed", False)),
                "audio_md5": md5,
                "wav_bytes": wb,
            })
            if len(buffer) >= SHARD_SIZE:
                flush_buffer()

        if s_idx % 10 == 0 or s_idx == len(shards):
            print(f"[pack] [{s_idx}/{len(shards)}] kept={stats['kept']} ({time.time()-t0:.1f}s)", flush=True)

    flush_buffer()

    total = max(1, stats["kept"])
    multipliers = {
        cls: round((TARGET_SHARE.get(cls, 0.0) * total) / max(1, class_counts.get(cls, 1)), 3)
        for cls in TARGET_SHARE
    }
    report = {
        "dataset": OUT_PREFIX,
        "shards_written": out_shard_idx,
        "total_rows": stats["kept"],
        "total_hours": round(sum(class_hours.values()), 2),
        "class_counts": dict(class_counts),
        "class_hours": {k: round(v, 2) for k, v in class_hours.items()},
        "target_share": TARGET_SHARE,
        "sampling_multipliers": multipliers,
        "filter_stats": dict(stats),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    rp_out = WORK_DIR / "final_dataset_report.json"
    rp_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(rp_out), path_in_repo=f"{OUT_PREFIX}/manifest_report.json", repo_id=REPO_ID, repo_type="dataset")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
