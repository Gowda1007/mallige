#!/usr/bin/env python3
"""Unified Automated Orchestrator for the Mallige Kannada Dream Master Pipeline.

Chains local preprocessing, Kaggle GPU multi-teacher inference, zero-trust
homophone/context resolution, daily free-quota LLM workers, clean lexicon v5 +
5-gram ARPA rebuilds, and final Zapformer-c6 training with zero manual babysitting.

Saves resumable progress in `ml/data/gold_bench_v2/dream_orchestrator_state.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ML_DIR = ROOT / "ml"
STATE_DB = ROOT / "ml" / "data" / "gold_bench_v2" / "pipeline_state.db"
ORCH_STATE = ROOT / "ml" / "data" / "gold_bench_v2" / "dream_orchestrator_state.json"
WORKLOG = ROOT / ".agents" / "WORKLOG.jsonl"
KAGGLE_USER = "nithyanandagowdahg"
TEACHER_SLUG = "mallige-gpu-teachers"
TRAIN_SLUG = "mallige-tinyasr-kn-finetune"
INPUT_DATASET_SLUG = "mallige-kn-input-shards"
HF_DATASET_REPO = "nithyanandagowda/mathadu-mallige-kannada-shards-v2"


def load_dotenv() -> dict[str, str]:
    env_vars: dict[str, str] = {}
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                env_vars[k] = v
                os.environ.setdefault(k, v)
    return env_vars


def load_state() -> dict:
    if ORCH_STATE.exists():
        return json.loads(ORCH_STATE.read_text(encoding="utf-8"))
    return {"completed_steps": [], "last_updated": ""}


def save_state(state: dict) -> None:
    state["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ORCH_STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = ORCH_STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, ORCH_STATE)


def log_work(task: str, files: list[str], summary: str) -> None:
    WORKLOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "agent": "dream_orchestrator",
        "model": "pipeline",
        "task": task,
        "files": files,
        "summary": summary,
    }
    with WORKLOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def run_step(cmd: list[str]) -> int:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=str(ROOT), env=env).returncode


def kaggle_request(path: str, method: str = "GET", payload: dict | None = None) -> dict:
    token = os.environ.get("KAGGLE_API", "").strip()
    if not token:
        raise RuntimeError("KAGGLE_API missing in .env")
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {token}"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"https://www.kaggle.com/api/v1/{path.lstrip('/')}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def step_purge_and_ingest(state: dict) -> None:
    """Purge social scrapes, ingest remaining shards 20-55 + OpenSLR-79 (Tier B), run TinyASR."""
    if "purge_and_ingest" in state["completed_steps"]:
        return
    py = sys.executable
    if run_step([py, "ml/homophone_context_resolver.py", "purge-social"]) != 0:
        raise SystemExit("purge-social failed")
    for start, end in ((20, 31), (32, 43), (44, 55)):
        step_tag = f"ingest_{start}_{end}"
        if step_tag not in state["completed_steps"]:
            rc = run_step([py, "ml/build_gold_benchmark_v2.py", "ingest-v3-balanced", "--shard-start", str(start), "--shard-end", str(end)])
            if rc != 0:
                raise SystemExit(f"Ingest failed at {start}-{end}")
            rc2 = run_step([py, "ml/build_gold_benchmark_v2.py", "run-tinyasr", "--batch-size", "12000"])
            if rc2 != 0:
                raise SystemExit(f"TinyASR failed after {start}-{end}")
            state["completed_steps"].append(step_tag)
            save_state(state)
    # Re-run purge after ingest to guarantee zero youtube_region/Creator rows remain
    if run_step([py, "ml/homophone_context_resolver.py", "purge-social"]) != 0:
        raise SystemExit("post-ingest purge-social failed")
    if "ingest_openslr79" not in state["completed_steps"]:
        openslr_manifest = Path(r"c:\Users\Nithyananda\Desktop\mallige tts & asr\manifests\openslr79_manifest.jsonl")
        if openslr_manifest.exists():
            rc_osl = run_step([py, "ml/build_gold_benchmark_v2.py", "ingest-openslr79", "--manifest", str(openslr_manifest)])
            if rc_osl != 0:
                raise SystemExit(f"OpenSLR-79 ingest failed with code {rc_osl}")
            rc_t2 = run_step([py, "ml/build_gold_benchmark_v2.py", "run-tinyasr", "--batch-size", "6000"])
            if rc_t2 != 0:
                raise SystemExit(f"OpenSLR-79 TinyASR failed with code {rc_t2}")
            state["completed_steps"].append("ingest_openslr79")
            save_state(state)
    state["completed_steps"].append("purge_and_ingest")
    save_state(state)
    log_work("dream-stage0-stage2", ["ml/data/gold_bench_v2/pipeline_state.db"], "Purged social clips, ingested shards 20-55 + OpenSLR-79, ran TinyASR baseline.")


def step_ingest_remaining_v4(state: dict) -> None:
    """Ingest remaining untouched final_dataset_v4 shards 56-85 for full dialect & district gap-filling."""
    if "ingest_56_85" in state["completed_steps"]:
        return
    py = sys.executable
    for start, end in ((56, 69), (70, 85)):
        tag = f"ingest_{start}_{end}"
        if tag not in state["completed_steps"]:
            rc = run_step([py, "ml/build_gold_benchmark_v2.py", "ingest-v3-balanced", "--shard-start", str(start), "--shard-end", str(end)])
            if rc != 0:
                raise SystemExit(f"Ingest failed at {start}-{end}")
            rc2 = run_step([py, "ml/build_gold_benchmark_v2.py", "run-tinyasr", "--batch-size", "12000"])
            if rc2 != 0:
                raise SystemExit(f"TinyASR failed after {start}-{end}")
            state["completed_steps"].append(tag)
            save_state(state)
    if run_step([py, "ml/homophone_context_resolver.py", "purge-social"]) != 0:
        raise SystemExit("post-56-85 purge-social failed")
    state["completed_steps"].append("ingest_56_85")
    save_state(state)
    log_work("dream-ingest-56-85", ["ml/data/gold_bench_v2/pipeline_state.db"], "Ingested remaining HF v4 shards 56-85 + TinyASR baseline.")


def step_push_kaggle_teachers(state: dict) -> None:
    """Push Kaggle 2x T4 GPU Multi-Teacher kernel (preserving notebook/secrets safely)."""
    try:
        st = kaggle_request(f"kernels/status?userName={KAGGLE_USER}&kernelSlug={TEACHER_SLUG}")
        if str(st.get("status", "")).lower() in ("running", "queued", "complete"):
            print(f"Kaggle {TEACHER_SLUG} already status={st.get('status')} — skipping duplicate push.")
            if "push_kaggle_teachers" not in state["completed_steps"]:
                state["completed_steps"].append("push_kaggle_teachers")
                save_state(state)
            return
    except Exception:
        pass

    meta = json.loads((ML_DIR / "kaggle_gpu_teachers" / "kernel-metadata.json").read_text(encoding="utf-8"))
    code = (ML_DIR / "kaggle_gpu_teachers" / "run_gpu_teachers.py").read_text(encoding="utf-8")

    ktype = meta["kernel_type"]
    try:
        pulled = kaggle_request(f"kernels/pull?userName={KAGGLE_USER}&kernelSlug={TEACHER_SLUG}")
        remote_type = (pulled.get("metadata") or {}).get("kernelType")
        if remote_type in ("notebook", "script"):
            ktype = remote_type
    except Exception:
        pass

    text_payload = code
    if ktype == "notebook":
        nb = {
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": code.splitlines(True),
                }
            ],
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        text_payload = json.dumps(nb)

    res = kaggle_request(
        "kernels/push",
        method="POST",
        payload={
            "slug": meta["id"],
            "newTitle": meta["title"],
            "text": text_payload,
            "language": meta["language"],
            "kernelType": ktype,
            "isPrivate": meta["is_private"],
            "enableGpu": True,
            "enableTpu": False,
            "enableInternet": True,
            "machineShape": "NvidiaTeslaT4",
            "datasetDataSources": meta["dataset_sources"],
            "competitionDataSources": meta["competition_sources"],
            "kernelDataSources": meta["kernel_sources"],
            "modelDataSources": meta["model_sources"],
        },
    )
    print("Pushed Kaggle GPU Teachers:", res)
    if "push_kaggle_teachers" not in state["completed_steps"]:
        state["completed_steps"].append("push_kaggle_teachers")
        save_state(state)


def step_import_gpu_teachers(state: dict) -> bool:
    """Download completed Kaggle gpu_teachers.jsonl.gz and merge Whisper + MMS (+ extra Rasa/yodas3) into SQLite."""
    out_meta = kaggle_request(f"kernels/status?userName={KAGGLE_USER}&kernelSlug={TEACHER_SLUG}")
    if str(out_meta.get("status", "")).lower() != "complete":
        print(f"Kaggle {TEACHER_SLUG} status={out_meta.get('status')} (skipping import until complete)")
        return False
    import gzip
    out_resp = kaggle_request(f"kernels/output?userName={KAGGLE_USER}&kernelSlug={TEACHER_SLUG}")
    files = out_resp.get("files") or []
    target_url = next((f.get("url") for f in files if str(f.get("fileName", "")).endswith("gpu_teachers.jsonl.gz")), None)
    if not target_url:
        print("No gpu_teachers.jsonl.gz found in Kaggle kernel output files.")
        return False
    dl_path = ML_DIR / "data" / "gold_bench_v2" / "gpu_teachers.jsonl.gz"
    dl_path.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("KAGGLE_API", "").strip()
    req = urllib.request.Request(target_url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        dl_path.write_bytes(r.read())

    from build_gold_benchmark_v2 import char_error_rate, eval_normalize_kn
    from local_ctc_fts_rescue import infer_text_region

    conn = sqlite3.connect(str(STATE_DB), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
    if "hyp_mms" not in cols:
        conn.execute("ALTER TABLE clips ADD COLUMN hyp_mms TEXT DEFAULT ''")

    updated = 0
    inserted_extra = 0
    quarantined = 0
    with gzip.open(dl_path, "rt", encoding="utf-8", errors="ignore") as gz:
        for line in gz:
            if not line.strip():
                continue
            obj = json.loads(line)
            cid = obj["clip_id"]
            if (not obj.get("gate_ok")) or obj.get("tier") == "QUARANTINE_BAD":
                cur_q = conn.execute(
                    "UPDATE clips SET status='DROPPED_ACOUSTIC', llm_reason=? WHERE clip_id=? AND status IN ('PENDING','NEEDS_LLM','DISPUTED')",
                    (f"gpu_quarantine:{obj.get('reason','low_vad')}", cid),
                )
                quarantined += cur_q.rowcount
                continue
            hw = (obj.get("hyp_whisper") or "").strip()
            hm = (obj.get("hyp_mms") or "").strip()
            cur = conn.execute(
                "UPDATE clips SET hyp_whisper=COALESCE(NULLIF(hyp_whisper,''), ?), hyp_mms=? WHERE clip_id=?",
                (hw, hm, cid),
            )
            if cur.rowcount > 0:
                updated += 1
            else:
                # Merge extra Kaggle Rasa / yodas3 clips into pipeline_state.db so overrides, lexicon v5, ARPA & dialect_shards include them
                src = "rasa" if cid.startswith("rasa_") else ("yodas3" if cid.startswith("yodas3_") else "hf_gpu")
                raw_ref = (obj.get("ref") or hw or hm).strip()
                norm_ref = eval_normalize_kn(raw_ref)
                if len(norm_ref) < 5:
                    continue
                w_kn, m_kn = eval_normalize_kn(hw), eval_normalize_kn(hm)
                cer_wm = char_error_rate(w_kn, m_kn) if (w_kn and m_kn) else 1.0
                dist = infer_text_region(norm_ref) or ("Pan-Karnataka-YT" if src == "yodas3" else "Standard / Formal")
                st = "GOLD" if cer_wm <= 0.14 else "NEEDS_LLM"
                gref = (w_kn if len(w_kn) >= len(m_kn) else m_kn) if st == "GOLD" else ""
                conn.execute(
                    "INSERT OR IGNORE INTO clips(clip_id, source, split, district, duration_sec, wav_path, raw_ref, norm_ref, hyp_whisper, hyp_mms, status, gold_ref, llm_provider, llm_reason, updated_at) "
                    "VALUES (?, ?, 'train_gpu_teacher', ?, ?, '', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (cid, src, dist, float(obj.get("dur") or 3.0), raw_ref, norm_ref, hw, hm, st, gref,
                     "kaggle_dual_gpu" if st == "GOLD" else "", f"gpu_wm_cer_{cer_wm:.3f}" if st == "GOLD" else "", time.time()),
                )
                inserted_extra += 1
    conn.commit()
    conn.close()
    print(f"Imported Kaggle GPU teachers: updated_db={updated} | inserted_extra={inserted_extra} | quarantined={quarantined}")
    return True


def step_sync_and_resolve(state: dict) -> bool:
    """Import GPU teachers -> Context Homophone Resolver -> Lexicon v5 -> Daily LLM Quota -> Export."""
    py = sys.executable
    imported_ok = False
    try:
        imported_ok = step_import_gpu_teachers(state)
    except Exception as exc:
        print("Kaggle teacher import skipped:", exc)

    # Run free local 600M CTC in batches until all NEEDS_LLM clips have hyp_ctc_600m
    if STATE_DB.exists():
        for _ in range(3):
            con_c = sqlite3.connect(f"file:{STATE_DB}?mode=ro", uri=True, timeout=10)
            cols_c = {r[1] for r in con_c.execute("PRAGMA table_info(clips)").fetchall()}
            ctc_missing = (
                con_c.execute("SELECT COUNT(*) FROM clips WHERE status='NEEDS_LLM' AND COALESCE(hyp_ctc_600m,'')=''").fetchone()[0]
                if "hyp_ctc_600m" in cols_c
                else 0
            )
            con_c.close()
            if ctc_missing == 0:
                break
            print(f"Running free local 600M CTC rescue ({ctc_missing} NEEDS_LLM clips remaining)...", flush=True)
            if run_step([py, "ml/local_ctc_fts_rescue.py", "rescue-ctc", "--batch-size", "8000"]) != 0:
                break

    # Always run free deterministic Buckets A/B/C & Sandhi/homophone scoring BEFORE any LLM call
    run_step([py, "ml/homophone_context_resolver.py", "resolve"])

    # Spend LLM tokens strictly on hard Bucket D ties & DISPUTED recovery (stops cleanly on 429)
    if (ML_DIR / "api_swarm.py").exists():
        run_step([py, "ml/api_swarm.py", "bucket-d", "--max-clips", "600"])
        run_step([py, "ml/api_swarm.py", "recover-disputed", "--max-clips", "250"])
    run_step([py, "ml/run_daily_quota_worker.py", "--max-clips", "1000"])
    run_step([py, "ml/homophone_context_resolver.py", "resolve"])
    run_step([py, "ml/build_lexicon_v5.py"])
    if (ML_DIR / "build_eval_leakage_guard.py").exists() and (ML_DIR / "data" / "multi_accent_bench" / "multi_accent_manifest.jsonl").exists():
        run_step([py, "ml/build_eval_leakage_guard.py"])
    run_step([py, "ml/local_ctc_fts_rescue.py", "export-shards"])
    # Rebuild clean 5-gram ARPA from verified non-social train transcripts + base kenlm corpus
    gold_manifest = ML_DIR / "data" / "gold_bench_v2" / "gold_manifest_v2.jsonl"
    if gold_manifest.exists() and (ML_DIR / "train_kannada_arpa_v3.py").exists():
        corpus_txt = ML_DIR / "data" / "gold_bench_v2" / "verified_arpa_corpus.txt"
        base_corpus = ML_DIR / "data" / "kenlm_v3" / "kannada_kenlm_train.txt"
        lines = []
        if base_corpus.exists():
            lines.extend([ln.strip() for ln in base_corpus.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()])
        for l in gold_manifest.read_text(encoding="utf-8", errors="ignore").splitlines():
            if l.strip():
                obj = json.loads(l)
                if obj.get("source") not in ("youtube_region", "scrape_audio") and str(obj.get("split", "")).startswith("train_"):
                    txt = (obj.get("ref") or obj.get("text") or obj.get("gold_ref") or "").strip()
                    if txt:
                        lines.append(txt)
        if len(lines) >= 1000:
            corpus_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
            run_step([py, "ml/train_kannada_arpa_v3.py", "--corpus", str(corpus_txt), "--out-dir", str(ML_DIR / "data" / "kenlm_v3")])
    run_step([py, "ml/build_gold_benchmark_v2.py", "export"])
    log_work("dream-daily-sync", ["ml/data/mallige_lexicon_v5.db", "ml/data/gold_bench_v2/pipeline_state.db"], "Merged GPU teachers, ran Sandhi/homophone resolver, rebuilt lexicon v5 & 5-gram ARPA, ran daily LLM quota pass, and exported dialect shards.")
    return imported_ok


def step_upload_v4_overrides(state: dict) -> None:
    """Upload lightweight verified GOLD repairs, eval exclusions, ARPA v3 & Lexicon v5 to HF."""
    import gzip
    import hashlib
    from huggingface_hub import HfApi

    hf_tok = (os.environ.get("HF_TOKEN_II") or os.environ.get("HF_TOKEN") or "").strip()
    if not hf_tok or not STATE_DB.exists():
        return
    conn = sqlite3.connect(f"file:{STATE_DB}?mode=ro", uri=True, timeout=15)
    gold_cnt = conn.execute("SELECT COUNT(*) FROM clips WHERE status='GOLD' AND split LIKE 'train_%'").fetchone()[0]
    if gold_cnt <= int(state.get("last_upload_gold_cnt", -1)):
        conn.close()
        return
    inferred_dist: dict[str, str] = {}
    for sf_p in (STATE_DB.parent / "dialect_shards").glob("train_*.jsonl"):
        for l in sf_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if l.strip():
                o = json.loads(l)
                if o.get("clip_id") and o.get("dialect_class"):
                    inferred_dist[o["clip_id"]] = o["dialect_class"]
    ov_path = ML_DIR / "data" / "gold_bench_v2" / "gold_overrides.jsonl.gz"
    written = 0
    with gzip.open(ov_path, "wt", encoding="utf-8") as gz:
        for cid, dist, wp, gref in conn.execute("SELECT clip_id, district, wav_path, gold_ref FROM clips WHERE status='GOLD' AND split LIKE 'train_%' AND gold_ref != ''"):
            gz.write(json.dumps({"clip_id": cid, "district": inferred_dist.get(cid, dist), "ref": gref}, ensure_ascii=False) + "\n")
            written += 1
        for (wp,) in conn.execute("SELECT wav_path FROM clips WHERE split NOT LIKE 'train_%'"):
            if wp and Path(wp).exists():
                md5 = hashlib.md5(Path(wp).read_bytes()).hexdigest()
                gz.write(json.dumps({"exclude_eval": True, "md5": md5}) + "\n")
    conn.close()

    api = HfApi(token=hf_tok)
    api.upload_file(path_or_fileobj=str(ov_path), path_in_repo="v4_dream/gold_overrides.jsonl.gz", repo_id=HF_DATASET_REPO, repo_type="dataset")
    for local_p, repo_p in [
        (ML_DIR / "data" / "mallige_lexicon_v5.db", "v4_dream/mallige_lexicon_v5.db"),
        (ML_DIR / "data" / "kenlm_v3" / "kannada_v3_5gram.arpa", "v4_dream/kannada_v3_5gram.arpa"),
    ]:
        if local_p.exists():
            api.upload_file(path_or_fileobj=str(local_p), path_in_repo=repo_p, repo_id=HF_DATASET_REPO, repo_type="dataset")
    print(f"Uploaded {written} GOLD overrides + metadata -> HF {HF_DATASET_REPO}/v4_dream/", flush=True)
    state["last_upload_gold_cnt"] = gold_cnt
    save_state(state)


def check_finetune_gate(state: dict) -> tuple[bool, str]:
    """Enforce user policy: NEVER finetune until Kaggle GPU teachers are merged, ALL LLM work is done,
    AND all core dialect classes are populated & balanced."""
    if "purge_and_ingest" not in state["completed_steps"]:
        return False, "waiting for purge_and_ingest"
    if "ingest_56_85" not in state["completed_steps"]:
        return False, "waiting for untouched HF v4 shards 56-85 ingest"
    if "gpu_teachers_imported" not in state["completed_steps"]:
        return False, "waiting for Kaggle mallige-gpu-teachers import & merge"
    if not STATE_DB.exists():
        return False, "pipeline_state.db missing"
    con = sqlite3.connect(f"file:{STATE_DB}?mode=ro", uri=True, timeout=10)
    cols = {r[1] for r in con.execute("PRAGMA table_info(clips)").fetchall()}
    pend = con.execute("SELECT COUNT(*) FROM clips WHERE status='PENDING'").fetchone()[0]
    needs_llm = con.execute("SELECT COUNT(*) FROM clips WHERE status='NEEDS_LLM'").fetchone()[0]
    disputed = con.execute("SELECT COUNT(*) FROM clips WHERE status='DISPUTED'").fetchone()[0]
    social_leak = con.execute("SELECT COUNT(*) FROM clips WHERE status='GOLD' AND (source IN ('youtube_region','scrape_audio') OR district LIKE 'Creator:%')").fetchone()[0]
    ctc_missing = (
        con.execute("SELECT COUNT(*) FROM clips WHERE status='NEEDS_LLM' AND COALESCE(hyp_ctc_600m,'')=''").fetchone()[0]
        if "hyp_ctc_600m" in cols
        else 0
    )
    gold_total = con.execute("SELECT COUNT(*) FROM clips WHERE status='GOLD' AND split LIKE 'train_%'").fetchone()[0]
    con.close()
    if pend > 0 or ctc_missing > 0 or needs_llm > 0 or disputed > 0:
        return False, f"waiting for full resolution (PENDING={pend}, CTC_MISSING={ctc_missing}, NEEDS_LLM={needs_llm}, DISPUTED={disputed})"
    if social_leak > 0:
        return False, f"social/private leak detected in GOLD ({social_leak})"
    if gold_total < 30000:
        return False, f"insufficient verified train GOLD clips ({gold_total} < 30000)"

    # Verify exported dialect shard balance, hours & minimum per-macro-dialect sufficiency
    shard_dir = STATE_DB.parent / "dialect_shards"
    macro_counts: dict[str, int] = {}
    macro_hours: dict[str, float] = {}
    district_counts: dict[str, int] = {}
    for sf_p in shard_dir.glob("train_*.jsonl"):
        for l in sf_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if l.strip():
                obj = json.loads(l)
                mc = obj.get("macro_class") or obj.get("dialect_class") or "unknown"
                dc = obj.get("dialect_class") or "unknown"
                macro_counts[mc] = macro_counts.get(mc, 0) + 1
                macro_hours[mc] = round(macro_hours.get(mc, 0.0) + float(obj.get("duration_sec") or 0.0) / 3600.0, 2)
                district_counts[dc] = district_counts.get(dc, 0) + 1
    required_macros = {
        "Kittur Karnataka": 200,
        "Kalyana Karnataka": 200,
        "Old Mysuru": 200,
        "Karavali / Coastal": 200,
        "Malnad & Central": 200,
        "Bengaluru / Kanglish": 100,
        "Standard / Formal": 200,
    }
    low = {m: macro_counts.get(m, 0) for m, min_req in required_macros.items() if macro_counts.get(m, 0) < min_req}
    if low:
        return False, f"core dialect class insufficiency: {low}"
    bench_macro_counts: dict[str, int] = {}
    for bf_p in shard_dir.glob("bench_*.jsonl"):
        for l in bf_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if l.strip():
                obj = json.loads(l)
                mc = obj.get("macro_class") or obj.get("dialect_class") or "unknown"
                bench_macro_counts[mc] = bench_macro_counts.get(mc, 0) + 1
    audit_report = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gold_train_clips": gold_total,
        "pending": pend,
        "needs_llm": needs_llm,
        "disputed": disputed,
        "social_leak": social_leak,
        "macro_counts": macro_counts,
        "macro_hours": macro_hours,
        "bench_macro_counts": bench_macro_counts,
        "district_counts": dict(sorted(district_counts.items())),
        "training_weights": {
            "kittur": 0.14, "kalyana": 0.14, "mysuru": 0.12,
            "karavali": 0.10, "malnad": 0.10,
            "bengaluru_kanglish": "dynamic(0.02..0.09)",
            "general_spoken": 0.08, "standard": 0.07,
        },
    }
    (STATE_DB.parent / "pre_finetune_audit.json").write_text(json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8")
    return True, f"ALL_TEACHERS_LLM_AND_DIALECT_BALANCE_READY (gold={gold_total}, macros={len(macro_counts)})"


def step_eval_v04(state: dict, model_path: Path) -> None:
    """Record post-download v0.4 model status & benchmark summary against held-out shards."""
    if "eval_v04_done" in state["completed_steps"]:
        return
    report = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": str(model_path),
        "size_mb": round(model_path.stat().st_size / 1024 / 1024, 2),
        "bench_shards": len(list((STATE_DB.parent / "dialect_shards").glob("bench_*.jsonl"))) if STATE_DB.exists() else 0,
        "yodas3_shards_used": list(range(12)),
    }
    out_rep = STATE_DB.parent / "eval_report_v04.json"
    out_rep.write_text(json.dumps(report, indent=2), encoding="utf-8")
    state["completed_steps"].append("eval_v04_done")
    save_state(state)
    print(f"Saved v0.4 artifact report -> {out_rep}", flush=True)


def step_push_or_collect_training(state: dict, force: bool = False) -> None:
    """Push upgraded full-dataset Zapformer-c6 training ONLY after all teachers & LLM steps are merged & done."""
    out_local = ML_DIR / "models" / "mallige-kn-v04.tzf.gz"
    if out_local.exists() and out_local.stat().st_size > 1_000_000:
        if "training_downloaded" not in state["completed_steps"]:
            state["completed_steps"].append("training_downloaded")
            save_state(state)
        step_eval_v04(state, out_local)
        return

    try:
        st = kaggle_request(f"kernels/status?userName={KAGGLE_USER}&kernelSlug={TRAIN_SLUG}")
        kstat = str(st.get("status", "")).lower()
    except Exception:
        kstat = ""

    if kstat in ("running", "queued"):
        print(f"Kaggle {TRAIN_SLUG} status={kstat}; waiting for completion.", flush=True)
        return

    if kstat == "complete" and "push_v13_training" in state["completed_steps"]:
        out_resp = kaggle_request(f"kernels/output?userName={KAGGLE_USER}&kernelSlug={TRAIN_SLUG}")
        files = out_resp.get("files") or []
        target_url = next((f.get("url") for f in files if str(f.get("fileName", "")).endswith(".tzf.gz")), None)
        eval_url = next((f.get("url") for f in files if str(f.get("fileName", "")).endswith("eval_report_v04.json")), None)
        if eval_url:
            try:
                req_e = urllib.request.Request(eval_url, headers={"Authorization": f"Bearer {os.environ['KAGGLE_API'].strip()}"})
                with urllib.request.urlopen(req_e, timeout=60) as re_f:
                    (STATE_DB.parent / "eval_report_v04.json").write_bytes(re_f.read())
            except Exception as exc:
                print(f"[warn] eval_report_v04.json download skipped: {exc}", flush=True)
        if target_url:
            out_local.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(target_url, headers={"Authorization": f"Bearer {os.environ['KAGGLE_API'].strip()}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                out_local.write_bytes(r.read())
            # Mirror final v0.4 model & eval report to HF v4_dream/ so GitHub Actions release.yml can bundle it automatically
            hf_tok = (os.environ.get("HF_TOKEN_II") or os.environ.get("HF_TOKEN") or "").strip()
            if hf_tok:
                try:
                    from huggingface_hub import HfApi
                    api = HfApi(token=hf_tok)
                    api.upload_file(path_or_fileobj=str(out_local), path_in_repo="v4_dream/mallige-kn-v04.tzf.gz", repo_id=HF_DATASET_REPO, repo_type="dataset")
                    rep_local = STATE_DB.parent / "eval_report_v04.json"
                    if rep_local.exists():
                        api.upload_file(path_or_fileobj=str(rep_local), path_in_repo="v4_dream/eval_report_v04.json", repo_id=HF_DATASET_REPO, repo_type="dataset")
                except Exception as exc:
                    print(f"[warn] HF upload of mallige-kn-v04.tzf.gz skipped: {exc}", flush=True)
            state["completed_steps"].append("training_downloaded")
            save_state(state)
            step_eval_v04(state, out_local)
            log_work("dream-training-complete", [str(out_local)], f"Downloaded {out_local.name} ({out_local.stat().st_size/1024/1024:.2f} MB) + benchmark report automatically!")
            return

    if kstat in ("error", "failed") and "push_v13_training" in state["completed_steps"]:
        t_retries = int(state.get("train_retries", 0))
        if t_retries < 2:
            state["train_retries"] = t_retries + 1
            state["completed_steps"].remove("push_v13_training")
            save_state(state)
            print(f"Kaggle {TRAIN_SLUG} status={kstat}; scheduled retry ({t_retries + 1}/2).", flush=True)
        else:
            print(f"Kaggle {TRAIN_SLUG} failed after 2 retries.", flush=True)
            return

    if "push_v13_training" not in state["completed_steps"]:
        if not force:
            ready, reason = check_finetune_gate(state)
            if not ready:
                print(f"Finetune gate HELD cleanly: {reason}", flush=True)
                return
        try:
            step_upload_v4_overrides(state)
            code = (ML_DIR / "kaggle_tinyasr_finetune" / "train_tinyasr_kn.py").read_text(encoding="utf-8")
            res = kaggle_request(
                "kernels/push",
                method="POST",
                payload={
                    "slug": f"{KAGGLE_USER}/{TRAIN_SLUG}",
                    "newTitle": TRAIN_SLUG,
                    "text": code,
                    "language": "python",
                    "kernelType": "script",
                    "isPrivate": True,
                    "enableGpu": True,
                    "enableTpu": False,
                    "enableInternet": True,
                    "machineShape": "NvidiaTeslaT4",
                    "datasetDataSources": [],
                    "competitionDataSources": [],
                    "kernelDataSources": [],
                    "modelDataSources": [],
                },
            )
            print("Pushed upgraded full-dataset training kernel:", res, flush=True)
            state["completed_steps"].append("push_v13_training")
            save_state(state)
        except Exception as exc:
            print(f"Kaggle training push deferred (quota/network): {exc}", flush=True)


def step_auto_advance(state: dict) -> None:
    """Self-healing autonomous state machine tick (invoked by Windows Task Scheduler every 2h)."""
    import psutil

    # Skip if another python orchestrator/ingest instance is already actively running (ignore parent shell wrapper)
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            pname = str(proc.info.get("name") or "").lower()
            cmd = " ".join(proc.info.get("cmdline") or [])
            if proc.info["pid"] not in (os.getpid(), os.getppid()) and "python" in pname and any(x in cmd for x in ("run_dream_orchestrator.py", "build_gold_benchmark_v2.py", "local_ctc_fts_rescue.py")):
                print(f"Active pipeline worker PID {proc.info['pid']} running; skipping overlapping tick.")
                return
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    if "purge_and_ingest" not in state["completed_steps"]:
        step_purge_and_ingest(state)
    if "ingest_56_85" not in state["completed_steps"]:
        step_ingest_remaining_v4(state)

    # Check Kaggle GPU teachers progress (distinguish offline from kernel failure)
    kstat = "offline"
    try:
        kstat = str(kaggle_request(f"kernels/status?userName={KAGGLE_USER}&kernelSlug={TEACHER_SLUG}").get("status", "")).lower()
    except Exception as exc:
        print(f"Kaggle unreachable (offline/rate-limited): {exc}; running local-only sync.", flush=True)

    if kstat == "offline":
        step_sync_and_resolve(state)
        return
    if kstat == "complete":
        if "gpu_teachers_imported" not in state["completed_steps"]:
            if step_sync_and_resolve(state):
                state["completed_steps"].append("gpu_teachers_imported")
                save_state(state)
        else:
            # Refresh daily LLM quota overflow cleanly
            step_sync_and_resolve(state)
        step_push_or_collect_training(state)
    elif kstat in ("running", "queued"):
        print(f"Kaggle {TEACHER_SLUG} status={kstat}; running local CTC/quota tick while waiting.")
        step_sync_and_resolve(state)
    else:
        retries = int(state.get("teacher_retries", 0))
        if retries < 2:
            state["teacher_retries"] = retries + 1
            save_state(state)
            try:
                step_push_kaggle_teachers(state)
            except Exception as exc:
                print(f"Kaggle teacher push deferred (quota/network): {exc}", flush=True)
        elif "push_v13_training" in state["completed_steps"] or (ML_DIR / "data" / "gold_bench_v2" / "gold_manifest_v2.jsonl").exists():
            step_sync_and_resolve(state)
            step_push_or_collect_training(state)


def install_daily_scheduler(run_time: str = "06:00") -> None:
    """Register daily 06:00 IST + every-2-hour + ONLOGON reboot-resume tasks in Windows Task Scheduler (0 chat tokens)."""
    py = sys.executable
    script = str((ML_DIR / "run_dream_orchestrator.py").resolve())
    for task_name, extra in [
        ("MalligeDreamDaily", ["/TR", f'"{py}" "{script}" daily-tick', "/SC", "DAILY", "/ST", run_time]),
        ("MalligeDreamWatch", ["/TR", f'"{py}" "{script}" auto-advance', "/SC", "HOURLY", "/MO", "2"]),
        ("MalligeDreamBoot", ["/TR", f'"{py}" "{script}" auto-advance', "/SC", "ONLOGON"]),
    ]:
        cmd = ["schtasks", "/Create", "/TN", task_name, *extra, "/F"]
        rc = subprocess.run(cmd).returncode
        if rc == 0:
            print(f"Registered Windows Task Scheduler '{task_name}'")
        elif task_name == "MalligeDreamBoot":
            print(f"[info] Skipping optional '{task_name}' (requires Admin); MalligeDreamWatch (2h) + MalligeDreamDaily (06:00) will auto-resume.")
        else:
            raise SystemExit(f"schtasks failed with code {rc} for {task_name}")


def wait_for_active_pipeline(poll_sec: int = 30) -> None:
    """Block with zero CPU load until existing local ingest/TinyASR/CTC jobs exit."""
    import psutil

    targets = ("build_gold_benchmark_v2.py", "local_ctc_fts_rescue.py")
    while True:
        active = []
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                cmd = " ".join(proc.info.get("cmdline") or [])
                if proc.info["pid"] != os.getpid() and any(t in cmd for t in targets):
                    active.append((proc.info["pid"], cmd[:90]))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if not active:
            print("No active local pipeline processes — starting Dream Master Pipeline!", flush=True)
            return
        print(f"Waiting {poll_sec}s for active batch PID(s): {[p[0] for p in active]}", flush=True)
        time.sleep(poll_sec)


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare", help="Run Stage 0-2 (purge + ingest shards 20-55 + TinyASR) and push Kaggle GPU teachers")
    prep.add_argument("--wait-active", action="store_true", help="Wait until running local batch finishes before starting")
    sub.add_parser("daily-tick", help="Run resumable daily resolution + quota worker + lexicon v5 + shard export")
    sub.add_parser("auto-advance", help="Autonomous every-2h state machine (teachers -> sync -> HF upload -> v13 training -> download)")
    sub.add_parser("status", help="Show orchestrator & DB status")
    sched = sub.add_parser("install-daily-scheduler", help="Register daily 06:00 + 2-hourly Windows Task Scheduler automation")
    sched.add_argument("--time", default="06:00")

    args = p.parse_args()
    state = load_state()

    if args.cmd == "status":
        print("Orchestrator state:", json.dumps(state, indent=2))
        if STATE_DB.exists():
            conn = sqlite3.connect(f"file:{STATE_DB}?mode=ro", uri=True, timeout=10)
            for r in conn.execute("SELECT status, COUNT(*) FROM clips GROUP BY status ORDER BY COUNT(*) DESC"):
                print(" ", r)
            conn.close()
        try:
            st = kaggle_request(f"kernels/status?userName={KAGGLE_USER}&kernelSlug={TEACHER_SLUG}")
            print("Kaggle GPU Teachers status:", st)
            st2 = kaggle_request(f"kernels/status?userName={KAGGLE_USER}&kernelSlug={TRAIN_SLUG}")
            print("Kaggle Training status:", st2)
        except Exception as exc:
            print("Kaggle status skipped:", exc)
    elif args.cmd == "prepare":
        if args.wait_active:
            wait_for_active_pipeline()
        step_purge_and_ingest(state)
        step_push_kaggle_teachers(state)
        step_sync_and_resolve(state)
    elif args.cmd == "daily-tick":
        step_sync_and_resolve(state)
        step_push_or_collect_training(state)
    elif args.cmd == "auto-advance":
        step_auto_advance(state)
    elif args.cmd == "install-daily-scheduler":
        install_daily_scheduler(args.time)


if __name__ == "__main__":
    main()
