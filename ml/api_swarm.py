#!/usr/bin/env python3
"""API-Backed Swarm Consensus Runner for Mallige (Bucket-D Kannada Judge & Code Swarm).

Adopts heterogeneous swarm patterns across `.env` inference providers:
  1. Kannada Context Judge (`kannada_judge`): Dual parallel vote from Gemini
     (`gemini-3.1-flash-lite`) + Vaaya (`google/gemma-4-26b-a4b-it:free`).
     On disagreement, invokes a 3rd tie-breaker (`openrouter/google/gemma-4-31b-it:free`
     or `gemini/gemma-4-26b-a4b-it`). Never routes bulk Kannada through Groq.
  2. Code / Architecture Swarm (`fast_code_reviewer` + `long_ctx_auditor`): Parallel
     heterogeneous review across FreeAI (`nemotron-3.5-lightning-free`), Malibu
     (`gpt-6-luna-free`, concurrency <= 2), Groq (`qwen/qwen3.8-27b`, <= 5.5k tokens),
     and OpenRouter (`nemotron-3.5-lightning:free`).
  3. All calls log unified token, latency & x-ratelimit-* telemetry via
     `ai_provider_registry.record_quota_event`.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ai_provider_registry import call_gemini_audio_transcribe, call_role_model, load_env, swarm_fanout, write_registry
from kannada_audit_rules import audit_sandhi_and_marks, repetition_loop_detected
from local_ctc_fts_rescue import DEFAULT_DB

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUEUE = ROOT / "ml" / "data" / "gold_bench_v2" / "context_llm_queue.jsonl"
WORKLOG = ROOT / ".agents" / "WORKLOG.jsonl"

KANNADA_SWARM_SYS = (
    "You are a Kannada ASR dialect, Sandhi, and homophone judge.\n"
    "Given teachers (norm_ref, hyp_tinyasr, hyp_ctc_600m, hyp_whisper, hyp_mms), "
    "district name, authentic local district words (`district_prompt_hint`), "
    "and audit_flags (`mid_swara`, `double_mark`, `word_boundary_mismatch`, `homophone`):\n"
    "1. Preserve genuine regional dialect spellings (do NOT formalize).\n"
    "2. Pick/repair homophones using full sentence context (e.g. ಬಲೆ vs ಬಳೆ, ಹಾಲು vs ಹಾಳು).\n"
    "3. Fix glued mid-word Swaras (e.g. ಬಂಡಲ್ಅನ್ನ->ಬಂಡಲನ್ನ) unless acronym (ಬಿಪಿಎಲ್).\n"
    "4. Return strict JSON only: {\"action\":\"KEEP_DIALECT|REPAIR|DROP|DISPUTED\",\"text\":\"...\",\"reason\":\"...\"}"
)


def parse_json_reply(raw: str) -> dict | None:
    s = (raw or "").strip()
    if "{" not in s or "}" not in s:
        return None
    sub = s[s.find("{") : s.rfind("}") + 1]
    try:
        return json.loads(sub)
    except Exception:
        return None


def judge_bucket_d_clip(item: dict) -> tuple[str, dict | None, str]:
    """Run dual parallel Kannada judges (+ 3rd tie-breaker on split decisions)."""
    payload = json.dumps(item, ensure_ascii=False)
    judges = [("gemini", "gemini-3.1-flash-lite"), ("vaaya", "google/gemma-4-26b-a4b-it:free")]
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(call_role_model, p, m, KANNADA_SWARM_SYS, payload, 400, 0.1) for p, m in judges]
        outs = [f.result() for f in futs]

    parsed = []
    for (p, m), (ok, txt, _) in zip(judges, outs):
        if ok:
            obj = parse_json_reply(txt)
            if obj and obj.get("action"):
                parsed.append((f"{p}:{m}", obj))

    if not parsed:
        return "EXHAUSTED", None, "all_primary_judges_failed"

    if len(parsed) == 1:
        return parsed[0][0], parsed[0][1], "single_judge_available"

    t0 = (parsed[0][1].get("text") or "").strip()
    t1 = (parsed[1][1].get("text") or "").strip()
    a0 = parsed[0][1].get("action")
    a1 = parsed[1][1].get("action")
    if a0 == a1 and (t0 == t1 or a0 in ("DROP", "DISPUTED")):
        return f"{parsed[0][0]}+{parsed[1][0]}", parsed[0][1], "dual_consensus"

    # Acoustic audio tie-breaker ONLY if Gemini wasn't already failing primary vote + 3rd text tie-breaker
    wp = (item.get("wav_path") or "").strip()
    gem_ok = outs[0][0]
    extra_ctx = ""
    if wp and Path(wp).exists() and gem_ok:
        ok_aud, aud_txt = call_gemini_audio_transcribe(wp)
        if ok_aud and aud_txt:
            extra_ctx = f"\n\nAcoustic referee (`gemini-3.5-transcribe`) heard: {aud_txt}"
    ok3, txt3, _ = call_role_model("openrouter", "google/gemma-4-31b-it:free", KANNADA_SWARM_SYS, payload + extra_ctx, 450, 0.1)
    if ok3:
        obj3 = parse_json_reply(txt3)
        if obj3 and obj3.get("action"):
            t3 = (obj3.get("text") or "").strip()
            if t3 == t0 or obj3.get("action") == a0:
                return f"{parsed[0][0]}+or_tiebreak", parsed[0][1], "tiebreak_0"
            if t3 == t1 or obj3.get("action") == a1:
                return f"{parsed[1][0]}+or_tiebreak", parsed[1][1], "tiebreak_1"
    return parsed[0][0], {"action": "DISPUTED", "text": "", "reason": "split_no_consensus"}, "split_disputed"


def cmd_bucket_d(args: argparse.Namespace) -> None:
    load_env()
    write_registry()
    if not args.queue.exists():
        print(f"Queue not found: {args.queue}")
        return
    items = [json.loads(l) for l in args.queue.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    conn = sqlite3.connect(str(args.db), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")

    processed = 0
    verified = 0
    for item in items:
        if processed >= args.max_clips:
            break
        cid = item["clip_id"]
        row = conn.execute("SELECT status FROM clips WHERE clip_id=?", (cid,)).fetchone()
        if not row or row[0] != "NEEDS_LLM":
            continue
        provider_tag, res, note = judge_bucket_d_clip(item)
        if provider_tag == "EXHAUSTED":
            print(f"Swarm judges hit quota/errors after {processed} clips; pausing cleanly.")
            break
        processed += 1
        act = (res or {}).get("action", "DISPUTED")
        txt = ((res or {}).get("text") or "").strip()
        if act in ("KEEP_DIALECT", "REPAIR") and txt and not audit_sandhi_and_marks(txt) and not repetition_loop_detected(txt):
            conn.execute(
                "UPDATE clips SET status='GOLD', gold_ref=?, llm_provider=?, llm_reason=?, updated_at=? WHERE clip_id=?",
                (txt, f"swarm_{provider_tag}", f"{note}: {(res or {}).get('reason','')}"[:180], time.time(), cid),
            )
            verified += 1
        elif act == "DROP":
            conn.execute(
                "UPDATE clips SET status='DROPPED_LLM', gold_ref='', llm_provider=?, llm_reason=?, updated_at=? WHERE clip_id=?",
                (f"swarm_{provider_tag}", str((res or {}).get("reason", ""))[:180], time.time(), cid),
            )
        else:
            conn.execute(
                "UPDATE clips SET status='DISPUTED', llm_provider=?, llm_reason=?, updated_at=? WHERE clip_id=?",
                (f"swarm_{provider_tag}", f"{note}: {(res or {}).get('reason','')}"[:180], time.time(), cid),
            )
        conn.commit()

    conn.close()
    WORKLOG.parent.mkdir(parents=True, exist_ok=True)
    with WORKLOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "agent": "api_swarm",
            "model": "gemini-3.1-flash-lite+vaaya-gemma4-26b+or-gemma4-31b",
            "task": "bucket_d_swarm_consensus",
            "files": [str(args.db)],
            "summary": f"processed={processed}, verified={verified}",
        }) + "\n")
    print(f"Swarm Bucket-D complete: processed={processed} | verified={verified}")


def cmd_recover_disputed(args: argparse.Namespace) -> None:
    """Retry DISPUTED clips using all teachers + Gemini acoustic audio referee."""
    load_env()
    write_registry()
    conn = sqlite3.connect(str(args.db), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
    sel_mms = "COALESCE(hyp_mms,'')" if "hyp_mms" in cols else "''"
    rows = conn.execute(
        f"SELECT clip_id, district, wav_path, norm_ref, hyp_tinyasr, COALESCE(hyp_ctc_600m,''), COALESCE(hyp_whisper,''), {sel_mms} "
        "FROM clips WHERE status='DISPUTED' LIMIT ?",
        (args.max_clips,),
    ).fetchall()
    processed, recovered = 0, 0
    for cid, dist, wp, norm_ref, ht, hc, hw, hm in rows:
        item = {
            "clip_id": cid, "district": dist, "wav_path": wp,
            "norm_ref": norm_ref, "hyp_tinyasr": ht,
            "hyp_ctc_600m": hc, "hyp_whisper": hw, "hyp_mms": hm,
        }
        prov, res, note = judge_bucket_d_clip(item)
        if prov == "EXHAUSTED":
            print(f"Disputed recovery paused on quota after {processed} clips.")
            break
        processed += 1
        act = (res or {}).get("action", "DISPUTED")
        txt = ((res or {}).get("text") or "").strip()
        if act in ("KEEP_DIALECT", "REPAIR") and txt and not audit_sandhi_and_marks(txt) and not repetition_loop_detected(txt):
            conn.execute(
                "UPDATE clips SET status='GOLD', gold_ref=?, llm_provider=?, llm_reason=?, updated_at=? WHERE clip_id=?",
                (txt, f"recover_{prov}", f"{note}: {(res or {}).get('reason','')}"[:180], time.time(), cid),
            )
            recovered += 1
        elif act == "DROP":
            conn.execute(
                "UPDATE clips SET status='DROPPED_LLM', gold_ref='', llm_provider=?, llm_reason=?, updated_at=? WHERE clip_id=?",
                (f"recover_{prov}", str((res or {}).get("reason", ""))[:180], time.time(), cid),
            )
        conn.commit()
    conn.close()
    print(f"Disputed recovery: processed={processed} | recovered_gold={recovered}")


def cmd_review_code(args: argparse.Namespace) -> None:
    load_env()
    write_registry()
    text = Path(args.file).read_text(encoding="utf-8", errors="ignore")
    role = "long_ctx_auditor" if len(text) > 12000 else "fast_code_reviewer"
    prompt = f"Review {args.file} strictly for concrete runtime bugs, race conditions, and schema flaws:\n\n```python\n{text[:40000]}\n```"
    outs = swarm_fanout(role, "List concrete bugs with exact fixes only.", prompt, max_workers=3)
    for o in outs:
        print(f"=== {o['provider']} | {o['model']} | ok={o['ok']} ===\n{o['text'][:3500]}\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    bd = sub.add_parser("bucket-d", help="Run parallel swarm Kannada consensus on Bucket D queue")
    bd.add_argument("--db", type=Path, default=DEFAULT_DB)
    bd.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    bd.add_argument("--max-clips", type=int, default=200)
    bd.add_argument("--include-disputed", action="store_true", help="Also recover DISPUTED clips after NEEDS_LLM")

    rd = sub.add_parser("recover-disputed", help="Recover DISPUTED clips via Gemini audio referee + Gemma consensus")
    rd.add_argument("--db", type=Path, default=DEFAULT_DB)
    rd.add_argument("--max-clips", type=int, default=200)

    rc = sub.add_parser("review-code", help="Run parallel swarm code audit across FreeAI/Malibu/Groq/OpenRouter")
    rc.add_argument("--file", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "bucket-d":
        cmd_bucket_d(args)
    elif args.cmd == "recover-disputed":
        cmd_recover_disputed(args)
    elif args.cmd == "review-code":
        cmd_review_code(args)


if __name__ == "__main__":
    main()
