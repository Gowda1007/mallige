"""Mallige v4 Post-Audit AI Repair (CPU-Only, 0 GPU Hours).

Reads ONLY text metadata columns from `audit_v4/audit_v4_XXXX.parquet` in
`nithyanandagowda/mathadu-mallige-kannada-shards-v2` via HF_TOKEN_II:
  1. Drops hallucinated Whisper outputs (kannada_ratio < 0.40 or repeat loops).
  2. Auto-accepts RNNT when rnnt_ctc_sim >= 0.85 and non-empty (0 API cost).
  3. Auto-rescues ORIG when RNNT is blank but ORIG is valid Kannada.
  4. Sends ONLY disagreements (REVIEW_BORDERLINE, QUARANTINE_BAD, sim < 0.85)
     in compact JSON batches to free Kannada LLM consensus:
       - Primary: VAAYA_API_KEY (google/gemma-4-26b-a4b-it:free)
       - Fallback: GEMINI_API_KEY (gemini-3.5-flash-lite)
  5. Writes resumable `audit_v4/ai_repairs.jsonl` to HF via HF_TOKEN_II
     + compact `repair_summary.json` & `repair_sample.html` in /kaggle/working/.
"""

from __future__ import annotations

import html
import json
import os
import re
import time
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

REPO_ID = "nithyanandagowda/mathadu-mallige-kannada-shards-v2"
PREFIX = "audit_v4"
OUT_JSONL = "audit_v4/ai_repairs.jsonl"
WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/repair_v4")
TMP_DIR.mkdir(parents=True, exist_ok=True)
BATCH_SIZE = 30

SYSTEM_PROMPT = (
    "You are an expert Kannada dialect ASR transcript repairer. "
    "For each item, choose/merge the single most faithful KANNADA-SCRIPT transcript "
    "using (district, orig, rnnt, ctc, optional clean_whisper). "
    "Rules:\n"
    "1. Preserve authentic regional dialect words (DO NOT formalize North Karnataka, Coastal, Old Mysuru, or slang).\n"
    "2. Fix clear phonetic typos and glued words (e.g. ಸುನ್ದರವಾದ -> ಸುಂದರವಾದ, ಸೀಝನಲ್ಲಿ -> ಸೀಸನಲ್ಲಿ, ಅಯ್ತ್ರಿಮತ್ತ -> ಐತ್ರಿ ಮತ್ತ).\n"
    "3. Keep ALL loanwords in KANNADA script (never output Latin English inside repaired_text).\n"
    "4. Return strict JSON array: [{\"id\": <int>, \"repaired\": \"<str>\", \"conf\": \"high|med|low\", \"drop\": false}]"
)


def get_secret(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient

        return (UserSecretsClient().get_secret(name) or "").strip()
    except Exception:
        return ""


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s or "")).strip()


def kn_ratio(s: str) -> float:
    letters = [c for c in (s or "") if c.isalpha()]
    if not letters:
        return 0.0
    kn = sum("\u0c80" <= c <= "\u0cff" for c in letters)
    return kn / len(letters)


def is_clean_whisper(s: str) -> bool:
    s = norm(s)
    if not s or kn_ratio(s) < 0.40:
        return False
    words = s.split()
    if len(words) >= 5 and max(Counter(words).values()) / len(words) >= 0.55:
        return False
    # Reject character-repetition loops (e.g., Tamil/English stuttering)
    if re.search(r"(.)\1{5,}", s):
        return False
    return True


def call_vaaya(items: list[dict], api_key: str, model: str = "google/gemma-4-26b-a4b-it:free") -> list[dict] | None:
    if not api_key:
        return None
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(items, ensure_ascii=False)},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://vaaya.ai/api/llm/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    txt = raw["choices"][0]["message"]["content"]
    return parse_json_array(txt)


def call_gemini(items: list[dict], api_key: str) -> list[dict] | None:
    if not api_key:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key={api_key}"
    body = json.dumps(
        {
            "contents": [
                {
                    "parts": [
                        {"text": SYSTEM_PROMPT + "\n\nINPUT:\n" + json.dumps(items, ensure_ascii=False)}
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.1},
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    txt = raw["candidates"][0]["content"]["parts"][0]["text"]
    return parse_json_array(txt)


def parse_json_array(txt: str) -> list[dict] | None:
    m = re.search(r"\[.*\]", txt or "", flags=re.DOTALL)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
        return arr if isinstance(arr, list) else None
    except Exception:
        return None


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    hf_rw = get_secret("HF_TOKEN_II")
    vaaya_key = get_secret("VAAYA_API_KEY")
    gemini_key = get_secret("GEMINI_API_KEY")
    if not hf_rw:
        raise RuntimeError("Missing HF_TOKEN_II Kaggle Secret.")

    api = HfApi(token=hf_rw)
    files = api.list_repo_files(REPO_ID, repo_type="dataset")
    shards = sorted(f for f in files if re.fullmatch(r"audit_v4/audit_v4_\d+\.parquet", f))
    print(f"[repair] Found {len(shards)} audited shards in {REPO_ID}/{PREFIX}/", flush=True)

    # Load forced-Kannada Whisper redo sidecar (237 clips from earlier shards)
    whisper_redo: dict[tuple[str, int], str] = {}
    if "audit_v4/whisper_kn_redo.jsonl" in files:
        wr_p = hf_hub_download(repo_id=REPO_ID, filename="audit_v4/whisper_kn_redo.jsonl", repo_type="dataset", token=hf_rw)
        for line in Path(wr_p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            wr = json.loads(line)
            if wr.get("new_whisper_kn"):
                whisper_redo[(wr["shard"], int(wr["row"]))] = norm(wr["new_whisper_kn"])
        print(f"[repair] Loaded {len(whisper_redo)} forced-Kannada Whisper redos.", flush=True)

    cols = [
        "source", "district", "tier", "reasons", "rnnt_ctc_sim", "sfx_trimmed",
        "orig_text", "rnnt_text", "ctc_text", "whisper_text", "duration_sec", "eval_leak",
    ]
    out_local = WORK_DIR / "ai_repairs.jsonl"
    stats: Counter = Counter()
    samples: list[dict] = []
    api_exhausted = False

    with out_local.open("w", encoding="utf-8") as fout:
        for s_idx, sh in enumerate(shards, 1):
            p = hf_hub_download(repo_id=REPO_ID, filename=sh, repo_type="dataset", token=hf_rw, local_dir=str(TMP_DIR))
            rows = pq.read_table(p, columns=cols).to_pylist()
            Path(p).unlink(missing_ok=True)

            pending_llm: list[dict] = []
            pending_meta: list[dict] = []

            for r_idx, r in enumerate(rows):
                if r.get("eval_leak"):
                    stats["skipped_eval_leak"] += 1
                    continue
                orig = norm(r.get("orig_text", ""))
                rnnt = norm(r.get("rnnt_text", ""))
                ctc = norm(r.get("ctc_text", ""))
                wh = whisper_redo.get((sh, r_idx)) or norm(r.get("whisper_text", ""))
                wh_ok = wh if is_clean_whisper(wh) else ""
                if wh and not wh_ok:
                    stats["dropped_bad_whisper"] += 1
                sim = float(r.get("rnnt_ctc_sim") or 0.0)
                tier = r.get("tier", "")

                # Fast deterministic rules (0 API cost)
                if tier == "KEEP_CLEAN" and sim >= 0.85 and rnnt:
                    rec = {
                        "shard": sh, "row": r_idx, "district": r["district"],
                        "method": "auto_rnnt", "text": rnnt, "conf": "high", "drop": False,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["auto_rnnt"] += 1
                elif not rnnt and orig and kn_ratio(orig) >= 0.50:
                    rec = {
                        "shard": sh, "row": r_idx, "district": r["district"],
                        "method": "auto_rescue_orig", "text": orig, "conf": "med", "drop": False,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["auto_rescue_orig"] += 1
                else:
                    pending_llm.append({
                        "id": len(pending_llm),
                        "district": r["district"],
                        "orig": orig,
                        "rnnt": rnnt,
                        "ctc": ctc,
                        **({"clean_whisper": wh_ok} if wh_ok else {}),
                    })
                    pending_meta.append({"shard": sh, "row": r_idx, "district": r["district"], "orig": orig, "rnnt": rnnt, "ctc": ctc})

            # Flush disagreement batches to free LLM stack
            for i in range(0, len(pending_llm), BATCH_SIZE):
                batch = pending_llm[i : i + BATCH_SIZE]
                metas = pending_meta[i : i + BATCH_SIZE]
                res = None
                method = "fallback_best_of_rnnt_orig"
                if not api_exhausted:
                    providers = [
                        (lambda b, k: call_gemini(b, k), gemini_key, "gemini_35_flash_lite"),
                        (lambda b, k: call_vaaya(b, k, "google/gemma-4-26b-a4b-it:free"), vaaya_key, "vaaya_gemma4"),
                    ]
                    for fn, key, mname in providers:
                        if not key:
                            continue
                        try:
                            res = fn(batch, key)
                            if res:
                                method = mname
                                break
                        except Exception as e:
                            code = getattr(e, "code", "")
                            print(f"  [{mname}] err {sh} b={i}: {type(e).__name__} {code}", flush=True)
                            if code == 429:
                                time.sleep(4)
                    if res is None and (vaaya_key or gemini_key):
                        time.sleep(8)
                by_id = {int(x.get("id", -1)): x for x in (res or []) if isinstance(x, dict)}
                for b_item, mt in zip(batch, metas):
                    got = by_id.get(b_item["id"])
                    if got and norm(got.get("repaired", "")):
                        rep = norm(got["repaired"])
                        conf = str(got.get("conf", "med"))
                        drop = bool(got.get("drop", False))
                        m_used = method
                    else:
                        rep = mt["rnnt"] or mt["orig"] or mt["ctc"]
                        conf = "low"
                        drop = not bool(rep)
                        m_used = "fallback_best_of_rnnt_orig"
                    stats[m_used] += 1
                    rec = {
                        "shard": mt["shard"], "row": mt["row"], "district": mt["district"],
                        "method": m_used, "text": rep, "conf": conf, "drop": drop,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if len(samples) < 40 and m_used != "fallback_best_of_rnnt_orig":
                        samples.append({**mt, "repaired": rep, "method": m_used, "conf": conf})

            if s_idx % 5 == 0 or s_idx == len(shards):
                print(f"  [{s_idx}/{len(shards)}] {dict(stats)} ({time.time()-t0:.1f}s)", flush=True)
            if s_idx % 10 == 0:
                fout.flush()
                api.upload_file(path_or_fileobj=str(out_local), path_in_repo=OUT_JSONL, repo_id=REPO_ID, repo_type="dataset")
                print(f"  [checkpoint] Uploaded {OUT_JSONL} at shard {s_idx}/{len(shards)}", flush=True)

    # Upload resumable repair JSONL to HF
    api.upload_file(path_or_fileobj=str(out_local), path_in_repo=OUT_JSONL, repo_id=REPO_ID, repo_type="dataset")
    summary = {"shards": len(shards), "stats": dict(stats), "elapsed_min": round((time.time() - t0) / 60.0, 2)}
    (WORK_DIR / "repair_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compact before/after HTML diff
    cards = [
        f"<div style='background:#131d31;border:1px solid #26344f;border-radius:8px;padding:10px;margin:8px 0'>"
        f"<div style='font-size:12px;color:#94a3b8'>{html.escape(s['district'])} · {s['method']} · {s['conf']}</div>"
        f"<div><b>ORIG:</b> {html.escape(s['orig'])}</div>"
        f"<div><b>RNNT:</b> {html.escape(s['rnnt'])}</div>"
        f"<div><b>CTC :</b> {html.escape(s['ctc'])}</div>"
        f"<div style='color:#5eead4'><b>NEW :</b> {html.escape(s['repaired'])}</div></div>"
        for s in samples
    ]
    (WORK_DIR / "repair_sample.html").write_text(
        f"<!doctype html><html lang='kn'><meta charset='utf-8'>"
        f"<body style='background:#0b1220;color:#e5eefb;font-family:system-ui,sans-serif;padding:16px'>"
        f"<h2>v4 Post-Audit AI Repair Sample ({len(cards)})</h2>{''.join(cards)}</body></html>",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
