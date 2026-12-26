"""Targeted GPU Redo: re-run Whisper-large-v3-turbo with forced language='kn'
ONLY on rows in `audit_v4/audit_v4_*.parquet` whose existing `whisper_text`
hallucinated a wrong script (kannada_ratio < 0.40 or repeat loop).

Tiny runtime (~5-8 min on 1x T4 for ~600 clips). Updates a compact sidecar
`audit_v4/whisper_kn_redo.jsonl` on HF via HF_TOKEN_II (never overwrites shards).
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

REPO_ID = "nithyanandagowda/mathadu-mallige-kannada-shards-v2"
WHISPER_MODEL = "openai/whisper-large-v3-turbo"
OUT_JSONL = "audit_v4/whisper_kn_redo.jsonl"
WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/whisper_redo")
TMP_DIR.mkdir(parents=True, exist_ok=True)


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


def is_bad_whisper(s: str) -> bool:
    s = norm(s)
    if not s:
        return False
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return True
    kn = sum("\u0c80" <= c <= "\u0cff" for c in letters)
    if kn / len(letters) < 0.40:
        return True
    words = s.split()
    if len(words) >= 5 and max(Counter(words).values()) / len(words) >= 0.55:
        return True
    if re.search(r"(.)\1{5,}", s):
        return True
    return False


def main() -> None:
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    t0 = time.time()
    hf_rw = get_secret("HF_TOKEN_II")
    if not hf_rw:
        raise RuntimeError("Missing HF_TOKEN_II Kaggle Secret.")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    proc = AutoProcessor.from_pretrained(WHISPER_MODEL)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(WHISPER_MODEL, torch_dtype=dtype).to(device).eval()

    api = HfApi(token=hf_rw)
    files = api.list_repo_files(REPO_ID, repo_type="dataset")
    shards = sorted(f for f in files if re.fullmatch(r"audit_v4/audit_v4_\d+\.parquet", f))
    out_local = WORK_DIR / "whisper_kn_redo.jsonl"
    redone = 0

    with out_local.open("w", encoding="utf-8") as fout:
        for s_idx, sh in enumerate(shards, 1):
            p = hf_hub_download(repo_id=REPO_ID, filename=sh, repo_type="dataset", token=hf_rw, local_dir=str(TMP_DIR))
            tbl = pq.read_table(p, columns=["whisper_text", "wav_bytes", "district"])
            rows = tbl.to_pylist()
            Path(p).unlink(missing_ok=True)
            for r_idx, r in enumerate(rows):
                wh = r.get("whisper_text") or ""
                if not is_bad_whisper(wh):
                    continue
                wb = r.get("wav_bytes")
                if not wb:
                    continue
                try:
                    wav, sr = sf.read(io.BytesIO(wb), dtype="float32")
                    if wav.ndim > 1:
                        wav = wav.mean(axis=1)
                    if sr != 16000:
                        import librosa

                        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
                except Exception:
                    continue
                inp = proc(np.ascontiguousarray(wav[: 16000 * 28]), sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype=dtype)
                with torch.no_grad():
                    gen = model.generate(inp, language="kn", task="transcribe", max_new_tokens=128)
                new_wh = proc.batch_decode(gen, skip_special_tokens=True)[0].strip()
                fout.write(json.dumps({"shard": sh, "row": r_idx, "district": r["district"], "old_whisper": wh, "new_whisper_kn": new_wh}, ensure_ascii=False) + "\n")
                redone += 1
            if s_idx % 10 == 0 or s_idx == len(shards):
                print(f"[{s_idx}/{len(shards)}] redone={redone} ({time.time()-t0:.1f}s)", flush=True)

    api.upload_file(path_or_fileobj=str(out_local), path_in_repo=OUT_JSONL, repo_id=REPO_ID, repo_type="dataset")
    print(f"DONE | redone={redone} | uploaded={OUT_JSONL} | elapsed={round((time.time()-t0)/60,2)}m", flush=True)


if __name__ == "__main__":
    main()
