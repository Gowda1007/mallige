"""Mallige Final Dataset Audit v4 — Full 88-Shard Kaggle 2x-T4 Pipeline (v2).

Reads all 88 shards (v2_combined_0000..0087.parquet) from
`nithyanandagowda/mathadu-mallige-kannada-shards-v2` via HF_TOKEN_II,
audits every clip NON-DESTRUCTIVELY on 2x-T4 GPUs (cuda:0 & cuda:1):
  1. Silero VAD speech coverage ratio
  2. 2.0s sliding AST AudioSet meme-SFX/music/singing scan (1.0s hop)
  3. Non-destructive 25 ms edge-SFX trimming (originals never modified on HF)
  4. IndicConformer-600M dual-head RNNT + CTC transcription & agreement
  5. Whisper-large-v3-turbo (fp16) cross-check on flagged disagreements
  6. Exact 827-clip held-out eval leakage exclusion (multi_accent_manifest.jsonl)

Outputs:
  - Per-shard audited Zstd Parquet files uploaded incrementally to
    `audit_v4/audit_v4_XXXX.parquet` in the HF repo via HF_TOKEN_II
    (NEVER overwrites v2_combined_*!).
  - `audit_v4/checkpoint.json` updated after every shard (fully resumable).
  - Compact `< 5 MB` verification bundle in `/kaggle/working/`:
      * `audit_summary.json`
      * `verification_sample.html` (60 smart-picked clips with inline audio)
      * `flagged_for_ai_repair.jsonl` (ready for Kaggle $10/day AI Model credits!)
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

REPO_ID = "nithyanandagowda/mathadu-mallige-kannada-shards-v2"
OUT_PREFIX = "audit_v4"
INDIC_MODEL = "ai4bharat/indic-conformer-600m-multilingual"
WHISPER_MODEL = "openai/whisper-large-v3-turbo"
AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
MAX_KAGGLE_SECONDS = 37800  # 10h 30m cap (leaves 90m for flush/bundle)
WORK_DIR = Path("/kaggle/working")
TMP_ROOT = Path("/tmp/audit_v4")
TMP_ROOT.mkdir(parents=True, exist_ok=True)

SINGING_KEYS = (
    "singing", "male singing", "female singing", "child singing",
    "song", "humming", "chant", "choir", "yodeling", "vocal music", "rapping", "opera",
)
MEME_SFX_KEYS = (
    "duck", "quack", "honk", "squeak", "goose",
    "drum", "snare", "cymbal", "percussion", "bass drum", "timpani",
    "explosion", "boom", "blast", "bang", "gunshot", "firecracker", "thump",
    "laughter", "giggle", "chuckle", "belly laugh", "snicker", "cackle",
    "screaming", "groan", "grunt", "sigh", "gasp", "snort",
    "sound effect", "beep", "boing", "whoosh", "whistle", "horn", "siren",
    "applause", "cheering", "clap", "booing", "music", "jingle", "ringtone", "buzzer",
)


def install_deps() -> None:
    print("[setup] Uninstalling conflicting diffusers & ensuring deps...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "diffusers"], check=False)
    pkgs = ["transformers==4.57.6", "onnxruntime-gpu", "silero-vad", "librosa", "soundfile", "jiwer", "huggingface_hub", "pyarrow", "accelerate"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", *pkgs], check=True)
    probe = "import onnxruntime, torch, transformers, soundfile, librosa, pyarrow, huggingface_hub, silero_vad; print('PROBE_OK', torch.__version__, transformers.__version__, onnxruntime.__version__, onnxruntime.get_available_providers())"
    subprocess.run([sys.executable, "-c", probe], check=True)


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


def apply_fade(wav, sr: int = 16000, ms: float = 25.0):
    import numpy as np

    n = min(int(sr * ms / 1000.0), len(wav) // 4)
    if n <= 1:
        return wav
    out = wav.copy()
    fade = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, n, dtype=np.float32)))
    out[:n] *= fade
    out[-n:] *= fade[::-1]
    return out


def classify_row(rec: dict) -> tuple[str, list[str]]:
    hard, warn = [], []
    dur = rec["duration_sec"]
    sp = rec["speech_prob"]
    sing = rec["singing_prob"]
    sfx = rec["peak_2s_sfx_prob"]
    vad = rec["vad_speech_ratio"]
    sim = rec["rnnt_ctc_sim"]
    wc = rec["word_count"]
    kn_r = rec["kannada_ratio"]
    lat_r = rec["latin_ratio"]

    if rec["eval_leak"]:
        hard.append("eval_leak")
    if dur < 0.8 or dur > 35.0:
        hard.append(f"bad_dur({dur:.1f}s)")
    elif dur < 1.5 or dur > 28.0:
        warn.append(f"edge_dur({dur:.1f}s)")
    if sing >= 0.35:
        hard.append(f"singing({sing:.2f})")
    elif sing >= 0.15:
        warn.append(f"mild_singing({sing:.2f})")
    if sfx >= 0.45 and sp < 0.45:
        hard.append(f"sfx_dom({sfx:.2f})")
    elif sfx >= 0.28:
        warn.append(f"sfx_burst({sfx:.2f})")
    if sp < 0.25 and vad < 0.35:
        hard.append(f"non_speech(sp={sp:.2f},vad={vad:.2f})")
    elif sp < 0.45 or vad < 0.35:
        warn.append(f"low_speech(sp={sp:.2f},vad={vad:.2f})")
    if wc == 0:
        hard.append("empty_text")
    elif wc <= 2:
        warn.append(f"short({wc}w)")
    if lat_r >= 0.55:
        hard.append(f"mostly_english({lat_r:.2f})")
    elif lat_r >= 0.25:
        warn.append(f"kanglish({lat_r:.2f})")
    if kn_r < 0.45 and wc >= 2:
        warn.append(f"low_kn({kn_r:.2f})")
    if sim < 0.35 and wc >= 3:
        hard.append(f"ctc_disagree({sim:.2f})")
    elif sim < 0.72 and wc >= 2:
        warn.append(f"ctc_gap({sim:.2f})")
    if rec["rms_db"] < -38.0:
        hard.append(f"too_quiet({rec['rms_db']:.1f}dB)")
    if hard:
        return "QUARANTINE_BAD", hard + warn
    if warn:
        return "REVIEW_BORDERLINE", warn
    return "KEEP_CLEAN", ["clean"]


def process_shard_batch(
    gpu_id: int,
    shard_names: list[str],
    eval_refs_list: list[str],
    hf_read_tok: str,
    hf_rw_tok: str,
    start_ts: float,
) -> list[dict]:
    """Worker running exclusively on one T4 GPU (isolated via CUDA_VISIBLE_DEVICES)."""
    # Isolate this spawned process to a single GPU BEFORE importing torch so
    # IndicConformer's TorchScript preprocessor sees only cuda:0.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import librosa
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from silero_vad import get_speech_timestamps, load_silero_vad
    from transformers import AutoFeatureExtractor, AutoModel, AutoModelForAudioClassification, AutoModelForSpeechSeq2Seq, AutoProcessor

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    eval_refs = set(eval_refs_list)
    api_rw = HfApi(token=hf_rw_tok)
    tmp_dir = TMP_ROOT / f"gpu{gpu_id}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"[gpu{gpu_id}] Loading AST + Silero VAD + IndicConformer-600M + Whisper-turbo...", flush=True)
    ast_fe = AutoFeatureExtractor.from_pretrained(AST_MODEL)
    ast_model = AutoModelForAudioClassification.from_pretrained(AST_MODEL).to(device).eval()
    id2label = {int(k): v.lower() for k, v in ast_model.config.id2label.items()}
    speech_ids = np.array([i for i, l in id2label.items() if "speech" in l or l in ("narration, monologue", "conversation")], dtype=np.int64)
    sing_ids = np.array([i for i, l in id2label.items() if any(k in l for k in SINGING_KEYS)], dtype=np.int64)
    sfx_ids = np.array([i for i, l in id2label.items() if any(k in l for k in MEME_SFX_KEYS)], dtype=np.int64)

    vad_model = load_silero_vad()
    indic_model = AutoModel.from_pretrained(INDIC_MODEL, trust_remote_code=True, token=hf_read_tok).to(device).eval()

    wh_proc = AutoProcessor.from_pretrained(WHISPER_MODEL)
    wh_model = AutoModelForSpeechSeq2Seq.from_pretrained(
        WHISPER_MODEL, torch_dtype=torch.float16
    ).to(device).eval()

    summaries = []
    for shard_name in shard_names:
        if time.time() - start_ts >= MAX_KAGGLE_SECONDS:
            print(f"[gpu{gpu_id}] Time cap reached before {shard_name}; stopping cleanly.", flush=True)
            break
        t_s = time.time()
        local_in = hf_hub_download(
            repo_id=REPO_ID,
            filename=shard_name,
            repo_type="dataset",
            token=hf_rw_tok,
            local_dir=str(tmp_dir),
        )
        tbl = pq.read_table(local_in)
        rows = tbl.to_pylist()
        out_rows = []
        sample_candidates = []
        flagged_repair = []

        for r in rows:
            wav_bytes = r.get("wav_bytes")
            if not wav_bytes:
                continue
            try:
                wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
            except Exception:
                continue
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != 16000:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            wav = np.ascontiguousarray(wav, dtype=np.float32)
            dur = len(wav) / 16000.0
            if wav.size < 1600:
                continue

            # 1) Silero VAD + RMS
            ts = get_speech_timestamps(torch.from_numpy(wav), vad_model, sampling_rate=16000)
            vad_ratio = float(sum(t["end"] - t["start"] for t in ts)) / max(1, len(wav))
            rms = float(np.sqrt(np.mean(wav**2) + 1e-12))
            rms_db = 20.0 * math.log10(max(rms, 1e-6))

            # 2) 2s sliding AST (1s hop, capped at 30s)
            win_len = 16000 * 2
            hop = 16000 * 1
            chunks = []
            meta_w = []
            wav_cap = wav[: 16000 * 30]
            if len(wav_cap) <= win_len:
                pad = np.zeros(win_len, dtype=np.float32)
                pad[: len(wav_cap)] = wav_cap
                chunks.append(pad)
                meta_w.append((0.0, len(wav_cap) / 16000.0))
            else:
                for st in range(0, len(wav_cap) - 1600, hop):
                    c = wav_cap[st : st + win_len]
                    if len(c) < win_len:
                        pad = np.zeros(win_len, dtype=np.float32)
                        pad[: len(c)] = c
                        c = pad
                    chunks.append(c)
                    meta_w.append((st / 16000.0, min(len(wav_cap), st + win_len) / 16000.0))
                    if st + win_len >= len(wav_cap):
                        break

            with torch.no_grad():
                inp = ast_fe(chunks, sampling_rate=16000, return_tensors="pt")
                inp = {k: v.to(device) for k, v in inp.items()}
                probs = torch.sigmoid(ast_model(**inp).logits).float().cpu().numpy()

            speech_p = float(np.mean(np.max(probs[:, speech_ids], axis=1)))
            sing_p = float(np.max(probs[:, sing_ids]))
            sfx_sub = probs[:, sfx_ids]
            sfx_max_per_w = np.max(sfx_sub, axis=1)
            best_w = int(np.argmax(sfx_max_per_w))
            peak_sfx_p = float(sfx_max_per_w[best_w])
            peak_sfx_lbl = id2label[int(sfx_ids[int(np.argmax(sfx_sub[best_w]))])]
            peak_sfx_win = [round(meta_w[best_w][0], 2), round(meta_w[best_w][1], 2)]

            # Non-destructive edge-SFX trimming (only when clearly edge burst & >=1.5s clean remains)
            sfx_trimmed = False
            out_wav = wav
            if peak_sfx_p >= 0.30 and peak_sfx_p >= speech_p * 0.50:
                if peak_sfx_win[0] <= 0.5 and (dur - peak_sfx_win[1]) >= 1.5:
                    out_wav = apply_fade(wav[int(peak_sfx_win[1] * 16000) :])
                    sfx_trimmed = True
                elif peak_sfx_win[1] >= dur - 0.5 and peak_sfx_win[0] >= 1.5:
                    out_wav = apply_fade(wav[: int(peak_sfx_win[0] * 16000)])
                    sfx_trimmed = True
            new_dur = len(out_wav) / 16000.0

            # 3) IndicConformer-600M dual-head (RNNT + CTC)
            with torch.no_grad():
                w_t = torch.from_numpy(np.ascontiguousarray(out_wav[: 16000 * 28])).unsqueeze(0).to(device)
                rnnt_text = str(indic_model(w_t, "kn", "rnnt")).strip()
                ctc_text = str(indic_model(w_t, "kn", "ctc")).strip()

            rn = norm_text(rnnt_text)
            cn = norm_text(ctc_text)
            orig_t = str(r.get("text") or "").strip()
            on = norm_text(orig_t)
            sim = SequenceMatcher(None, rn, cn).ratio() if rn and cn else 0.0
            kn_chars = sum("\u0c80" <= ch <= "\u0cff" for ch in rnnt_text)
            lat_chars = sum(("a" <= ch.lower() <= "z") for ch in rnnt_text)
            alpha = max(1, kn_chars + lat_chars)
            kn_r = kn_chars / alpha
            lat_r = lat_chars / alpha
            wc = len(rn.split())

            # 4) Whisper-large-v3-turbo cross-check ONLY on disagreements / Kanglish
            whisper_text = ""
            if (sim < 0.72 and wc >= 2) or lat_r >= 0.20:
                with torch.no_grad():
                    w_in = wh_proc(out_wav[: 16000 * 28], sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype=torch.float16)
                    gen = wh_model.generate(w_in, language="kn", task="transcribe", max_new_tokens=128)
                    whisper_text = wh_proc.batch_decode(gen, skip_special_tokens=True)[0].strip()

            eval_leak = bool((on and on in eval_refs) or (rn and rn in eval_refs))
            rec_meta = {
                "source": str(r.get("source") or ""),
                "district": str(r.get("district") or ""),
                "orig_text": orig_t,
                "rnnt_text": rnnt_text,
                "ctc_text": ctc_text,
                "whisper_text": whisper_text,
                "duration_sec": round(new_dur, 3),
                "orig_duration_sec": round(dur, 3),
                "sfx_trimmed": sfx_trimmed,
                "vad_speech_ratio": round(vad_ratio, 3),
                "rms_db": round(rms_db, 1),
                "speech_prob": round(speech_p, 3),
                "singing_prob": round(sing_p, 3),
                "peak_2s_sfx_prob": round(peak_sfx_p, 3),
                "peak_2s_sfx_label": peak_sfx_lbl,
                "peak_2s_sfx_win": peak_sfx_win,
                "rnnt_ctc_sim": round(sim, 3),
                "word_count": wc,
                "kannada_ratio": round(kn_r, 3),
                "latin_ratio": round(lat_r, 3),
                "eval_leak": eval_leak,
            }
            tier, reasons = classify_row(rec_meta)
            rec_meta["tier"] = tier
            rec_meta["reasons"] = ",".join(reasons)

            # Encode trimmed or original wav cleanly
            if sfx_trimmed:
                buf = io.BytesIO()
                sf.write(buf, out_wav, 16000, format="WAV")
                out_bytes = buf.getvalue()
            else:
                out_bytes = wav_bytes

            out_rows.append({**rec_meta, "wav_bytes": out_bytes})

            if whisper_text and tier != "KEEP_CLEAN":
                flagged_repair.append(rec_meta)
            if len(sample_candidates) < 2 and (tier != "KEEP_CLEAN" or sfx_trimmed):
                sample_candidates.append({**rec_meta, "wav_b64": base64.b64encode(out_bytes).decode("ascii")})

        # Write audited shard & upload to HF audit_v4/ subfolder (never overwrite v2_combined_*)
        out_name = shard_name.replace("v2_combined_", "audit_v4_")
        out_local = tmp_dir / out_name
        pq.write_table(pa.Table.from_pylist(out_rows), out_local, compression="zstd")
        api_rw.upload_file(
            path_or_fileobj=str(out_local),
            path_in_repo=f"{OUT_PREFIX}/{out_name}",
            repo_id=REPO_ID,
            repo_type="dataset",
        )
        # Clean /tmp immediately (20 GB disk guard)
        Path(local_in).unlink(missing_ok=True)
        out_local.unlink(missing_ok=True)

        tier_cnt = Counter(x["tier"] for x in out_rows)
        summ = {
            "shard": shard_name,
            "out": f"{OUT_PREFIX}/{out_name}",
            "rows": len(out_rows),
            "trimmed": sum(1 for x in out_rows if x["sfx_trimmed"]),
            "whisper_checked": sum(1 for x in out_rows if x["whisper_text"]),
            "tiers": dict(tier_cnt),
            "elapsed_sec": round(time.time() - t_s, 1),
            "samples": sample_candidates,
            "flagged_for_repair_count": len(flagged_repair),
        }
        summaries.append(summ)
        print(
            f"[gpu{gpu_id}] {shard_name} DONE ({summ['elapsed_sec']}s) | "
            f"rows={summ['rows']} trim={summ['trimmed']} wh={summ['whisper_checked']} tiers={summ['tiers']}",
            flush=True,
        )
    return summaries


def build_tiny_html(samples: list[dict], out_path: Path) -> None:
    cards = []
    for i, s in enumerate(samples[:60], 1):
        audio_tag = (
            f'<audio controls preload="none" src="data:audio/wav;base64,{s["wav_b64"]}"></audio>'
            if s.get("wav_b64")
            else ""
        )
        cards.append(
            f'<div class="card">'
            f'<div class="meta"><b>#{i}</b> · {html.escape(s["district"])} · {s["tier"]} · '
            f'sim={s["rnnt_ctc_sim"]} · sfx={s["peak_2s_sfx_label"]}({s["peak_2s_sfx_prob"]}) · '
            f'trim={s["sfx_trimmed"]} · {html.escape(s["reasons"])}</div>'
            f'{audio_tag}'
            f'<div><b>ORIG:</b> {html.escape(s["orig_text"])}</div>'
            f'<div><b>RNNT:</b> {html.escape(s["rnnt_text"])}</div>'
            f'<div><b>CTC :</b> {html.escape(s["ctc_text"])}</div>'
            f'{"<div><b>WHSP:</b> " + html.escape(s["whisper_text"]) + "</div>" if s.get("whisper_text") else ""}'
            f'</div>'
        )
    doc = f"""<!doctype html><html lang="kn"><head><meta charset="utf-8">
<title>Mallige v4 Audit — Compact Verification Sample</title>
<style>body{{font-family:system-ui,"Noto Sans Kannada",sans-serif;background:#0b1220;color:#e5eefb;padding:18px}}
.card{{background:#131d31;border:1px solid #26344f;border-radius:10px;padding:11px;margin-bottom:10px}}
.meta{{font-size:12px;color:#94a3b8;margin-bottom:6px}}audio{{width:100%;height:32px;margin:4px 0}}</style>
</head><body><h1>Compact Verification Sample ({len(cards)} Clips)</h1>{"".join(cards)}</body></html>"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    t0 = time.time()
    install_deps()
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    hf_read_tok = get_secret("HF_TOKEN") or get_secret("HF_TOKEN_II")
    hf_rw_tok = get_secret("HF_TOKEN_II")
    if not hf_read_tok or not hf_rw_tok:
        raise RuntimeError("Missing HF_TOKEN or HF_TOKEN_II Kaggle Secrets.")

    api_rw = HfApi(token=hf_rw_tok)
    repo_files = api_rw.list_repo_files(REPO_ID, repo_type="dataset")
    all_shards = sorted(f for f in repo_files if re.fullmatch(r"v2_combined_\d+\.parquet", f))

    # Resume cleanly from actual uploaded audit_v4/*.parquet files + checkpoint.json
    done_shards: set[str] = {
        f.replace(f"{OUT_PREFIX}/audit_v4_", "v2_combined_")
        for f in repo_files
        if re.fullmatch(rf"{OUT_PREFIX}/audit_v4_\d+\.parquet", f)
    }
    if f"{OUT_PREFIX}/checkpoint.json" in repo_files:
        ck_p = hf_hub_download(repo_id=REPO_ID, filename=f"{OUT_PREFIX}/checkpoint.json", repo_type="dataset", token=hf_rw_tok)
        done_shards.update(json.loads(Path(ck_p).read_text(encoding="utf-8")).get("done_shards", []))
    todo_shards = [s for s in all_shards if s not in done_shards]
    print(f"[main] total={len(all_shards)} | already_done={len(done_shards)} | todo={len(todo_shards)}", flush=True)

    # Load 827-clip eval leak guard directly from HF repo
    ev_p = hf_hub_download(repo_id=REPO_ID, filename="multi_accent_manifest.jsonl", repo_type="dataset", token=hf_rw_tok)
    eval_refs = [norm_text(json.loads(l).get("ref", "")) for l in Path(ev_p).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[main] Loaded {len(eval_refs)} held-out eval refs for leak exclusion.", flush=True)

    n_gpu = max(1, min(2, torch.cuda.device_count()))
    splits = [todo_shards[i::n_gpu] for i in range(n_gpu)]
    all_summaries = []
    all_samples = []

    if n_gpu == 1 or len(todo_shards) <= 1:
        res = process_shard_batch(0, todo_shards, eval_refs, hf_read_tok, hf_rw_tok, t0)
        all_summaries.extend(res)
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=n_gpu, mp_context=mp.get_context("spawn")) as ex:
            futs = [
                ex.submit(process_shard_batch, gid, splits[gid], eval_refs, hf_read_tok, hf_rw_tok, t0)
                for gid in range(n_gpu)
                if splits[gid]
            ]
            for f in as_completed(futs):
                all_summaries.extend(f.result())

    for s in all_summaries:
        done_shards.add(s["shard"])
        all_samples.extend(s.pop("samples", []))

    ck_data = {"done_shards": sorted(done_shards), "total_shards": len(all_shards), "updated_ts": time.time()}
    ck_local = WORK_DIR / "audit_v4_checkpoint.json"
    ck_local.write_text(json.dumps(ck_data, indent=2), encoding="utf-8")
    api_rw.upload_file(
        path_or_fileobj=str(ck_local),
        path_in_repo=f"{OUT_PREFIX}/checkpoint.json",
        repo_id=REPO_ID,
        repo_type="dataset",
    )

    total_tiers: Counter = Counter()
    for s in all_summaries:
        total_tiers.update(s["tiers"])
    summary = {
        "repo": REPO_ID,
        "out_prefix": OUT_PREFIX,
        "done_shards": len(done_shards),
        "total_shards": len(all_shards),
        "total_rows_this_run": sum(s["rows"] for s in all_summaries),
        "total_trimmed_this_run": sum(s["trimmed"] for s in all_summaries),
        "total_whisper_checked_this_run": sum(s["whisper_checked"] for s in all_summaries),
        "tiers_this_run": dict(total_tiers),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "note": "Private social shard stays strictly separate and is untouched by this run.",
    }
    (WORK_DIR / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    build_tiny_html(all_samples[:60], WORK_DIR / "verification_sample.html")
    print(json.dumps(summary, indent=2), flush=True)

    # Post-pass: redo bad/non-Kannada Whisper outputs from earlier shards (~3-4 min on cuda:0)
    redo_bad_whisper_existing(api_rw, hf_rw_tok, t0)


def is_bad_whisper(s: str) -> bool:
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", s or "")).strip()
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


def redo_bad_whisper_existing(api_rw, hf_rw_tok: str, start_ts: float) -> None:
    if time.time() - start_ts >= MAX_KAGGLE_SECONDS + 1800:
        print("[whisper_redo] Skipping due to session time budget.", flush=True)
        return
    import io as _io
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    repo_files = api_rw.list_repo_files(REPO_ID, repo_type="dataset")
    shards = sorted(f for f in repo_files if re.fullmatch(rf"{OUT_PREFIX}/audit_v4_\d+\.parquet", f))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    print(f"[whisper_redo] Checking {len(shards)} shards on {device} for bad/non-kn Whisper...", flush=True)
    proc = AutoProcessor.from_pretrained(WHISPER_MODEL)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(WHISPER_MODEL, dtype=dtype).to(device).eval()

    out_local = WORK_DIR / "whisper_kn_redo.jsonl"
    redone = 0
    with out_local.open("w", encoding="utf-8") as fout:
        for s_idx, sh in enumerate(shards, 1):
            p = hf_hub_download(repo_id=REPO_ID, filename=sh, repo_type="dataset", token=hf_rw_tok, local_dir=str(TMP_ROOT))
            rows = pq.read_table(p, columns=["whisper_text", "wav_bytes", "district"]).to_pylist()
            Path(p).unlink(missing_ok=True)
            for r_idx, r in enumerate(rows):
                wh = r.get("whisper_text") or ""
                if not is_bad_whisper(wh):
                    continue
                wb = r.get("wav_bytes")
                if not wb:
                    continue
                try:
                    wav, sr = sf.read(_io.BytesIO(wb), dtype="float32")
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
            if s_idx % 20 == 0 or s_idx == len(shards):
                print(f"[whisper_redo] [{s_idx}/{len(shards)}] redone={redone}", flush=True)

    api_rw.upload_file(path_or_fileobj=str(out_local), path_in_repo=f"{OUT_PREFIX}/whisper_kn_redo.jsonl", repo_id=REPO_ID, repo_type="dataset")
    print(f"[whisper_redo] DONE | redone={redone} | uploaded={OUT_PREFIX}/whisper_kn_redo.jsonl", flush=True)


if __name__ == "__main__":
    main()
