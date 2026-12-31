#!/usr/bin/env python3
"""Kaggle 2x T4 GPU Multi-Teacher, AST AudioSet, Silero VAD, Prosody & Anchor Worker.

100% Commercial-Safe Open Models (ZERO CC-BY-NC, Native PyTorch CUDA 13 on 2x T4):
  - GPU 0: `openai/whisper-large-v3-turbo` (MIT, PyTorch float16 SDPA batched)
  - GPU 1: `vasista22/whisper-kannada-small` (Apache-2.0) + `MIT/ast-finetuned-audioset-10-10-0.4593` + `ECAPA-TDNN`
  - CPU: `snakers4/silero-vad` (MIT) + 80 Hz HPF + SNR/flatness/clipping + `librosa.yin`
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

START_TS = time.time()
MAX_RUNTIME_SEC = int(11.3 * 3600)
WORK = Path("/kaggle/working")
OUT_JSONL_GZ = WORK / "gpu_teachers.jsonl.gz"
OUT_EMB_NPZ = WORK / "speaker_embeddings.npz"
INPUT_DIR = Path("/kaggle/input/mallige-kn-input-shards")

SINGING_KEYS = ("singing", "male singing", "female singing", "child singing", "song", "humming", "chant", "choir", "opera")
MEME_SFX_KEYS = ("duck", "quack", "drum", "explosion", "laughter", "screaming", "sound effect", "beep", "applause", "music", "siren")


def install_deps() -> None:
    subprocess.run(
        [
            "pip", "install", "-q",
            "huggingface_hub", "transformers", "accelerate", "polars", "scipy", "librosa", "speechbrain",
        ],
        check=True,
    )


def acoustic_gate(arr: np.ndarray, sr: int = 16000) -> tuple[bool, np.ndarray, dict]:
    """80 Hz HPF + SNR, flatness, clipping & steady-pitch singing diagnostics."""
    import librosa
    from scipy.signal import butter, sosfiltfilt

    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    arr = arr.astype(np.float32)
    arr = arr - float(np.mean(arr))
    dur = len(arr) / float(sr)
    if dur < 1.2 or dur > 15.0 or len(arr) < 400:
        return False, arr, {"reason": "dur"}
    sos = butter(4, 80.0 / (0.5 * sr), btype="highpass", output="sos")
    arr = sosfiltfilt(sos, arr).astype(np.float32)
    clip_pct = float(np.mean(np.abs(arr) >= 0.995))
    if clip_pct >= 0.005:
        return False, arr, {"reason": "clip", "clip_pct": clip_pct}

    hop, flen = 160, 400
    n_frames = 1 + max(0, (len(arr) - flen) // hop)
    if n_frames < 5:
        return False, arr, {"reason": "short_frames"}
    idx = np.arange(flen)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = arr[idx]
    rms = np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-8
    snr_db = float(20.0 * np.log10(np.percentile(rms, 90) / max(float(np.percentile(rms, 10)), 1e-8)))
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-10
    flatness = float(np.median(np.exp(np.mean(np.log(spec), axis=1)) / np.mean(spec, axis=1)))

    # Pitch steadiness in semitones (catches singing / sustained vowels)
    try:
        f0 = librosa.yin(arr, fmin=65, fmax=550, sr=sr, frame_length=1024, hop_length=256)
        voiced = f0[(f0 > 70) & (f0 < 520)]
        pitch_std_st = float(np.std(12.0 * np.log2(voiced / 100.0))) if voiced.size >= 8 else -1.0
    except Exception:
        pitch_std_st = -1.0

    metrics = {
        "snr_db": round(snr_db, 2),
        "flatness": round(flatness, 3),
        "clip_pct": round(clip_pct, 4),
        "pitch_std_st": round(pitch_std_st, 2),
        "dur": round(dur, 3),
    }
    if snr_db < 8.0:
        return False, arr, {"reason": "low_snr", **metrics}
    if flatness >= 0.42:
        return False, arr, {"reason": "flatness", **metrics}
    return True, arr, metrics


def score_ast_events(arr: np.ndarray, ast_fe, ast_model, device: str) -> dict:
    """Sliding 10s-window / 5s-hop AudioSet classification (speech, singing, music, sfx)."""
    sr = 16000
    win, hop = 10 * sr, 5 * sr
    chunks = [arr[i : i + win] for i in range(0, max(1, len(arr) - win + 1), hop)] or [arr]
    id2label = ast_model.config.id2label
    speech_p = sing_p = music_p = sfx_p = 0.0
    top_counts: dict[str, float] = {}
    for ch in chunks[:4]:
        inp = ast_fe(ch, sampling_rate=sr, return_tensors="pt")
        pv = inp["input_values"].to(device)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=("cuda" in device)):
            probs = torch.softmax(ast_model(pv).logits[0], dim=-1).float().cpu().numpy()
        for idx, p in enumerate(probs):
            lbl = str(id2label[idx]).lower()
            top_counts[lbl] = max(top_counts.get(lbl, 0.0), float(p))
            if "speech" in lbl:
                speech_p = max(speech_p, float(p))
            if any(k in lbl for k in SINGING_KEYS):
                sing_p = max(sing_p, float(p))
            if "music" in lbl:
                music_p = max(music_p, float(p))
            if any(k in lbl for k in MEME_SFX_KEYS):
                sfx_p = max(sfx_p, float(p))
    top3 = [k for k, _ in sorted(top_counts.items(), key=lambda kv: -kv[1])[:3]]
    return {
        "speech_prob": round(speech_p, 3),
        "singing_prob": round(sing_p, 3),
        "music_prob": round(music_p, 3),
        "sfx_prob": round(sfx_p, 3),
        "top3_labels": top3,
    }


def score_silero_vad(arr: np.ndarray, vad_model) -> float:
    if hasattr(vad_model, "reset_states"):
        vad_model.reset_states()
    sr, win = 16000, 512
    speech_wins = 0
    total_wins = max(1, len(arr) // win)
    for i in range(0, len(arr) - win + 1, win):
        p = float(vad_model(torch.from_numpy(arr[i : i + win]), sr).item())
        if p >= 0.45:
            speech_wins += 1
    return round(speech_wins / total_wins, 3)


def load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["clip_id"])
    except Exception:
        pass
    return done


def _get_hf_token() -> str:
    try:
        from kaggle_secrets import UserSecretsClient

        for key in ("HF_TOKEN_II", "HF_TOKEN"):
            try:
                tok = (UserSecretsClient().get_secret(key) or "").strip()
                if tok:
                    return tok
            except Exception:
                pass
    except Exception:
        pass
    import os

    return (os.environ.get("HF_TOKEN_II") or os.environ.get("HF_TOKEN") or "").strip()


def _decode_audio_to_16k(raw: bytes, sf_mod, resample_poly_fn):
    arr, sr = sf_mod.read(io.BytesIO(raw), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != 16000:
        g = int(np.gcd(sr, 16000))
        arr = resample_poly_fn(arr, 16000 // g, sr // g).astype(np.float32)
    return arr


def iter_input_clips(
    already_done: set[str],
    yodas_shards: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18),
    max_yodas: int = 12000,
    max_rasa_train: int = 6000,
):
    import hashlib
    import polars as pl
    from huggingface_hub import HfApi, hf_hub_download
    from scipy.signal import resample_poly

    if INPUT_DIR.exists():
        for pf in sorted(INPUT_DIR.glob("*.parquet")):
            df = pl.read_parquet(pf)
            for row in df.iter_rows(named=True):
                cid = str(row.get("clip_id") or "")
                src = str(row.get("source") or "")
                dist = str(row.get("district") or "")
                if not cid or cid in already_done:
                    continue
                if src in ("youtube_region", "scrape_audio") or dist.startswith("Creator:"):
                    continue
                raw = row.get("wav_bytes")
                if not raw:
                    continue
                try:
                    arr = _decode_audio_to_16k(raw, sf, resample_poly)
                except Exception:
                    continue
                yield cid, src, dist, str(row.get("text") or ""), arr

    hf_tok = _get_hf_token()
    if hf_tok:
        api = HfApi(token=hf_tok)
        # 1. Existing master dataset (final_dataset_v4) from private HF repo (excluding social scrapes)
        try:
            files = sorted(f for f in api.list_repo_files("nithyanandagowda/mathadu-mallige-kannada-shards-v2", repo_type="dataset") if f.startswith("final_dataset_v4/final_v4_") and f.endswith(".parquet"))
            for rel in files:
                if (time.time() - START_TS) >= MAX_RUNTIME_SEC - 1800:
                    break
                p = Path(hf_hub_download("nithyanandagowda/mathadu-mallige-kannada-shards-v2", rel, repo_type="dataset", token=hf_tok))
                df = pl.read_parquet(p)
                for row in df.iter_rows(named=True):
                    src = str(row.get("source") or "")
                    dist = str(row.get("district") or row.get("region_label") or "")
                    if src in ("youtube_region", "scrape_audio") or dist.startswith("Creator:"):
                        continue
                    raw = row.get("wav_bytes")
                    if not raw:
                        continue
                    md5 = str(row.get("audio_md5") or hashlib.md5(raw).hexdigest())
                    cid = str(row.get("clip_id") or f"v3b_{md5[:16]}")
                    if cid in already_done:
                        continue
                    try:
                        arr = _decode_audio_to_16k(raw, sf, resample_poly)
                    except Exception:
                        continue
                    yield cid, src, dist, str(row.get("text") or ""), arr
                p.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[warn] HF final_dataset_v4 stream skipped: {exc}", flush=True)

        # 2. ai4bharat/Rasa Kannada (CC-BY-4.0) real human studio emotional speech
        try:
            rasa_files = sorted(f for f in api.list_repo_files("ai4bharat/Rasa", repo_type="dataset") if f.startswith("Kannada/train-") and f.endswith(".parquet"))
            rasa_seen = 0
            for rel in rasa_files[:14]:
                if rasa_seen >= max_rasa_train or (time.time() - START_TS) >= MAX_RUNTIME_SEC - 1200:
                    break
                p = Path(hf_hub_download("ai4bharat/Rasa", rel, repo_type="dataset", token=hf_tok))
                df = pl.read_parquet(p)
                for idx_r, row in enumerate(df.iter_rows(named=True)):
                    if rasa_seen >= max_rasa_train:
                        break
                    aud = row.get("audio") or {}
                    raw = aud.get("bytes") if isinstance(aud, dict) else None
                    if not raw and isinstance(aud, dict) and aud.get("path") and Path(aud["path"]).exists():
                        raw = Path(aud["path"]).read_bytes()
                    txt = str(row.get("text") or "").strip()
                    st = str(row.get("style") or "CONV").strip()
                    if not raw or len(txt) < 5:
                        continue
                    md5 = hashlib.md5(raw).hexdigest()
                    cid = f"rasa_kn_{st.lower().replace(' ', '_')}_{md5[:12]}"
                    if cid in already_done:
                        continue
                    try:
                        arr = _decode_audio_to_16k(raw, sf, resample_poly)
                    except Exception:
                        continue
                    rasa_seen += 1
                    yield cid, "ai4bharat_rasa", f"Expressive_{st}", txt, arr
                p.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[warn] ai4bharat/Rasa stream skipped: {exc}", flush=True)

    tmp_dir = WORK / "tmp_yodas_stream"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    y_cnt = 0
    for sid in yodas_shards:
        if y_cnt >= max_yodas:
            break
        url = f"https://huggingface.co/datasets/espnet/yodas3/resolve/main/data/kn/audio/{sid:04d}.tar"
        for attempt in range(1, 4):
            meta_by_id: dict[str, dict] = {}
            try:
                with urllib.request.urlopen(url, timeout=120) as resp:
                    with tarfile.open(fileobj=resp, mode="r|") as tf:
                        for member in tf:
                            if y_cnt >= max_yodas:
                                break
                            if member.name.endswith(".json"):
                                meta_by_id[Path(member.name).stem] = json.loads(tf.extractfile(member).read().decode("utf-8"))
                            elif member.name.endswith((".webm", ".opus", ".m4a", ".mp3", ".wav")):
                                stem = Path(member.name).stem
                                meta = meta_by_id.pop(stem, None)
                                if not meta:
                                    continue
                                fobj = tf.extractfile(member)
                                if fobj is None:
                                    continue
                                src_f = tmp_dir / Path(member.name).name
                                src_f.write_bytes(fobj.read())
                                try:
                                    prev_end = -1
                                    for i, seg in enumerate(meta.get("transcript") or []):
                                        if y_cnt >= max_yodas:
                                            break
                                        cid = f"yodas3_kn_{stem[:12]}_{i:02d}"
                                        if cid in already_done:
                                            continue
                                        st_base = int(seg.get("start") or 0)
                                        txt = (seg.get("text") or "").replace(">>", " ").strip()
                                        words = seg.get("words") or []
                                        if words:
                                            st = max(0, st_base + int(words[0].get("t") or 0) - 100)
                                            end = st_base + int(words[-1].get("t") or 0) + 550
                                            dur_ms = end - st
                                        else:
                                            st, dur_ms = st_base, int(seg.get("duration") or 0)
                                        if st < prev_end or dur_ms < 1500 or dur_ms > 14000 or len(txt) < 6:
                                            continue
                                        prev_end = st + dur_ms + 150
                                        wav_out = tmp_dir / f"{cid}.wav"
                                        r = subprocess.run(
                                            [
                                                "ffmpeg", "-y", "-loglevel", "error",
                                                "-ss", f"{st/1000.0:.3f}", "-t", f"{dur_ms/1000.0:.3f}",
                                                "-i", str(src_f), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_out),
                                            ],
                                            capture_output=True,
                                        )
                                        if r.returncode == 0 and wav_out.exists():
                                            try:
                                                arr, _ = sf.read(wav_out, dtype="float32")
                                                y_cnt += 1
                                                yield cid, "yodas3", f"yodas_vid:{stem[:12]}", txt, arr
                                            except Exception:
                                                pass
                                            finally:
                                                wav_out.unlink(missing_ok=True)
                                finally:
                                    src_f.unlink(missing_ok=True)
                break
            except (tarfile.TarError, OSError) as exc:
                print(f"[warn] yodas3 shard {sid:04d} attempt {attempt}/3 error: {exc}", flush=True)


def main() -> None:
    install_deps()
    import torchaudio
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]
    from transformers import ASTFeatureExtractor, ASTForAudioClassification, WhisperForConditionalGeneration, WhisperProcessor

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev0 = "cuda:0" if n_gpus >= 1 else "cpu"
    dev1 = "cuda:1" if n_gpus >= 2 else dev0
    dtype0 = torch.float16 if n_gpus >= 1 else torch.float32
    dtype1 = torch.float16 if n_gpus >= 1 else torch.float32
    print(f"GPU Teacher devices: dev0={dev0}, dev1={dev1} (GPUs={n_gpus})", flush=True)

    # GPU 0: batched PyTorch Whisper-v3-turbo (MIT, zero ctranslate2 cublas12 mismatch)
    turbo_proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo")
    turbo_model = WhisperForConditionalGeneration.from_pretrained(
        "openai/whisper-large-v3-turbo", torch_dtype=dtype0, attn_implementation="sdpa"
    ).to(dev0).eval()
    turbo_model.generation_config.forced_decoder_ids = None

    # GPU 1 (or GPU 0 if single-GPU): Kannada Whisper + AST AudioSet + ECAPA-TDNN
    kn_w_proc = WhisperProcessor.from_pretrained("vasista22/whisper-kannada-small")
    kn_w_model = WhisperForConditionalGeneration.from_pretrained(
        "vasista22/whisper-kannada-small", torch_dtype=dtype1
    ).to(dev1).eval()
    kn_forced_ids = kn_w_proc.get_decoder_prompt_ids(language="kn", task="transcribe")
    kn_w_model.config.forced_decoder_ids = kn_forced_ids
    kn_w_model.generation_config.forced_decoder_ids = kn_forced_ids

    ast_fe = ASTFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
    ast_model = ASTForAudioClassification.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593").to(dev1).eval()

    vad_model, _ = torch.hub.load(repo_or_dir="snakers4/silero-vad", model="silero_vad", trust_repo=True)
    vad_model.eval()

    ecapa = None
    try:
        from speechbrain.inference.speaker import EncoderClassifier

        ecapa = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": dev1},
        )
    except Exception as exc:
        print(f"[warn] ECAPA-TDNN load skipped cleanly: {exc}", flush=True)

    done_ids = load_done_ids(OUT_JSONL_GZ)
    print(f"Resuming with {len(done_ids)} clips already done.", flush=True)
    anchor_embs: dict[str, np.ndarray] = {}
    embeddings: dict[str, np.ndarray] = {}
    processed = 0
    BATCH_SZ = 12

    def _run_turbo_batch(arrs: list[np.ndarray]) -> list[tuple[str, str]]:
        feats = turbo_proc(arrs, sampling_rate=16000, return_tensors="pt").input_features.to(device=dev0, dtype=dtype0)
        with torch.no_grad():
            try:
                gids = turbo_model.generate(feats, task="transcribe", max_new_tokens=220)
            except Exception:
                gids = turbo_model.generate(feats, language="kn", task="transcribe", max_new_tokens=220)
        txts = turbo_proc.batch_decode(gids, skip_special_tokens=True)
        out = []
        for idx, t in enumerate(txts):
            lang_tok = turbo_proc.tokenizer.decode([int(gids[idx, 1])], skip_special_tokens=False) if gids.shape[1] > 1 else ""
            lang = lang_tok.replace("<|", "").replace("|>", "").strip() or "kn"
            out.append((t.strip(), lang))
        return out

    def _run_kn_aux_batch(items: list[dict]) -> list[dict]:
        arrs = [x["clean_arr"] for x in items]
        feats = kn_w_proc(arrs, sampling_rate=16000, return_tensors="pt").input_features.to(device=dev1, dtype=dtype1)
        with torch.no_grad():
            gids = kn_w_model.generate(feats, max_new_tokens=220)
        kn_txts = kn_w_proc.batch_decode(gids, skip_special_tokens=True)
        res = []
        for item, h_kn in zip(items, kn_txts):
            clean_arr = item["clean_arr"]
            ast_scores = score_ast_events(clean_arr, ast_fe, ast_model, dev1)
            emb_norm = None
            if ecapa is not None:
                with torch.no_grad():
                    wav_t = torch.from_numpy(clean_arr).unsqueeze(0).to(dev1)
                    emb = np.nan_to_num(ecapa.encode_batch(wav_t).squeeze().float().cpu().numpy(), nan=0.0)
                emb_norm = emb / (np.linalg.norm(emb) + 1e-8)
            res.append({"hyp_mms": h_kn.strip(), "ast": ast_scores, "emb_norm": emb_norm})
        return res

    def _flush_batch(batch_items: list[dict], gz_f) -> None:
        nonlocal processed
        if not batch_items:
            return
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_turbo = pool.submit(_run_turbo_batch, [x["clean_arr"] for x in batch_items])
            f_aux = pool.submit(_run_kn_aux_batch, batch_items)
            turbo_res = f_turbo.result()
            aux_res = f_aux.result()

        for item, (hyp_turbo, w_lang), aux in zip(batch_items, turbo_res, aux_res):
            cid, src, dist, norm_ref = item["cid"], item["src"], item["dist"], item["norm_ref"]
            vad_ratio, metrics = item["vad_ratio"], item["metrics"]
            ast_scores = aux["ast"]
            reasons: list[str] = []
            if vad_ratio < 0.25:
                reasons.append("low_vad_speech")
            if ast_scores["singing_prob"] >= 0.45:
                reasons.append("singing_detected")
            if ast_scores["sfx_prob"] >= 0.45 and ast_scores["speech_prob"] < 0.30:
                reasons.append("heavy_music_or_sfx")
            tier = "QUARANTINE_BAD" if "low_vad_speech" in reasons else ("REVIEW_BORDERLINE" if reasons else "KEEP_CLEAN")

            anchor_sim = 0.0
            emb_norm = aux["emb_norm"]
            if emb_norm is not None:
                embeddings[cid] = emb_norm.astype(np.float16)
                if dist.startswith("yodas_vid:"):
                    vid = dist.split(":", 1)[1]
                    if vid not in anchor_embs:
                        anchor_embs[vid] = emb_norm
                        anchor_sim = 1.0
                    else:
                        anchor_sim = float(np.dot(emb_norm, anchor_embs[vid]))

            rec = {
                "clip_id": cid,
                "source": src,
                "district": dist,
                "norm_ref": norm_ref,
                "tier": tier,
                "reasons": reasons,
                "gate_ok": True,
                "vad_speech_ratio": vad_ratio,
                "ast": ast_scores,
                "metrics": metrics,
                "anchor_sim": round(anchor_sim, 4),
                "whisper_lang": w_lang,
                "whisper_lang_prob": 1.0 if w_lang == "kn" else 0.5,
                "hyp_whisper": hyp_turbo,
                "hyp_mms": aux["hyp_mms"],
            }
            gz_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            processed += 1

        gz_f.flush()
        if embeddings and (processed <= 24 or processed % 240 < BATCH_SZ):
            np.savez_compressed(OUT_EMB_NPZ, **embeddings)
        if processed <= 24 or processed % 240 < BATCH_SZ:
            print(f"[gpu_teachers] processed={processed} elapsed={time.time()-START_TS:.0f}s", flush=True)

    batch_buf: list[dict] = []
    with gzip.open(OUT_JSONL_GZ, "at", encoding="utf-8") as gz:
        for cid, src, dist, norm_ref, arr in iter_input_clips(done_ids):
            if (time.time() - START_TS) >= MAX_RUNTIME_SEC:
                print("Approaching 11.3h Kaggle safety limit — checkpointing & exiting cleanly.", flush=True)
                break

            ok, clean_arr, metrics = acoustic_gate(arr, 16000)
            if not ok:
                gz.write(json.dumps({"clip_id": cid, "tier": "QUARANTINE_BAD", "gate_ok": False, **metrics}, ensure_ascii=False) + "\n")
                continue

            vad_ratio = score_silero_vad(clean_arr, vad_model)
            batch_buf.append({"cid": cid, "src": src, "dist": dist, "norm_ref": norm_ref, "clean_arr": clean_arr, "vad_ratio": vad_ratio, "metrics": metrics})
            if len(batch_buf) >= BATCH_SZ:
                _flush_batch(batch_buf, gz)
                batch_buf.clear()

        if batch_buf:
            _flush_batch(batch_buf, gz)

    if embeddings:
        np.savez_compressed(OUT_EMB_NPZ, **embeddings)
    print(f"Finished GPU Teacher batch: newly processed={processed} -> {OUT_JSONL_GZ}")


if __name__ == "__main__":
    main()
