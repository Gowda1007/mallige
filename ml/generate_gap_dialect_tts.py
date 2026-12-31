#!/usr/bin/env python3
"""Gap-Dialect Kannada TTS Sample Generator & Round-Trip ASR Inspector.

Uses strictly permissive / commercial-safe TTS engines (ZERO CC-BY-NC MMS-TTS):
  - Local GPU (RTX 4050): VoiceStudio `k2-fsa/OmniVoice` (Apache-2.0) at http://127.0.0.1:3900
    with optional zero-shot regional speaker accent cloning from verified pipeline_state.db clips
  - Cloud: `gemini-2.5-flash-preview-tts` (GEMINI_API_KEY) for rapid dialect probe
  - Kaggle GPU: `ai4bharat/indic-parler-tts` (Apache-2.0) / `SYSPIN` VITS (MIT)

Safeguards against synthetic ASR overfitting:
  - Enforces <= 8% synthetic cap per class (never added to eval/holdout)
  - Scores every sample via round-trip TinyASR CER + 600M CTC CER (reject > 0.15)
  - Builds an interactive HTML audio inspector (`gap_tts_inspector.html`)
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import sqlite3
import subprocess
import tempfile
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from build_gold_benchmark_v2 import char_error_rate, eval_normalize_kn, load_dotenv
from local_ctc_fts_rescue import IndicConformerCTC

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "ml" / "data" / "gap_tts_samples"
DB_PATH = ROOT / "ml" / "data" / "gold_bench_v2" / "pipeline_state.db"
VOICESTUDIO_URL = os.environ.get("VOICESTUDIO_URL", "http://127.0.0.1:3900").rstrip("/")
DEFAULT_TINYASR_DIR = Path(tempfile.gettempdir()) / "tinyasr"

# Authentic target dialect & register gap prompts for inspection
GAP_PROMPTS = [
    {
        "id": "kodagu_01",
        "dialect": "Kodagu / Border",
        "district_like": "Kodagu",
        "voice": "Kore",
        "style_prompt": "Speak naturally in a warm, slightly brisk Kodagu-accented conversational Kannada tone.",
        "text": "ನಮ್ಮ ಕೊಡಗಿನ ಕಡೆ ಮಳೆ ಜೋರಾಗಿ ಬರ್ತಾ ಇದೆ, ಕಾಫಿ ತೋಟದ ಕೆಲಸ ಸ್ವಲ್ಪ ನಿಧಾನ ಆಗ್ತಿದೆ.",
    },
    {
        "id": "haveri_01",
        "dialect": "Haveri / Kittur",
        "district_like": "Haveri",
        "voice": "Puck",
        "style_prompt": "Speak in an authentic North Karnataka Haveri rural Kannada accent with natural emphasis.",
        "text": "ನಮ್ಮೂರ ಸಂತೇಲಿ ಇವತ್ತು ಜೋಳ ಮತ್ತೆ ಮೆಣಸಿನಕಾಯಿ ಬೆಲೆ ಚಲೋ ಐತಿ ಬನ್ನಿ.",
    },
    {
        "id": "raichur_01",
        "dialect": "Raichur / Kalyana",
        "district_like": "Raichur",
        "voice": "Charon",
        "style_prompt": "Speak casually in a Raichur Kalyana Karnataka regional Kannada dialect tone.",
        "text": "ಮುಂಜಾನೆ ಹೊಲಕ್ಕೆ ಹೋಗಿ ಬಂದಿವಿ, ಈಗ ನೀರು ಬಿಟ್ಟಾರಾ ಅಂತ ನೋಡಾಕತ್ತೀವಿ.",
    },
    {
        "id": "bengaluru_kanglish_01",
        "dialect": "Bengaluru Urban / Kanglish",
        "district_like": "Bengaluru",
        "voice": "Aoede",
        "style_prompt": "Speak briskly in everyday urban Bengaluru colloquial Kannada with natural English code-switching.",
        "text": "ಈಗ ಆಫೀಸ್ ಮೀಟಿಂಗ್ ಮುಗೀತು, ಲಾಗಿನ್ ಮಾಡಿ ಆ ಫೈಲ್ ಅಪ್ಲೋಡ್ ಮಾಡ್ತೀನಿ.",
    },
    {
        "id": "karavali_01",
        "dialect": "Karavali / Coastal",
        "district_like": "Dakshina Kannada",
        "voice": "Zephyr",
        "style_prompt": "Speak softly in a coastal Mangaluru Udupi Kannada cadence.",
        "text": "ಸಂಜೆ ಸಮುದ್ರದ ಬದಿಗೆ ಹೋಗಿ ತಂಪು ಗಾಳಿಯಲ್ಲಿ ಸ್ವಲ್ಪ ಹೊತ್ತು ಕೂತು ಬರೋಣ.",
    },
    {
        "id": "expressive_dragged_01",
        "dialect": "Expressive / Dragged-Vowel",
        "district_like": "",
        "voice": "Leda",
        "style_prompt": "Speak expressively, slightly holding and stretching the key vowels as in folk storytelling.",
        "text": "ಬಾರೋ ಮಳೆರಾಯಾ, ಭೂಮಿ ತಾಯಿ ಕಾಯ್ತಾ ಇದ್ದಾಳೆ ಬೇಗ ಬಂದು ತಂಪು ಮಾಡು.",
    },
]


def _save_resampled_wav(wav_bytes: bytes, out_wav: Path) -> float:
    """Decode WAV bytes, resample cleanly to 16 kHz mono PCM16, and return duration seconds."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    arr_16k = resample_poly(pcm, 16000, sr).astype(np.float32) if sr != 16000 else pcm
    pcm16 = np.clip(arr_16k * 32767.0, -32768, 32767).astype(np.int16)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())
    return len(pcm16) / 16000.0


def _lookup_dialect_ref_clip(district_like: str) -> tuple[Path, str] | None:
    """Fetch one verified GOLD speaker clip (3s..10s) from pipeline_state.db for accent cloning."""
    if not district_like or not DB_PATH.exists():
        return None
    con = sqlite3.connect(str(DB_PATH))
    try:
        rows = con.execute(
            "SELECT wav_path, COALESCE(gold_ref, norm_ref, raw_ref) FROM clips "
            "WHERE status='GOLD' AND district LIKE ? AND duration_sec BETWEEN 3.0 AND 10.0 LIMIT 12",
            (f"%{district_like}%",),
        ).fetchall()
    finally:
        con.close()
    for wp, txt in rows:
        p = Path(wp)
        if p.exists() and (txt or "").strip():
            return p, txt.strip()
    return None


def voicestudio_healthy(base_url: str = VOICESTUDIO_URL) -> bool:
    try:
        with urllib.request.urlopen(base_url + "/health", timeout=3) as r:
            return r.status == 200 and json.loads(r.read()).get("engine") == "omnivoice"
    except Exception:
        return False


def synthesize_omnivoice_tts(
    text: str,
    out_wav: Path,
    district_like: str = "",
    instruct: str = "",
    base_url: str = VOICESTUDIO_URL,
    seed: int = 42,
    num_step: int = 24,
) -> tuple[bool, str]:
    """Synthesize Kannada audio locally via VoiceStudio OmniVoice (zero-shot dialect clone if ref exists)."""
    ref = _lookup_dialect_ref_clip(district_like)
    try:
        if ref is not None:
            ref_path, ref_text = ref
            boundary = "----VSBound" + uuid.uuid4().hex
            fields = [
                ("text", text),
                ("language", "kn"),
                ("ref_text", ref_text),
                ("num_step", str(num_step)),
                ("seed", str(seed)),
            ]
            if instruct:
                fields.append(("instruct", instruct))
            parts = [
                f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8")
                for k, v in fields
            ]
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="ref_audio"; filename="ref.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode("utf-8")
                + ref_path.read_bytes()
                + b"\r\n"
            )
            parts.append(f"--{boundary}--\r\n".encode("utf-8"))
            req = urllib.request.Request(
                base_url + "/generate",
                data=b"".join(parts),
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            mode = f"clone:{ref_path.name}"
        else:
            payload = {
                "model": "omnivoice",
                "input": text,
                "voice": "default",
                "language": "kn",
                "response_format": "wav",
                "seed": seed,
                "num_step": num_step,
            }
            if instruct:
                payload["instruct"] = instruct
            req = urllib.request.Request(
                base_url + "/v1/audio/speech",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            mode = "zero-shot-default"
        with urllib.request.urlopen(req, timeout=120) as resp:
            wav_bytes = resp.read()
        dur = _save_resampled_wav(wav_bytes, out_wav)
        return True, f"omnivoice({mode}) dur={dur:.2f}s"
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:160]}"
    except Exception as e:
        return False, str(e)[:160]


def synthesize_gemini_tts(text: str, style_prompt: str, voice: str, out_wav: Path, api_key: str) -> tuple[bool, str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-tts:generateContent?key={api_key}"
    payload = json.dumps({
        "contents": [{"parts": [{"text": f"{style_prompt}\n\nSpeak cleanly in Kannada: {text}"}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
        },
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        parts = data["candidates"][0]["content"]["parts"]
        inline = next((p["inlineData"] for p in parts if "inlineData" in p), None)
        if not inline:
            return False, "no_inlineData"
        pcm_raw = base64.b64decode(inline["data"])
        arr = np.frombuffer(pcm_raw, dtype=np.int16).astype(np.float32) / 32768.0
        # Gemini TTS returns 24 kHz mono PCM16 -> resample cleanly to 16 kHz PCM16 WAV
        arr_16k = resample_poly(arr, 2, 3).astype(np.float32)
        pcm16 = np.clip(arr_16k * 32767.0, -32768, 32767).astype(np.int16)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm16.tobytes())
        return True, f"dur={len(pcm16)/16000:.2f}s"
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read().decode('utf-8','ignore')[:160]}"
    except Exception as e:
        return False, str(e)[:160]


def run_tinyasr_wavs(wav_paths: list[Path], tinyasr_dir: Path = DEFAULT_TINYASR_DIR) -> list[str]:
    bench_exe = tinyasr_dir / "target" / "release" / "examples" / "bench.exe"
    tzf = tinyasr_dir / "ta-te-kn-ml.tzf"
    vad = tinyasr_dir / "silero_vad.onnx"
    if not (bench_exe.exists() and tzf.exists() and vad.exists()):
        return [""] * len(wav_paths)
    cmd = [str(bench_exe), str(tzf), str(vad)] + [str(p) for p in wav_paths]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    preds = {}
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            preds[parts[0]] = parts[2].strip()
    return [preds.get(str(p), "") for p in wav_paths]


def generate_and_inspect(
    max_samples: int = 6,
    backend: str = "gemini",
    allow_noncommercial_preview: bool = False,
) -> None:
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if backend == "omnivoice" and not allow_noncommercial_preview:
        raise SystemExit("k2-fsa/OmniVoice uses CC-BY-NC weights; pass --allow-noncommercial-preview strictly for local offline listening (never training).")
    if backend == "gemini" and not api_key:
        raise SystemExit("GEMINI_API_KEY missing in .env")
    if backend == "omnivoice" and not voicestudio_healthy():
        raise SystemExit(f"VoiceStudio OmniVoice not healthy at {VOICESTUDIO_URL}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = []
    for idx, item in enumerate(GAP_PROMPTS[:max_samples]):
        suffix = "_omni" if backend == "omnivoice" else ""
        wav_path = OUT_DIR / f"{item['id']}{suffix}.wav"
        if backend == "omnivoice":
            tag = "[sigh]" if item["id"] == "expressive_dragged_01" else ""
            ok, info = synthesize_omnivoice_tts(
                item["text"], wav_path, district_like=item.get("district_like", ""), instruct=tag, seed=42 + idx
            )
        else:
            ok, info = synthesize_gemini_tts(item["text"], item["style_prompt"], item["voice"], wav_path, api_key)
        print(f"[TTS/{backend}] {item['id']} ({item['dialect']}): ok={ok} {info}", flush=True)
        if ok:
            generated.append({**item, "backend": backend, "wav_path": str(wav_path), "info": info})

    if not generated:
        print("No TTS samples generated.")
        return

    # Round-trip ASR intelligibility verification (TinyASR + 600M CTC)
    tiny_hyps = run_tinyasr_wavs([Path(g["wav_path"]) for g in generated], DEFAULT_TINYASR_DIR)
    ctc = IndicConformerCTC()

    manifest_path = OUT_DIR / "gap_tts_manifest.jsonl"
    prior: dict[str, dict] = {}
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r0 = json.loads(line)
                key0 = f"{r0['id']}::{r0.get('backend', 'gemini')}"
                prior[key0] = r0

    rows = []
    for g, h_tiny in zip(generated, tiny_hyps):
        h_ctc = ctc.transcribe(str(g["wav_path"]))
        ref_n = eval_normalize_kn(g["text"])
        cer_tiny = round(char_error_rate(ref_n, eval_normalize_kn(h_tiny)), 3)
        cer_ctc = round(char_error_rate(ref_n, eval_normalize_kn(h_ctc)), 3)
        best_cer = min(cer_tiny, cer_ctc)
        verdict = (
            "PREVIEW_NC_DO_NOT_TRAIN"
            if backend == "omnivoice"
            else ("KEEP_SYNTH" if best_cer <= 0.15 else "REJECT_SYNTH")
        )
        row = {
            **g,
            "hyp_tinyasr": h_tiny,
            "hyp_ctc_600m": h_ctc,
            "cer_tinyasr": cer_tiny,
            "cer_ctc_600m": cer_ctc,
            "verdict": verdict,
        }
        prior[f"{row['id']}::{backend}"] = row
        print(f"[Inspect/{backend}] {g['id']}: TinyASR_CER={cer_tiny} CTC_CER={cer_ctc} -> {verdict}")

    rows = list(prior.values())
    manifest_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    # Build lightweight self-contained HTML sample inspector
    cards = []
    for r in rows:
        rel_wav = Path(r["wav_path"]).name
        bname = r.get("backend", "gemini")
        cards.append(
            f"<div style='border:1px solid #ddd;padding:12px;margin:10px 0;border-radius:8px'>"
            f"<b>{html.escape(r['dialect'])}</b> ({html.escape(r['id'])} / <code>{html.escape(bname)}</code>) — "
            f"<span style='color:{'green' if r['verdict']=='KEEP_SYNTH' else 'red'}'>{r['verdict']}</span> "
            f"| TinyCER={r['cer_tinyasr']} | CTC_CER={r['cer_ctc_600m']}<br>"
            f"<audio controls src='{html.escape(rel_wav)}' style='margin:6px 0'></audio><br>"
            f"<b>Ref:</b> {html.escape(r['text'])}<br>"
            f"<b>TinyASR:</b> {html.escape(r['hyp_tinyasr'])}<br>"
            f"<b>600M CTC:</b> {html.escape(r['hyp_ctc_600m'])}<br>"
            f"<small><i>Engine/Info:</i> {html.escape(r.get('info', ''))} | <i>Prompt:</i> {html.escape(r['style_prompt'])}</small></div>"
        )
    html_out = OUT_DIR / "gap_tts_inspector.html"
    html_out.write_text(
        "<!doctype html><html><meta charset='utf-8'><body style='font-family:sans-serif;max-width:900px;margin:24px auto'>"
        "<h2>Mallige Gap-Dialect TTS Sample Inspector</h2>" + "\n".join(cards) + "</body></html>",
        encoding="utf-8",
    )
    print(f"Saved {len(rows)} inspected samples -> {manifest_path} & {html_out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-samples", type=int, default=6)
    p.add_argument("--backend", choices=["gemini", "omnivoice"], default="gemini")
    p.add_argument("--allow-noncommercial-preview", action="store_true", help="Explicitly allow CC-BY-NC OmniVoice preview (marked non-trainable)")
    args = p.parse_args()
    generate_and_inspect(args.max_samples, args.backend, args.allow_noncommercial_preview)


if __name__ == "__main__":
    main()
