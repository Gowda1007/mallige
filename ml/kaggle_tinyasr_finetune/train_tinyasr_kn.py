#!/usr/bin/env python3
"""Kaggle 2xT4 Zapformer-c6 (TinyASR) Kannada Dialect + BGM/SFX Fine-Tune & QAT Export.

Follows TelegramMessenger/TinyASR `train/finetune.sh` + `train/qat_and_export.sh`
starting from `checkpoints/float32/ta-te-kn-ml` (format TZF7, lang.2 = kn).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

WORK = Path("/kaggle/working/tinyasr_kn")
WORK.mkdir(parents=True, exist_ok=True)


def run(cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    subprocess.run(cmd, check=True, env=merged, cwd=str(cwd) if cwd else None)


def install_deps() -> Path:
    import re
    import torch

    run(["pip", "install", "-q", "huggingface_hub", "safetensors", "sentencepiece", "soundfile", "lhotse", "tensorboard", "kaldialign", "typeguard", "pypinyin", "cn2an", "jieba", "kaldiio", "num2words", "lilcom"])
    # Install CUDA k2 wheel matching Kaggle's exact PyTorch + CUDA build
    need_k2 = False
    try:
        import _k2  # noqa: F401
    except ImportError:
        need_k2 = True

    if need_k2:
        tv = torch.__version__.split("+")[0]
        cu = (torch.version.cuda or "12.4").strip()
        index_html = urllib.request.urlopen("https://k2-fsa.github.io/k2/cuda.html", timeout=30).read().decode("utf-8", errors="replace")
        # Prefer exact torch+cuda match for cp313; fall back to torch match
        m = re.findall(rf"href=[\"']([^\"']*cuda{re.escape(cu)}\.torch{re.escape(tv)}-cp313[^\"']+\.whl)[\"']", index_html)
        if not m:
            m = re.findall(rf"href=[\"']([^\"']*torch{re.escape(tv)}-cp313[^\"']+\.whl)[\"']", index_html)
        if m:
            whl_url = m[0] if m[0].startswith("http") else f"https://k2-fsa.github.io/k2/{m[0].lstrip('/')}"
            run(["pip", "install", "-q", "--force-reinstall", "--no-deps", whl_url])
        else:
            run(["pip", "install", "-q", "--force-reinstall", "k2", "-f", "https://k2-fsa.github.io/k2/cuda.html"])
        import _k2  # noqa: F401
        print("Verified _k2 CUDA import OK for torch", tv, "cuda", cu)

    icefall_dir = Path("/tmp/icefall")
    if not icefall_dir.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/k2-fsa/icefall.git", str(icefall_dir)])
        run(["pip", "install", "-q", "-e", str(icefall_dir), "--no-deps"])
    run(["python3", "-c", "import torch, k2, kaldialign, lhotse, icefall; print('All training imports OK:', torch.__version__, 'cuda:', torch.cuda.is_available())"])
    return icefall_dir


def download_tinyasr_assets() -> tuple[Path, Path, Path]:
    from huggingface_hub import snapshot_download

    hf_dir = Path(
        snapshot_download(
            repo_id="TelegramMessenger/TinyASR",
            allow_patterns=["train/**", "checkpoints/float32/ta-te-kn-ml/**"],
            local_dir=str(WORK / "tinyasr_hf"),
        )
    )
    train_dir = hf_dir / "train"
    ckpt_dir = hf_dir / "checkpoints" / "float32" / "ta-te-kn-ml"
    init_ckpt = next(ckpt_dir.glob("*.safetensors"), None) or next(ckpt_dir.glob("*.pt"))
    tok_dir = ckpt_dir / "tokenizer"
    if not tok_dir.exists():
        tok_dir = ckpt_dir
    return train_dir, init_ckpt, tok_dir


def build_yodas3_cuts(
    out_cuts: Path,
    lang: str = "kn",
    shards: tuple[int, ...] = (1, 2),
    max_clips: int = 1200,
    resample_8k: bool = False,
    overrides: dict[str, tuple[str, str]] | None = None,
) -> int:
    """Stream espnet/yodas3 (<lang>, CC-BY-4.0) into 16kHz WAVs + Lhotse CutSet using word timestamps."""
    from lhotse import CutSet, Recording, SupervisionSegment

    tag = f"{lang}{'_8k' if resample_8k else ''}"
    wav_dir = WORK / "wavs" / f"yodas3_{tag}"
    wav_dir.mkdir(parents=True, exist_ok=True)

    cuts = []
    tmp_dir = WORK / f"tmp_tar_{tag}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for shard_id in shards:
        if len(cuts) >= max_clips:
            break
        url = f"https://huggingface.co/datasets/espnet/yodas3/resolve/main/data/{lang}/audio/{shard_id:04d}.tar"
        for attempt in range(1, 4):
            if len(cuts) >= max_clips:
                break
            meta_by_id: dict[str, dict] = {}
            try:
                with urllib.request.urlopen(url, timeout=120) as resp:
                    with tarfile.open(fileobj=resp, mode="r|") as tf:
                        for member in tf:
                            if len(cuts) >= max_clips:
                                break
                            if member.name.endswith(".json"):
                                meta_by_id[Path(member.name).stem] = json.loads(tf.extractfile(member).read().decode("utf-8"))
                            elif member.name.endswith((".webm", ".opus", ".m4a", ".mp3", ".wav")):
                                stem = Path(member.name).stem
                                meta = meta_by_id.pop(stem, None)
                                if not meta:
                                    continue
                                src_file = tmp_dir / Path(member.name).name
                                fobj = tf.extractfile(member)
                                if fobj is None:
                                    continue
                                src_file.write_bytes(fobj.read())
                                segs = meta.get("transcript") or []
                                prev_end = -1
                                for seg_i, seg in enumerate(segs):
                                    if len(cuts) >= max_clips:
                                        break
                                    st_base = int(seg.get("start") or 0)
                                    txt = (seg.get("text") or "").replace(">>", " ").strip()
                                    words = seg.get("words") or []
                                    if words:
                                        st = max(0, st_base + int(words[0].get("t") or 0) - 100)
                                        end = st_base + int(words[-1].get("t") or 0) + 550
                                        if seg_i + 1 < len(segs):
                                            nxt_st = int(segs[seg_i + 1].get("start") or end)
                                            if nxt_st > st + 1500:
                                                end = min(end, nxt_st + 150)
                                        dur_ms = end - st
                                    else:
                                        st = st_base
                                        dur_ms = int(seg.get("duration") or 0)
                                    import re
                                    if st < prev_end or dur_ms < 1800 or dur_ms > 12000 or len(txt) < 6 or re.match(r"^[\u0CBE-\u0CCD]", txt) or not re.search(r"[\u0C80-\u0CFF]", txt):
                                        continue
                                    if any(m in txt for m in ("ಬ್ರೇಕಿಂಗ್ ನ್ಯೂಸ್", "ನಮಸ್ಕಾರ ವೀಕ್ಷಕರೇ", "ಪ್ರಮುಖ ಸುದ್ದಿಗಳು", "ನೇರ ಪ್ರಸಾರ")):
                                        continue
                                    if len(set(txt.split()) & {"ಕೆಲಿಯ", "ಕೆಲಿಯೆ", "ಮೇರೆ", "ಕರೆಂಗೆ", "ಬತಾಜಿ", "ಕ್ಯಾ", "ನಹಿ", "ಹೋಗಾ", "ಕರ್ನಾ"}) >= 2:
                                        continue
                                    prev_end = st + dur_ms + 150
                                    import random
                                    cid = f"yodas3_{tag}_{stem[:12]}_{seg_i:02d}"
                                    base_cid = f"yodas3_{lang}_{stem[:12]}_{seg_i:02d}"
                                    if overrides and base_cid in overrides and overrides[base_cid][0]:
                                        txt = overrides[base_cid][0].strip()
                                    wav_path = wav_dir / f"{cid}.wav"
                                    if wav_path.exists():
                                        continue
                                    gain_db = random.uniform(-12.0, 5.0)
                                    if resample_8k:
                                        af = ["-af", f"volume={gain_db:.1f}dB,aresample=8000,aresample=16000,highpass=f=250,lowpass=f=3600"]
                                    else:
                                        af = ["-af", f"volume={gain_db:.1f}dB"]
                                    r = subprocess.run(
                                        [
                                            "ffmpeg", "-y", "-loglevel", "error",
                                            "-ss", f"{st/1000.0:.3f}", "-t", f"{dur_ms/1000.0:.3f}",
                                            "-i", str(src_file), *af, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                                            str(wav_path),
                                        ],
                                        capture_output=True,
                                    )
                                    if r.returncode != 0 or not wav_path.exists():
                                        continue
                                    rec = Recording.from_file(wav_path, recording_id=cid)
                                    cut = rec.to_cut()
                                    cut.id = cid
                                    cut.supervisions = [
                                        SupervisionSegment(
                                            id=cid, recording_id=cid, start=0.0, duration=cut.duration,
                                            channel=0, text=txt, language=lang,
                                        )
                                    ]
                                    cuts.append(cut)
                                src_file.unlink(missing_ok=True)
                break
            except (tarfile.TarError, OSError) as exc:
                print(f"[warn] shard {shard_id:04d} attempt {attempt}/3 stream error: {exc}; keeping {len(cuts)} cuts", flush=True)
                if attempt == 3:
                    break
    shutil.rmtree(tmp_dir, ignore_errors=True)
    CutSet.from_cuts(cuts).to_file(out_cuts)
    print(f"Saved {len(cuts)} cuts -> {out_cuts}")
    return len(cuts)


def _get_hf_secret(name: str) -> str:
    try:
        from kaggle_secrets import UserSecretsClient

        return (UserSecretsClient().get_secret(name) or "").strip()
    except Exception:
        return (os.environ.get(name) or "").strip()


_MACRO_MAP = {
    "Belagavi": "kittur", "Bagalkot": "kittur", "Dharwad": "kittur", "Gadag": "kittur",
    "Haveri": "kittur", "Vijayapura": "kittur", "Kittur Karnataka": "kittur",
    "Uttara_Karnataka": "kittur", "Uttara Karnataka": "kittur",
    "Ballari": "kalyana", "Bidar": "kalyana", "Kalaburagi": "kalyana", "Koppal": "kalyana",
    "Raichur": "kalyana", "Vijayanagara": "kalyana", "Yadgir": "kalyana",
    "Kalyana Karnataka": "kalyana", "Kalyana_Karnataka": "kalyana",
    "Chamarajanagar": "mysuru", "Chikkaballapura": "mysuru", "Chikkaballapur": "mysuru",
    "Hassan": "mysuru", "Kolar": "mysuru", "Mandya": "mysuru", "Mysuru": "mysuru",
    "Ramanagara": "mysuru", "Tumakuru": "mysuru", "Old Mysuru": "mysuru", "Old_Mysuru": "mysuru",
    "Dakshina Kannada": "karavali", "Udupi": "karavali", "Uttara Kannada": "karavali",
    "NorthSouthGoa": "karavali", "Karavali_Malnad": "karavali", "Karavali / Coastal": "karavali",
    "Chikkamagaluru": "malnad", "Chitradurga": "malnad", "Davanagere": "malnad",
    "Kodagu": "malnad", "Shivamogga": "malnad", "Malnad & Central": "malnad",
    "Bengaluru Urban": "bengaluru_kanglish", "Bengaluru Rural": "bengaluru_kanglish",
    "Bengaluru & East": "bengaluru_kanglish", "Kanglish / Urban": "bengaluru_kanglish",
    "Urban_Kanglish": "bengaluru_kanglish", "Bengaluru / Kanglish": "bengaluru_kanglish",
    "Pan-Karnataka-Casual": "general_spoken", "Pan-Karnataka-General": "general_spoken",
    "Standard / Formal": "standard", "Formal-Read": "standard",
}
_PER_BUCKET_CAP = {
    "kittur": 3000, "kalyana": 3000, "mysuru": 2600, "karavali": 2200,
    "malnad": 2200, "bengaluru_kanglish": 2000, "general_spoken": 2400, "standard": 2200,
}

_KN_REG_TOKENS = {
    "kittur": {
        "ಐತಿ": 3.0, "ಅಯ್ತಿ": 3.2, "ಐತ್ರಿ": 3.5, "ಅದಾವೆ": 3.5, "ಅದವು": 3.2,
        "ಅದಾನ": 3.2, "ಅದಾಳ": 3.2, "ಅದಾರ": 3.2, "ಆತು": 2.8, "ಬ್ಯಾರೆ": 2.5,
        "ಉಳ್ಳಾಗಡ್ಡೆ": 3.0, "ಮನ್ಯಾಗ": 2.6, "ಹೌದಲ್ರಿ": 3.5, "ಅಲ್ರಿ": 2.6,
        "ಅಂತಂದ್ರ": 2.6, "ನೋಡಕ್": 3.2, "ಮಾಡ್ಯಾರ": 3.5, "ಹಾಕ್ಯಾರ": 3.5,
        "ಕುಂತೀವಿ": 3.5, "ನೋಡ್ರಿ": 3.2, "ಚಲೋ": 3.0, "ಇರ್ತೈತಿ": 3.2,
        "ಆಗೈತಿ": 3.0, "ಹೋದ್ವಿ": 2.8, "ಒಳಗ": 2.5, "ಮತ್ತ": 2.8, "ಮಸ್ತ್": 2.6, "ಬೆಳಗಾಂ": 3.5,
    },
    "kalyana": {
        "ಅಂತಂದೇಳಿ": 3.8, "ನೋಡೋದಾದ್ರೆ": 3.2, "ಅನ್ಸತ್ತೆ": 3.0, "ಮಾಡ್ದೆ": 2.8,
        "ರೈತ್ರ": 3.2, "ಹೇಳ್ತಿದ್ರು": 2.6, "ಹೋಗ್ತಿವಿ": 2.6, "ಆಗೇತಿ": 3.5,
        "ಹತ್ತೇತಿ": 3.5, "ಬಂದಿವಿ": 3.2, "ಹೋಗಿವಿ": 3.2, "ಹೌದಿಲ್ಲ": 3.2,
        "ಇಲ್ಲರಿ": 2.8, "ಇಲ್ರಿ": 2.8, "ಬರ್ರಿ": 2.4, "ಹೋಗ್ರಿ": 2.4, "ಏನ್ರಿ": 2.6,
        "ಮಾಡ್ರಿ": 2.6, "ಹೊಂಟೀನಿ": 2.8, "ಜಲ್ದಿ": 2.5,
    },
    "mysuru": {
        "ಕಣ್ರಿ": 3.5, "ಕಣ್ರೀ": 3.5, "ಕಣೋ": 3.2, "ಅಯ್ತದೆ": 3.2, "ಬತ್ತೀನಿ": 3.2,
        "ತಗೊಂಡಿದ್ದೆ": 3.0, "ಅವ್ಳು": 3.5, "ನಮ್ಮಕ್ಕ": 3.2, "ಮಾಡೋಲ್ಲ": 3.2,
        "ಇರೋಲ್ಲ": 2.4, "ಬರೋಲ್ಲ": 2.4, "ಅಂದ್ಬಿಟ್ಟು": 3.2, "ಸಖತ್ತು": 3.0,
        "ತುಂಬನೇ": 2.5, "ಚೆನ್ನಾಗೈತೆ": 2.5, "ಮಾಡ್ಬೌದು": 2.5, "ಮೈಸೂರಲ್ಲಿ": 3.2,
        "ಕನ್ನಡನ": 3.0, "ಬಂದಿದ್ದೀವಿ": 2.6, "ಅದಾದ್ಮೇಲೆ": 2.6,
    },
    "karavali": {
        "ಮಾರಾಯ್ರೆ": 4.0, "ಮಾರಾಯ": 3.8, "ಎಂತದು": 3.8, "ಎಂತಾ": 3.2, "ಬಪ್ಪ": 3.5,
        "ಹೋಪ": 3.5, "ಉಂಟಲ್ಲ": 3.8, "ಉಂಟು": 2.1, "ಏನಾಗ್ತದೆ": 2.8, "ಹೇಳುದಂದ್ರೆ": 3.8,
        "ತೆಗೆಯಬೌದು": 3.2, "ನೋಡಬೌದು": 3.2, "ಬಳಸ್ತೇವೆ": 3.0, "ಹೇಳೋದಿಲ್ಲ": 2.8,
        "ಈಗಿಂದು": 3.0, "ಕೊಡುವಂತದ್ದು": 2.8, "ಕೊಂಕಣಿ": 2.6, "ತಂಬುಳಿ": 3.2,
    },
    "malnad": {
        "ಹೋಗ್ತೇನೆ": 3.2, "ಎಂತಕೆ": 3.5, "ಅನ್ಕೊತಿನಿ": 3.0, "ತೆಗಿತೀನಿ": 3.2,
        "ಆಡೋಕ್ಕೆ": 2.8, "ಸೇವೆಗಳಿದ್ದಾವೆ": 3.2, "ಬೆಳೀತಕ್ಕಂಥ": 3.2, "ಬರೀತೀನಿ": 2.8,
        "ಅದರಾಗೆ": 3.2, "ಮಾಡ್ತಾರಂತೆ": 3.0, "ಹೇಳೋದಾದ್ರೆ": 2.8, "ಬರಿಬೋದು": 3.0,
    },
}
_KN_STD_NOUN_EXCLUDE = {"ವಿಸ್ತಾರ", "ವಕ್ತಾರ", "ಅವತಾರ", "ಪ್ರತಾರ", "ನಿರಂತರ", "ಮತದಾರ", "ಗುತ್ತಿಗೆದಾರ", "ಜಹಗೀರದಾರ"}
_KN_REG_SUFFIXES = {
    "kittur": (("ತೈತಿ", 2.8), ("ೈತಿ", 2.4), ("್ಯಾರ", 3.0), ("್ತಾರ", 2.5), ("ಡ್ರಿ", 2.5), ("ವ್ರಿ", 3.0), ("ಡಕ್", 2.8), ("್ತವು", 2.5), ("ತತಿ", 2.8), ("ೊಳಗ", 2.6), ("ರದಾಗ", 3.0), ("್ನ್ಯಾಗ", 2.8)),
    "kalyana": (("ದೇಳಿ", 3.2), ("ಾಗೇತಿ", 3.2), ("ತ್ತೇತಿ", 3.2)),
    "mysuru": (("ಂಬನೇ", 2.5),),
}
_KN_URBAN_TOKENS = {
    "ಆಫೀಸ್", "ಮೀಟಿಂಗ್", "ಲಾಗಿನ್", "ಅಪ್ಲೋಡ್", "ಸಬ್ಸ್ಕ್ರೈಬ್", "ಪ್ರಾಬ್ಲಮ್", "ಪ್ರಾಜೆಕ್ಟ್",
    "ಲ್ಯಾಪ್‌ಟಾಪ್", "ಮೆಟ್ರೋ", "ಟ್ರಾಫಿಕ್", "ಮಾರ್ನಿಂಗ್", "ಗ್ರೀನರಿ", "ಚಾನೆಲ್", "ಕಮೆಂಟ್",
    "ಪಾಸ್ವರ್ಡ್", "ಇಂಟರ್ನೆಟ್", "ಕಂಪ್ಯೂಟರ್", "ಬೆಂಗಳೂರಲ್ಲಿ", "ಬೆಂಗಳೂರಿನಲ್ಲಿ", "ಎಕ್ಸಿಬಿಷನ್",
    "ವೆಲ್ಕಮ್", "ಎವ್ರಿ", "ಫ್ರೆಂಡ್ಸ್", "ಡಿಸ್ಕಸ್", "ಕ್ಲಿಕ್", "ಸ್ಟಾರ್ಟ್", "ವಿಡಿಯೋಸ್", "ಡೌನ್ಲೋಡ್",
}
_KN_CASUAL_TOKENS = {"ಮಾಡ್ತೀನಿ", "ಹೋಗ್ತೀನಿ", "ಬರ್ತೀನಿ", "ತಗೋ", "ತಗೊಳ್ತೀನಿ", "ಆಗ್ತದೆ", "ಬರ್ತದೆ", "ಹೋಗ್ತದೆ", "ಗೊತ್ತಾಯ್ತು", "ಹ್ಞೂ", "ಗೊತ್ತಾ", "ಹೌದಾ"}
_KN_CASUAL_SUF = ("್ತೀನಿ", "್ತೀವಿ", "್ತಾರೆ", "್ತದೆ", "ುತ್ತೆ", "್ತಿಲ್ಲ", "ೋದು", "ೋಕ್ಕೆ", "್ಕೊಂಡು")
_KN_FORMAL_SUF = ("ುತ್ತದೆ", "ುತ್ತಾರೆ", "ುತ್ತೇವೆ", "ುತ್ತೇನೆ", "ಲಾಗುತ್ತದೆ")
_KN_LATIN_IGNORE = {"utc", "gmt", "ist", "usb", "cpu", "gpu", "led", "lcd", "atm", "upi", "gst", "emi", "km", "cm", "kg", "ml", "tv", "ok", "no"}


def _infer_macro_bucket(dist: str, txt: str, src: str = "") -> str:
    if src == "vaani_kanglish":
        pass
    elif dist in _MACRO_MAP:
        return _MACRO_MAP[dist]
    import re
    toks = re.findall(r"[\u0C80-\u0CFF]+|[A-Za-z0-9]+", txt or "")
    tok_set = set(toks)
    scores: dict[str, float] = {}
    for k, cues in _KN_REG_TOKENS.items():
        sc = sum(w for cue, w in cues.items() if cue in tok_set)
        if sc > 0:
            scores[k] = scores.get(k, 0.0) + sc
    for tok in toks:
        if len(tok) >= 5 and tok not in _KN_STD_NOUN_EXCLUDE:
            for k, sufs in _KN_REG_SUFFIXES.items():
                for suf, w in sufs:
                    if tok.endswith(suf):
                        scores[k] = scores.get(k, 0.0) + w
                        break
    if scores:
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        if ranked[0][1] >= 2.4 and (len(ranked) == 1 or ranked[0][1] >= ranked[1][1] * 1.35):
            return ranked[0][0]
    if max(scores.values(), default=0.0) < 2.0:
        if src == "vaani_kanglish":
            return "bengaluru_kanglish"
        latin_w = [t for t in toks if re.match(r"^[A-Za-z]{3,}$", t) and t.lower() not in _KN_LATIN_IGNORE]
        u_hits = sum(1 for t in tok_set if t in _KN_URBAN_TOKENS)
        if len(latin_w) >= 2 or (any(len(w) >= 4 for w in latin_w) and (u_hits >= 1 or len(toks) >= 4)) or u_hits >= 2:
            return "bengaluru_kanglish"
    if not scores:
        c_sc = sum(1 for t in tok_set if t in _KN_CASUAL_TOKENS) + sum(1 for t in toks if len(t) >= 5 and t.endswith(_KN_CASUAL_SUF))
        f_sc = sum(1 for t in toks if len(t) >= 6 and t.endswith(_KN_FORMAL_SUF))
        if f_sc >= 1 and c_sc == 0:
            return "standard"
        if c_sc >= 1 and f_sc == 0:
            return "general_spoken"
    return "standard" if dist in ("Standard / Formal", "Formal-Read") else "general_spoken"


def build_cleaned_hf_cuts(
    data_dir: Path,
    rasa_out: Path,
    dev_out: Path,
    max_rasa: int = 3500,
) -> tuple[dict[str, Path], int, int, dict[str, tuple[str, str]]]:
    """Pull final_dataset_v4 (+ v4_dream GOLD overrides) split into per-dialect CutSets & ai4bharat/Rasa."""
    import gzip
    import hashlib
    import io
    import numpy as np
    import random
    import re
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    from lhotse import CutSet, Recording, SupervisionSegment
    from scipy.signal import resample_poly

    tok_read = _get_hf_secret("HF_TOKEN_II") or _get_hf_secret("HF_TOKEN")
    tok_rasa = _get_hf_secret("HF_TOKEN") or _get_hf_secret("HF_TOKEN_II")
    if not tok_read:
        print("[warn] No HF secret found; falling back to yodas3-only cuts.", flush=True)
        return {}, 0, 0, {}

    import polars as pl

    api = HfApi(token=tok_read)
    overrides: dict[str, tuple[str, str]] = {}
    excluded_md5: set[str] = set()
    try:
        ov_path = Path(hf_hub_download("nithyanandagowda/mathadu-mallige-kannada-shards-v2", "v4_dream/gold_overrides.jsonl.gz", repo_type="dataset", token=tok_read))
        with gzip.open(ov_path, "rt", encoding="utf-8", errors="ignore") as gz:
            for line in gz:
                if line.strip():
                    o = json.loads(line)
                    if o.get("exclude_eval") and o.get("md5"):
                        excluded_md5.add(o["md5"])
                    elif o.get("clip_id") and o.get("ref"):
                        overrides[o["clip_id"]] = (o["ref"], str(o.get("district") or ""))
        print(f"Loaded {len(overrides)} v4_dream GOLD overrides & {len(excluded_md5)} eval exclusions.", flush=True)
    except Exception as exc:
        print(f"[info] v4_dream overrides optional/missing: {exc}", flush=True)

    v4_wav_dir = WORK / "wavs" / "v4_cleaned"
    rasa_wav_dir = WORK / "wavs" / "rasa_kn"
    v4_wav_dir.mkdir(parents=True, exist_ok=True)
    rasa_wav_dir.mkdir(parents=True, exist_ok=True)

    # Split HF v4 into balanced per-dialect-class CutSets so minority dialects never starve
    bucket_cuts: dict[str, list] = {k: [] for k in _PER_BUCKET_CAP}
    dev_bucket_cuts: dict[str, list] = {k: [] for k in _PER_BUCKET_CAP}
    dev_cuts: list = []
    news_cnt = 0
    total_cap = sum(_PER_BUCKET_CAP.values())
    try:
        pqs = sorted(f for f in api.list_repo_files("nithyanandagowda/mathadu-mallige-kannada-shards-v2", repo_type="dataset") if f.startswith("final_dataset_v4/final_v4_") and f.endswith(".parquet"))
        random.Random(42).shuffle(pqs)
        for rel in pqs:
            if sum(len(v) for v in bucket_cuts.values()) >= total_cap:
                break
            pq_p = Path(hf_hub_download("nithyanandagowda/mathadu-mallige-kannada-shards-v2", rel, repo_type="dataset", token=tok_read))
            df = pl.read_parquet(pq_p)
            for row in df.iter_rows(named=True):
                if sum(len(v) for v in bucket_cuts.values()) >= total_cap:
                    break
                src = str(row.get("source") or "")
                dist = str(row.get("district") or row.get("region_label") or "")
                if src in ("youtube_region", "scrape_audio") or dist.startswith("Creator:"):
                    continue
                raw = row.get("wav_bytes")
                if not raw:
                    continue
                md5 = str(row.get("audio_md5") or hashlib.md5(raw).hexdigest())
                if md5 in excluded_md5:
                    continue
                cid = str(row.get("clip_id") or f"v3b_{md5[:16]}")
                ov_ref, ov_dist = overrides.get(cid, ("", ""))
                txt = (ov_ref or str(row.get("text") or "")).strip()
                if ov_dist and ov_dist not in ("unknown", ""):
                    dist = ov_dist
                if len(txt) < 5 or "--" in txt or re.match(r"^[\u0CBE-\u0CCD]", txt):
                    continue
                is_news = any(m in txt for m in ("ಬ್ರೇಕಿಂಗ್ ನ್ಯೂಸ್", "ನಮಸ್ಕಾರ ವೀಕ್ಷಕರೇ", "ಪ್ರಮುಖ ಸುದ್ದಿಗಳು", "ನೇರ ಪ್ರಸಾರ"))
                if is_news:
                    if news_cnt >= int(0.02 * total_cap):
                        continue
                    news_cnt += 1
                    bname = "standard"
                else:
                    bname = _infer_macro_bucket(dist, txt, src=src)
                if len(bucket_cuts[bname]) >= _PER_BUCKET_CAP[bname]:
                    continue
                try:
                    arr, sr = sf.read(io.BytesIO(raw), dtype="float32")
                    if arr.ndim > 1:
                        arr = arr.mean(axis=1)
                    if sr != 16000:
                        g = int(np.gcd(sr, 16000))
                        arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)
                    dur = len(arr) / 16000.0
                    if dur < 1.2 or dur > 15.0:
                        continue
                except Exception:
                    continue
                wp = v4_wav_dir / f"{cid}.wav"
                is_dev = len(dev_bucket_cuts[bname]) < 25 and (int(md5[:4], 16) % 40 == 0)
                if not is_dev:
                    rng = random.Random(cid)
                    if rng.random() < 0.12:
                        # Simulate 8kHz Bluetooth HFP / telephony band-limiting
                        arr = resample_poly(resample_poly(arr, 1, 2), 2, 1)[: len(arr)].astype(np.float32)
                    if rng.random() < 0.08 and len(arr) > 2400:
                        # Mild room reverberation tail
                        d = rng.randint(480, 1440)
                        arr[d:] = arr[d:] + 0.22 * arr[:-d]
                    if rng.random() < 0.20:
                        # Low-level ambient noise + mic gain jitter
                        arr = arr * rng.uniform(0.35, 1.35) + np.random.default_rng(abs(hash(cid)) % (2**31)).normal(0.0, rng.uniform(0.002, 0.012), size=arr.shape).astype(np.float32)
                    if rng.random() < 0.25:
                        # Micro-silence + low ambient noise lead/tail for live VAD pause resilience
                        nrng = np.random.default_rng(abs(hash(cid)) % (2**31))
                        lead = nrng.normal(0.0, 0.002, size=int(rng.uniform(0.12, 0.35) * 16000)).astype(np.float32)
                        tail = nrng.normal(0.0, 0.002, size=int(rng.uniform(0.12, 0.35) * 16000)).astype(np.float32)
                        padded = np.concatenate([lead, arr, tail])
                        if len(padded) <= int(14.8 * 16000):
                            arr = padded
                    arr = np.clip(arr, -0.98, 0.98).astype(np.float32)
                sf.write(str(wp), arr, 16000, subtype="PCM_16")
                rec = Recording.from_file(wp, recording_id=cid)
                cut = rec.to_cut()
                cut.id = cid
                cut.supervisions = [SupervisionSegment(id=cid, recording_id=cid, start=0.0, duration=cut.duration, channel=0, text=txt, language="kn")]
                if is_dev:
                    dev_bucket_cuts[bname].append(cut)
                    dev_cuts.append(cut)
                else:
                    bucket_cuts[bname].append(cut)
            pq_p.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[warn] HF final_dataset_v4 download skipped: {exc}", flush=True)

    rasa_cuts: list = []
    if tok_rasa:
        try:
            rfiles = sorted(f for f in HfApi(token=tok_rasa).list_repo_files("ai4bharat/Rasa", repo_type="dataset") if f.startswith("Kannada/train-") and f.endswith(".parquet"))
            for rel in rfiles[:10]:
                if len(rasa_cuts) >= max_rasa:
                    break
                rp = Path(hf_hub_download("ai4bharat/Rasa", rel, repo_type="dataset", token=tok_rasa))
                df = pl.read_parquet(rp)
                for row in df.iter_rows(named=True):
                    if len(rasa_cuts) >= max_rasa:
                        break
                    aud = row.get("audio") or {}
                    raw = aud.get("bytes") if isinstance(aud, dict) else None
                    txt = str(row.get("text") or "").strip()
                    if not raw or len(txt) < 5 or re.match(r"^[\u0CBE-\u0CCD]", txt):
                        continue
                    try:
                        arr, sr = sf.read(io.BytesIO(raw), dtype="float32")
                        if arr.ndim > 1:
                            arr = arr.mean(axis=1)
                        if sr != 16000:
                            g = int(np.gcd(sr, 16000))
                            arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)
                        dur = len(arr) / 16000.0
                        if dur < 1.2 or dur > 15.0:
                            continue
                    except Exception:
                        continue
                    md5_r = hashlib.md5(raw).hexdigest()
                    if md5_r in excluded_md5:
                        continue
                    cid = f"rasa_{md5_r[:14]}"
                    txt = (overrides.get(cid, ("", ""))[0] or txt).strip()
                    wp = rasa_wav_dir / f"{cid}.wav"
                    sf.write(str(wp), arr, 16000, subtype="PCM_16")
                    rec = Recording.from_file(wp, recording_id=cid)
                    cut = rec.to_cut()
                    cut.id = cid
                    cut.supervisions = [SupervisionSegment(id=cid, recording_id=cid, start=0.0, duration=cut.duration, channel=0, text=txt, language="kn")]
                    rasa_cuts.append(cut)
                rp.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[warn] HF ai4bharat/Rasa download skipped: {exc}", flush=True)

    bucket_paths: dict[str, Path] = {}
    for bname, clist in bucket_cuts.items():
        if clist:
            out_b = data_dir / f"v4_{bname}_cuts.jsonl.gz"
            CutSet.from_cuts(clist).to_file(out_b)
            bucket_paths[bname] = out_b
    if rasa_cuts:
        CutSet.from_cuts(rasa_cuts).to_file(rasa_out)
    if dev_cuts:
        CutSet.from_cuts(dev_cuts).to_file(dev_out)
    print(f"HF cuts ready: buckets={{k: len(v) for k, v in bucket_cuts.items()}}, rasa_kn={len(rasa_cuts)}, dev={len(dev_cuts)}", flush=True)
    return bucket_paths, len(rasa_cuts), len(dev_cuts), overrides


def main() -> None:
    icefall_dir = install_deps()
    run(["pip", "install", "-q", "polars", "scipy"])
    train_dir, init_ckpt, tok_dir = download_tinyasr_assets()

    data_dir = WORK / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 100% Kannada Multi-Dialect + Emotional Rasa + Clean Replay + 8kHz Bluetooth-HFP Robustness Mix
    rasa_cuts_p = data_dir / "rasa_kn_cuts.jsonl.gz"
    hf_dev_p = data_dir / "dev_cuts.jsonl.gz"
    bucket_paths, n_rasa, n_dev, overrides = build_cleaned_hf_cuts(data_dir, rasa_cuts_p, hf_dev_p, max_rasa=6000)

    kn_all = data_dir / "yodas3_kn_cuts.jsonl.gz"
    build_yodas3_cuts(kn_all, lang="kn", shards=(1, 2, 4, 5, 6, 7, 8, 9), max_clips=5000, resample_8k=False, overrides=overrides)

    kn_clean = data_dir / "yodas3_kn_clean_cuts.jsonl.gz"
    build_yodas3_cuts(kn_clean, lang="kn", shards=(0, 10), max_clips=1200, resample_8k=False, overrides=overrides)

    kn_8k = data_dir / "yodas3_kn_8k_cuts.jsonl.gz"
    build_yodas3_cuts(kn_8k, lang="kn", shards=(3, 11), max_clips=1500, resample_8k=True, overrides=overrides)

    mix_weights: dict[str, float] = {}
    from lhotse import CutSet
    cs_all = CutSet.from_file(kn_all)
    cs_clean = CutSet.from_file(kn_clean)
    dev_cuts = hf_dev_p
    if n_dev == 0:
        cs_clean.subset(first=min(120, len(cs_clean))).to_file(dev_cuts)
    clean_train = data_dir / "train_kn_clean_cuts.jsonl.gz"
    cs_clean.subset(last=max(1, len(cs_clean) - 120)).to_file(clean_train)
    train_kn = data_dir / "train_kn_cuts.jsonl.gz"
    cs_all.to_file(train_kn)

    # Explicit balanced weights per regional dialect bucket (prevents majority dialect dominance)
    n_kanglish = sum(1 for b in (bucket_paths or {}) if b == "bengaluru_kanglish")
    kanglish_cnt = 0
    if "bengaluru_kanglish" in bucket_paths:
        kanglish_cnt = len(CutSet.from_file(bucket_paths["bengaluru_kanglish"]))
    target_bucket_w = {
        "kittur": 0.14, "kalyana": 0.14, "mysuru": 0.12,
        "karavali": 0.10, "malnad": 0.10,
        "bengaluru_kanglish": round(min(0.09, max(0.02, kanglish_cnt / 4000.0)), 4),
        "general_spoken": 0.08, "standard": 0.07,
    }
    if bucket_paths:
        for bname, bp in bucket_paths.items():
            mix_weights[str(bp.resolve())] = target_bucket_w[bname]
        mix_weights[str(train_kn.resolve())] = 0.08
        mix_weights[str(clean_train.resolve())] = 0.04
        mix_weights[str(kn_8k.resolve())] = 0.06
        if n_rasa > 0:
            mix_weights[str(rasa_cuts_p.resolve())] = 0.08
        # Normalize weights strictly to sum == 1.0
        w_sum = sum(mix_weights.values())
        mix_weights = {k: round(v / w_sum, 4) for k, v in mix_weights.items()}
    else:
        mix_weights[str(train_kn.resolve())] = 0.55
        mix_weights[str(clean_train.resolve())] = 0.25
        mix_weights[str(kn_8k.resolve())] = 0.20

    mix_json = data_dir / "mix.json"
    mix_json.write_text(json.dumps(mix_weights, indent=2) + "\n", encoding="utf-8")
    print("Final weighted MIX_JSON:", json.dumps(mix_weights, indent=2))

    exp_dir = WORK / "exp_float"
    qat_dir = WORK / "exp_qat"
    out_tzf = Path("/kaggle/working/mallige-kn-v04.tzf.gz")

    env = {
        "ICEFALL_ROOT": str(icefall_dir),
        "EXP_DIR": str(exp_dir),
        "QAT_DIR": str(qat_dir),
        "INIT_CKPT": str(init_ckpt),
        "TOK_DIR": str(tok_dir),
        "MIX_JSON": str(mix_json),
        "DEV_CUTS": str(dev_cuts),
        "MODEL_LANGS": "ta,te,kn,ml",
        "GPUS": "0",
        "START_STEP": "1000",
        "END_STEP": "6000",
        "COOLDOWN_STEPS": "1000",
        "SAVE_EVERY": "500",
        "SOUP_CKPTS": "4500,5000,5500,6000",
        "QAT_STEPS": "600",
        "OUT_TZF": str(out_tzf),
    }
    # Fix lhotse 2.0.1 DynamicBucketer RuntimeError inside icefall save_checkpoint (and save_bad_model)
    icefall_ckpt = icefall_dir / "icefall" / "checkpoint.py"
    if icefall_ckpt.exists():
        ck_txt = icefall_ckpt.read_text(encoding="utf-8")
        needle = '"sampler": sampler.state_dict() if sampler is not None else None,'
        if needle in ck_txt and "_safe_sampler_state" not in ck_txt:
            helper = (
                "def _safe_sampler_state(sampler):\n"
                "    if sampler is None:\n"
                "        return None\n"
                "    try:\n"
                "        return sampler.state_dict()\n"
                "    except RuntimeError:\n"
                "        return None\n\n"
            )
            ck_txt = ck_txt.replace("def save_checkpoint(", helper + "def save_checkpoint(", 1)
            ck_txt = ck_txt.replace(needle, '"sampler": _safe_sampler_state(sampler),')
            icefall_ckpt.write_text(ck_txt, encoding="utf-8")
            print("Patched icefall/checkpoint.py with _safe_sampler_state for lhotse 2.0.1")

    dyn_buck = Path(__import__("lhotse").__file__).parent / "dataset" / "sampling" / "dynamic_bucketing.py"
    if dyn_buck.exists():
        txt = dyn_buck.read_text(encoding="utf-8")
        if "require_graph_restorable_sources(self, self.cuts)" in txt:
            dyn_buck.write_text(
                txt.replace("require_graph_restorable_sources(self, self.cuts)", "pass  # patched for Kaggle mix.json"),
                encoding="utf-8",
            )
            print("Patched lhotse dynamic_bucketing.py restorable check for save_checkpoint")

    # Cap V5_MAX_CUTS + max-duration=140 so T4 14.56 GiB VRAM never OOMs on dense batches
    cfg_path = train_dir / "recipes" / "zapformer_c6.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg.setdefault("env", {})["V5_MAX_CUTS"] = "160"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print("Patched zapformer_c6.json V5_MAX_CUTS=160 for T4 VRAM")

    # Fix PyTorch 2.6+ weights_only=True unpickling PosixPath inside TinyASR train/checkpoint.py
    ta_ckpt = train_dir / "checkpoint.py"
    if ta_ckpt.exists():
        tc_txt = ta_ckpt.read_text(encoding="utf-8")
        if "weights_only=True" in tc_txt:
            ta_ckpt.write_text(tc_txt.replace("weights_only=True", "weights_only=False"), encoding="utf-8")
            print("Patched tinyasr_hf/train/checkpoint.py to use weights_only=False for soup averaging")

    qat_sh = train_dir / "qat_and_export.sh"
    qat_txt = qat_sh.read_text(encoding="utf-8")
    if "--max-duration" not in qat_txt:
        qat_sh.write_text(
            qat_txt.replace("bash \"$HERE/finetune.sh\" --qat", "bash \"$HERE/finetune.sh\" --qat --max-duration 140"),
            encoding="utf-8",
        )
        print("Patched qat_and_export.sh with --max-duration 140 for T4 VRAM")

    run(["bash", str(train_dir / "finetune.sh"), "--max-duration", "140"], env=env)
    run(["bash", str(train_dir / "qat_and_export.sh")], env=env)
    print(f"DONE! Exported INT4 TinyASR model -> {out_tzf} ({out_tzf.stat().st_size / 1024 / 1024:.2f} MB)")

    # Automated post-finetune multi-model benchmark on stratified held-out DEV_CUTS
    try:
        from lhotse import CutSet
        from huggingface_hub import hf_hub_download

        dev_cs = CutSet.from_file(dev_cuts)
        samples = [(c.recording.sources[0].source, c.supervisions[0].text) for c in list(dev_cs)[:160] if c.supervisions]

        def _cer(a: str, b: str) -> float:
            ra, rb = list(a.replace(" ", "")), list(b.replace(" ", ""))
            if not ra:
                return 0.0 if not rb else 1.0
            dp = list(range(len(rb) + 1))
            for i, ca in enumerate(ra, 1):
                ndp = [i]
                for j, cb in enumerate(rb, 1):
                    ndp.append(min(dp[j] + 1, ndp[j - 1] + 1, dp[j - 1] + (0 if ca == cb else 1)))
                dp = ndp
            return dp[-1] / len(ra)

        bench_results: dict[str, dict] = {
            "mallige_kn_v04_mb": round(out_tzf.stat().st_size / 1024 / 1024, 2),
            "dev_clips": len(samples),
            "models": {},
        }

        # 1. Compare our mallige-kn-v04 vs TinyASR base using TinyASR's infer.py if present
        infer_py = train_dir.parent / "infer.py"
        if not infer_py.exists():
            infer_py = train_dir / "infer.py"
        base_tzf = Path(hf_hub_download("TelegramMessenger/TinyASR", "ta-te-kn-ml.tzf", token=_get_hf_secret("HF_TOKEN") or None))
        for mname, mpath in [("mallige-kn-v04", out_tzf), ("tinyasr-base", base_tzf)]:
            try:
                import sys as _sys
                _sys.path.insert(0, str(train_dir.parent))
                from tinyasr import TinyASR  # type: ignore
                asr = TinyASR(str(mpath))
                cers = [_cer(ref, asr.transcribe(wp, lang="kn")) for wp, ref in samples]
                bench_results["models"][mname] = {"cer_pct": round(sum(cers) / max(1, len(cers)) * 100.0, 2), "n": len(cers)}
            except Exception as exc:
                bench_results["models"][mname] = {"error": str(exc)[:160]}

        # 2. Top-3 Transformer / MMS baselines on GPU
        import torch, soundfile as sf
        from transformers import pipeline as hf_pipe
        for bname, repo in [
            ("whisper-large-v3-turbo", "openai/whisper-large-v3-turbo"),
            ("whisper-kannada-small", "vasista22/whisper-kannada-small"),
            ("mms-1b-all-kan", "facebook/mms-1b-all"),
        ]:
            try:
                kw = {"device": 0, "torch_dtype": torch.float16}
                if "mms" in bname:
                    kw["model_kwargs"] = {"target_lang": "kan", "ignore_mismatched_sizes": True}
                p_asr = hf_pipe("automatic-speech-recognition", model=repo, **kw)
                cers = []
                for wp, ref in samples[:80]:
                    arr, _ = sf.read(wp, dtype="float32")
                    gen_kw = {"language": "kn", "task": "transcribe"} if "whisper" in bname else {}
                    pred = (p_asr(arr, generate_kwargs=gen_kw) if gen_kw else p_asr(arr)).get("text", "")
                    cers.append(_cer(ref, pred))
                bench_results["models"][bname] = {"cer_pct": round(sum(cers) / max(1, len(cers)) * 100.0, 2), "n": len(cers)}
                del p_asr
                torch.cuda.empty_cache()
            except Exception as exc:
                bench_results["models"][bname] = {"error": str(exc)[:160]}

        rep_p = Path("/kaggle/working/eval_report_v04.json")
        rep_p.write_text(json.dumps(bench_results, indent=2), encoding="utf-8")
        print("Post-finetune benchmark report:", json.dumps(bench_results, indent=2), flush=True)
    except Exception as exc:
        print(f"[warn] Post-finetune benchmark skipped: {exc}", flush=True)


if __name__ == "__main__":
    main()
