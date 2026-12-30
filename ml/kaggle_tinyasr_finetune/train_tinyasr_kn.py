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


def build_yodas3_cuts(out_cuts: Path, max_clips: int = 1200) -> None:
    """Stream espnet/yodas3 (kn, CC-BY-4.0) 0000.tar directly into 16kHz WAVs + Lhotse CutSet."""
    from lhotse import CutSet, MonoCut, Recording, SupervisionSegment

    wav_dir = WORK / "wavs" / "yodas3_kn"
    wav_dir.mkdir(parents=True, exist_ok=True)
    url = "https://huggingface.co/datasets/espnet/yodas3/resolve/main/data/kn/audio/0000.tar"

    cuts = []
    meta_by_id: dict[str, dict] = {}
    tmp_dir = WORK / "tmp_tar"
    tmp_dir.mkdir(parents=True, exist_ok=True)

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
                    src_file.write_bytes(tf.extractfile(member).read())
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
                        if st < prev_end or dur_ms < 1800 or dur_ms > 12000 or len(txt) < 6:
                            continue
                        prev_end = st + dur_ms + 150
                        cid = f"yodas3_kn_{stem[:12]}_{seg_i:02d}"
                        wav_path = wav_dir / f"{cid}.wav"
                        r = subprocess.run(
                            [
                                "ffmpeg", "-y", "-loglevel", "error",
                                "-ss", f"{st/1000.0:.3f}", "-t", f"{dur_ms/1000.0:.3f}",
                                "-i", str(src_file), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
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
                                channel=0, text=txt, language="kn",
                            )
                        ]
                        cuts.append(cut)
                    src_file.unlink(missing_ok=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    CutSet.from_cuts(cuts).to_file(out_cuts)
    print(f"Saved {len(cuts)} cuts -> {out_cuts}")


def main() -> None:
    icefall_dir = install_deps()
    train_dir, init_ckpt, tok_dir = download_tinyasr_assets()

    data_dir = WORK / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    all_cuts = data_dir / "yodas3_kn_cuts.jsonl.gz"
    build_yodas3_cuts(all_cuts, max_clips=1200)

    from lhotse import CutSet
    cs = CutSet.from_file(all_cuts)
    dev_cuts = data_dir / "dev_cuts.jsonl.gz"
    train_cuts = data_dir / "train_cuts.jsonl.gz"
    cs.subset(first=100).to_file(dev_cuts)
    cs.subset(last=max(1, len(cs) - 100)).to_file(train_cuts)

    mix_json = data_dir / "mix.json"
    mix_json.write_text(
        json.dumps({str(train_cuts.resolve()): 1.0}, indent=2) + "\n",
        encoding="utf-8",
    )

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
        "END_STEP": "2500",
        "COOLDOWN_STEPS": "500",
        "SAVE_EVERY": "500",
        "SOUP_CKPTS": "2000,2500",
        "QAT_STEPS": "600",
        "OUT_TZF": str(out_tzf),
    }
    run(["bash", str(train_dir / "finetune.sh"), "--max-duration", "600"], env=env)
    run(["bash", str(train_dir / "qat_and_export.sh")], env=env)
    print(f"DONE! Exported INT4 TinyASR model -> {out_tzf} ({out_tzf.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
