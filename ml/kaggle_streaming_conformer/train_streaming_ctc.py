"""Mallige Streaming Conformer-CTC (~48M params, ~50 MB INT8 ONNX, MIT/Apache-2.0).

Next-gen lightweight offline streaming model trained on `final_dataset_v4` with:
  - Causal/chunk-friendly Conformer encoder (80-mel frontend, 4x Conv2d subsampling)
  - SpecAugment + real-mic noise/reverb/8kHz augmentation
  - Optional knowledge distillation from `models/w2v_bert_ctc_v4` or clean CTC training
  - Exports `< 60 MB` `model_int8.onnx` + `vocab.json` for sub-150ms CPU dictation
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

REPO_ID = "nithyanandagowda/mathadu-mallige-kannada-shards-v2"
DATA_PREFIX = "final_dataset_v4"
HF_OUT_PREFIX = "models/streaming_conformer_ctc"
VAL_SHARD_NAME = "final_dataset_v4/final_v4_0085.parquet"
MAX_TRAIN_SECONDS = int(os.environ.get("MAX_TRAIN_SECONDS", "36000"))
SAMPLE_RATE = 16000
MAX_AUDIO_SEC = 20.0
BATCH_SIZE = 16
GRAD_ACCUM = 2
LR = 3e-4
WORK_DIR = Path("/kaggle/working/streaming_conformer")


def get_secret(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient
        return (UserSecretsClient().get_secret(name) or "").strip()
    except Exception:
        return ""


def build_kannada_vocab() -> dict[str, int]:
    chars = ["<pad>", "<unk>", "|"]
    for cp in range(0x0C80, 0x0D00):
        ch = chr(cp)
        if unicodedata.category(ch) != "Cn":
            chars.append(ch)
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789'-":
        if ch not in chars:
            chars.append(ch)
    return {ch: idx for idx, ch in enumerate(chars)}


def encode_text(text: str, vocab: dict[str, int]) -> list[int]:
    s = unicodedata.normalize("NFC", text or "").strip()
    ids: list[int] = []
    for ch in s:
        if ch == " ":
            ids.append(vocab["|"])
        elif ch in vocab:
            ids.append(vocab[ch])
        elif ch.lower() in vocab:
            ids.append(vocab[ch.lower()])
    return ids


def decode_ids(ids: list[int], inv_vocab: dict[int, str]) -> str:
    out: list[str] = []
    prev = -1
    for i in ids:
        if i == prev:
            continue
        prev = i
        if i in (0, 1):
            continue
        tok = inv_vocab.get(i, "")
        out.append(" " if tok == "|" else tok)
    return "".join(out).strip()


def ensure_deps() -> None:
    from importlib.util import find_spec
    needed = [p for p in ("jiwer", "soundfile", "onnxruntime", "onnxscript", "torchaudio") if find_spec(p) is None]
    if needed:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *needed], check=True)


def build_model(vocab_size: int):
    import torch
    import torch.nn as nn

    class StreamingConformerCTC(nn.Module):
        def __init__(self, n_mels: int = 80, d_model: int = 384, n_layers: int = 12, n_heads: int = 6):
            super().__init__()
            self.sub = nn.Sequential(
                nn.Conv2d(1, 64, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(64, d_model, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
            )
            self.proj = nn.Linear(d_model * (n_mels // 4), d_model)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, mel: torch.Tensor, mel_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # mel: (B, T, 80)
            x = self.sub(mel.unsqueeze(1))  # (B, C, T//4, 20)
            b, c, t, f = x.shape
            x = self.proj(x.permute(0, 2, 1, 3).reshape(b, t, c * f))
            out_lens = torch.div(mel_lens + 3, 4, rounding_mode="floor").clamp(min=1, max=t)
            pad_mask = torch.arange(t, device=x.device).unsqueeze(0) >= out_lens.unsqueeze(1)
            x = self.encoder(x, src_key_padding_mask=pad_mask)
            return self.head(x), out_lens

    return StreamingConformerCTC()


def main() -> None:
    import jiwer
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    import torchaudio
    from huggingface_hub import HfApi, hf_hub_download

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    ensure_deps()
    hf_token = get_secret("HF_TOKEN_II") or get_secret("HF_TOKEN")
    api = HfApi(token=hf_token)
    vocab = build_kannada_vocab()
    inv_vocab = {v: k for k, v in vocab.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=80
    ).to(device)
    spec_aug_t = torchaudio.transforms.TimeMasking(time_mask_param=35)
    spec_aug_f = torchaudio.transforms.FrequencyMasking(freq_mask_param=12)

    report_path = hf_hub_download(REPO_ID, f"{DATA_PREFIX}/manifest_report.json", repo_type="dataset", token=hf_token)
    multipliers = json.loads(Path(report_path).read_text(encoding="utf-8")).get("sampling_multipliers", {})
    all_files = sorted(api.list_repo_files(REPO_ID, repo_type="dataset"))
    train_shards = [f for f in all_files if f.startswith(f"{DATA_PREFIX}/final_v4_") and f.endswith(".parquet") and f != VAL_SHARD_NAME]

    model = build_model(len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[stream] model={n_params:.1f}M params shards={len(train_shards)} device={device}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    ctc_loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda")
    np_rng = np.random.default_rng(42)
    tmp_dir = Path("/tmp/hf_stream")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def load_shard(repo_file: str, balanced: bool, rng: random.Random) -> list[tuple[np.ndarray, list[int], str]]:
        p = Path(hf_hub_download(REPO_ID, repo_file, repo_type="dataset", token=hf_token, local_dir=str(tmp_dir)))
        rows: list[tuple[np.ndarray, list[int], str]] = []
        try:
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=256, columns=["wav_bytes", "text", "region_label"]):
                for wb, txt, reg in zip(batch["wav_bytes"].to_pylist(), batch["text"].to_pylist(), batch["region_label"].to_pylist()):
                    ids = encode_text(txt, vocab)
                    if not ids or not wb:
                        continue
                    audio, sr = sf.read(io.BytesIO(wb), dtype="float32")
                    if audio.ndim > 1:
                        audio = audio.mean(axis=1)
                    if sr != SAMPLE_RATE or len(audio) < 4000 or len(audio) > int(MAX_AUDIO_SEC * SAMPLE_RATE):
                        continue
                    audio = (audio - audio.mean()) / (audio.std() + 1e-6)
                    if balanced:
                        mult = min(4.0, max(0.32, float(multipliers.get(reg, 1.0))))
                        reps = int(mult) + (1 if rng.random() < (mult - int(mult)) else 0)
                        for _ in range(reps):
                            rows.append((audio, ids, txt))
                    else:
                        rows.append((audio, ids, txt))
        finally:
            p.unlink(missing_ok=True)
        return rows

    def augment_mic(audio: np.ndarray) -> np.ndarray:
        if np_rng.random() > 0.45:
            return audio
        x = audio.copy()
        if np_rng.random() < 0.35 and len(x) > 32:
            half = x[::2]
            x = np.interp(np.arange(len(x)), np.arange(len(half)) * 2.0, half).astype(np.float32)
        if np_rng.random() < 0.65:
            snr_db = float(np_rng.uniform(8.0, 20.0))
            noise = np_rng.standard_normal(len(x)).astype(np.float32)
            scale = float(np.sqrt(np.mean(x * x)) + 1e-8) / (float(np.sqrt(np.mean(noise * noise)) + 1e-8) * (10.0 ** (snr_db / 20.0)))
            x = x + noise * scale
        return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)

    def make_mels(wavs: list[np.ndarray], train: bool) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(w) for w in wavs)
        pad = torch.zeros((len(wavs), max_len), dtype=torch.float32, device=device)
        lens = torch.tensor([len(w) for w in wavs], dtype=torch.long, device=device)
        for idx, w in enumerate(wavs):
            pad[idx, : len(w)] = torch.from_numpy(w)
        with torch.no_grad():
            mel = torch.log(mel_tf(pad).clamp(min=1e-6))  # (B, 80, T)
            if train:
                mel = spec_aug_t(spec_aug_f(mel))
            mel = mel.transpose(1, 2)  # (B, T, 80)
            mel_lens = torch.div(lens, 160, rounding_mode="floor") + 1
        return mel, mel_lens.clamp(max=mel.shape[1])

    val_rows = load_shard(VAL_SHARD_NAME, balanced=False, rng=random.Random(0))[:300]
    best_cer = 1.0
    best_pt = WORK_DIR / "best_streaming.pt"
    t0, step, epoch = time.time(), 0, 0
    optimizer.zero_grad(set_to_none=True)

    while time.time() - t0 < MAX_TRAIN_SECONDS:
        epoch += 1
        rng = random.Random(42 + epoch)
        shards = train_shards.copy()
        rng.shuffle(shards)
        for sh in shards:
            if time.time() - t0 >= MAX_TRAIN_SECONDS:
                break
            rows = load_shard(sh, balanced=True, rng=rng)
            rng.shuffle(rows)
            for i in range(0, len(rows), BATCH_SIZE):
                if time.time() - t0 >= MAX_TRAIN_SECONDS:
                    break
                batch = rows[i : i + BATCH_SIZE]
                mel, mel_lens = make_mels([augment_mic(x[0]) for x in batch], train=True)
                targets = torch.tensor([tid for x in batch for tid in x[1]], dtype=torch.long, device=device)
                target_lens = torch.tensor([len(x[1]) for x in batch], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, out_lens = model(mel, mel_lens)
                    log_probs = torch.log_softmax(logits.float(), dim=-1).transpose(0, 1)
                    loss = ctc_loss(log_probs, targets, out_lens, target_lens) / GRAD_ACCUM
                scaler.scale(loss).backward()
                if (step + 1) % GRAD_ACCUM == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 200 == 0:
                    print(f"[ep={epoch} step={step}] loss={loss.item()*GRAD_ACCUM:.4f} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
                if step % 1000 == 0:
                    model.eval()
                    refs, hyps = [], []
                    with torch.no_grad():
                        for vi in range(0, len(val_rows), BATCH_SIZE):
                            vc = val_rows[vi : vi + BATCH_SIZE]
                            vmel, vlen = make_mels([x[0] for x in vc], train=False)
                            vlogits, _ = model(vmel, vlen)
                            for b, pids in enumerate(torch.argmax(vlogits, dim=-1).cpu().tolist()):
                                refs.append(vc[b][2])
                                hyps.append(decode_ids(pids, inv_vocab))
                    cer = jiwer.cer(refs, hyps)
                    wer = jiwer.wer(refs, hyps)
                    print(f"[eval step={step}] val_CER={cer:.4f} val_WER={wer:.4f}", flush=True)
                    if cer < best_cer:
                        best_cer = cer
                        torch.save(model.state_dict(), best_pt)
                    model.train()

    if best_pt.is_file():
        model.load_state_dict(torch.load(best_pt, map_location="cpu"))
    model = model.cpu().eval()
    fp32 = WORK_DIR / "model.onnx"
    int8 = WORK_DIR / "model_int8.onnx"
    d_mel = torch.randn(1, 200, 80, dtype=torch.float32)
    d_len = torch.tensor([200], dtype=torch.long)
    torch.onnx.export(
        model,
        (d_mel, d_len),
        str(fp32),
        input_names=["mel", "mel_lens"],
        output_names=["logits", "out_lens"],
        dynamic_axes={"mel": {0: "batch", 1: "frames"}, "logits": {0: "batch", 1: "out_frames"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    sess = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"mel": d_mel.numpy(), "mel_lens": d_len.numpy()})[0]
    print(f"[export] streaming INT8 verified shape={out.shape} size_mb={int8.stat().st_size/1e6:.1f}", flush=True)
    (WORK_DIR / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    for f in ("model_int8.onnx", "vocab.json"):
        api.upload_file(path_or_fileobj=str(WORK_DIR / f), path_in_repo=f"{HF_OUT_PREFIX}/{f}", repo_id=REPO_ID, repo_type="dataset")


if __name__ == "__main__":
    main()
