"""Mallige v4: 2x-T4 DDP Fine-Tuning of facebook/w2v-bert-2.0 (MIT) CTC on final_dataset_v4.

Follows `.agents/skills/kaggle-gpu/SKILL.md`:
  - MIT-licensed base model (`facebook/w2v-bert-2.0`) — 100% redistributable with GPL-3.0
  - Subprocess import probe before launching DDP GPUs
  - Rank-0 pre-downloads model weights before dist.barrier() / torchrun
  - Streams 1 Parquet shard at a time into /tmp/hf_r{rank} and unlinks immediately
  - Balanced dialect sampling using final_dataset_v4/manifest_report.json multipliers
  - Caps training at 10h (36,000s) inside the 12h Kaggle limit
  - Exports INT8 ONNX (`model_int8.onnx`, `vocab.json`, `training_summary.json`) to HF
"""

from __future__ import annotations

import argparse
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
HF_OUT_PREFIX = "models/w2v_bert_ctc_v4"
BASE_MODEL = "facebook/w2v-bert-2.0"
MAX_TRAIN_SECONDS = int(os.environ.get("MAX_TRAIN_SECONDS", "36000"))  # 10h (2h buffer in 12h limit)
MAX_AUDIO_SEC = 20.0
SAMPLE_RATE = 16000
BATCH_SIZE = 4
GRAD_ACCUM = 8
LR = 1e-4
VAL_SHARD_NAME = "final_dataset_v4/final_v4_0085.parquet"
WORK_DIR = Path("/kaggle/working/w2v_bert_ctc_v4")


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
    # Index 0 = <pad> (CTC blank), 1 = <unk>, 2 = | (word space)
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
    needed = [p for p in ("jiwer", "soundfile", "onnxruntime", "onnxscript") if find_spec(p) is None]
    if needed:
        print(f"[setup] Installing {needed}...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *needed], check=True)
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, transformers, pyarrow, soundfile, onnxruntime, jiwer; "
            "print('PROBE_OK', torch.__version__, transformers.__version__, torch.cuda.device_count())",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(probe.stdout.strip(), flush=True)


def export_and_upload(best_dir: Path, vocab: dict[str, int], summary: dict, hf_token: str) -> None:
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch
    from huggingface_hub import HfApi
    from transformers import Wav2Vec2BertForCTC

    export_dir = WORK_DIR / "onnx_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    (export_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    model = Wav2Vec2BertForCTC.from_pretrained(best_dir).cpu().eval()
    dummy_feats = torch.randn(1, 100, 160, dtype=torch.float32)
    dummy_mask = torch.ones(1, 100, dtype=torch.long)
    fp32_path = export_dir / "model.onnx"
    int8_path = export_dir / "model_int8.onnx"

    torch.onnx.export(
        model,
        (dummy_feats, dummy_mask),
        str(fp32_path),
        input_names=["input_features", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_features": {0: "batch", 1: "frames"},
            "attention_mask": {0: "batch", 1: "frames"},
            "logits": {0: "batch", 1: "frames"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input_features": dummy_feats.numpy(), "attention_mask": dummy_mask.numpy()})[0]
    print(f"[export] ONNX INT8 verified shape={out.shape} size_mb={int8_path.stat().st_size/1e6:.1f}", flush=True)

    api = HfApi(token=hf_token)
    for f in ("model_int8.onnx", "vocab.json", "training_summary.json"):
        p = export_dir / f
        if p.is_file():
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=f"{HF_OUT_PREFIX}/{f}",
                repo_id=REPO_ID,
                repo_type="dataset",
            )
    print(f"[export] Uploaded {HF_OUT_PREFIX} to {REPO_ID}", flush=True)


def run_worker() -> None:
    import jiwer
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    import torch.distributed as dist
    from huggingface_hub import HfApi, hf_hub_download
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import (
        AutoFeatureExtractor,
        Wav2Vec2BertConfig,
        Wav2Vec2BertForCTC,
        get_cosine_schedule_with_warmup,
    )

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    hf_token = get_secret("HF_TOKEN_II") or get_secret("HF_TOKEN")
    api = HfApi(token=hf_token)
    vocab = build_kannada_vocab()
    inv_vocab = {v: k for k, v in vocab.items()}

    report_path = hf_hub_download(REPO_ID, f"{DATA_PREFIX}/manifest_report.json", repo_type="dataset", token=hf_token)
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    multipliers = report.get("sampling_multipliers", {})

    all_files = sorted(api.list_repo_files(REPO_ID, repo_type="dataset"))
    train_shards = [f for f in all_files if f.startswith(f"{DATA_PREFIX}/final_v4_") and f.endswith(".parquet") and f != VAL_SHARD_NAME]
    if rank == 0:
        print(f"[worker] world_size={world_size} train_shards={len(train_shards)} vocab={len(vocab)}", flush=True)

    feat_extractor = AutoFeatureExtractor.from_pretrained(BASE_MODEL)
    config = Wav2Vec2BertConfig.from_pretrained(BASE_MODEL)
    config.num_hidden_layers = 12
    config.vocab_size = len(vocab)
    config.ctc_loss_reduction = "mean"
    config.pad_token_id = 0
    config.attention_dropout = 0.1
    config.hidden_dropout = 0.1
    config.feat_proj_dropout = 0.1
    config.mask_time_prob = 0.05
    config.layerdrop = 0.0
    config.ctc_zero_infinity = True
    model = Wav2Vec2BertForCTC.from_pretrained(
        BASE_MODEL,
        config=config,
        ignore_mismatched_sizes=True,
    )
    model.gradient_checkpointing_enable()
    model.to(device)
    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True) if world_size > 1 else model

    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=500, num_training_steps=12000
    )
    scaler = torch.amp.GradScaler("cuda")
    best_dir = WORK_DIR / "best_ckpt"
    best_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(f"/tmp/hf_r{local_rank}")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def load_shard_rows(
        repo_file: str,
        balanced: bool,
        shard_rng: random.Random | None = None,
    ) -> list[tuple[np.ndarray, list[int], str]]:
        local_p = Path(
            hf_hub_download(REPO_ID, repo_file, repo_type="dataset", token=hf_token, local_dir=str(tmp_dir))
        )
        r = shard_rng or random
        rows_out: list[tuple[np.ndarray, list[int], str]] = []
        try:
            pf = pq.ParquetFile(local_p)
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
                        reps = int(mult) + (1 if r.random() < (mult - int(mult)) else 0)
                        for _ in range(reps):
                            rows_out.append((audio, ids, txt))
                    else:
                        rows_out.append((audio, ids, txt))
        finally:
            local_p.unlink(missing_ok=True)
        return rows_out

    cached_val_rows = load_shard_rows(VAL_SHARD_NAME, balanced=False)[:300] if rank == 0 else []

    def eval_val() -> tuple[float, float]:
        val_rows = cached_val_rows
        raw_model = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
        raw_model.eval()
        refs, hyps = [], []
        with torch.no_grad():
            for i in range(0, len(val_rows), BATCH_SIZE):
                chunk = val_rows[i : i + BATCH_SIZE]
                fe = feat_extractor([x[0] for x in chunk], sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")
                inp = fe["input_features"].to(device)
                mask = fe["attention_mask"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = raw_model(input_features=inp, attention_mask=mask).logits
                pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()
                for b, p_ids in enumerate(pred_ids):
                    refs.append(chunk[b][2])
                    hyps.append(decode_ids(p_ids, inv_vocab))
        raw_model.train()
        return jiwer.cer(refs, hyps), jiwer.wer(refs, hyps)

    def augment_for_real_mic(audio: np.ndarray, np_rng: np.random.Generator) -> np.ndarray:
        """Simulate real laptop/Bluetooth mics: 8kHz downsample, room reverb, fan noise, gain jitter."""
        if np_rng.random() > 0.40:
            return audio
        x = audio.copy()
        if np_rng.random() < 0.35 and len(x) > 32:
            # 8 kHz Bluetooth HFP bandwidth limit
            half = x[::2]
            x = np.interp(np.arange(len(x)), np.arange(len(half)) * 2.0, half).astype(np.float32)
        if np_rng.random() < 0.35:
            # Synthetic room impulse response (60-160ms echo tail)
            rt_samples = int(np_rng.uniform(0.06, 0.16) * SAMPLE_RATE)
            t_rir = np.arange(rt_samples, dtype=np.float32)
            rir = np_rng.standard_normal(rt_samples).astype(np.float32) * np.exp(-5.0 * t_rir / max(1, rt_samples))
            rir[0] = 1.0
            rir /= np.sqrt(np.sum(rir * rir)) + 1e-8
            x = np.convolve(x, rir, mode="full")[: len(x)].astype(np.float32)
        if np_rng.random() < 0.65:
            # Fan / pink-ish + white background noise at SNR 8-20 dB
            snr_db = float(np_rng.uniform(8.0, 20.0))
            white = np_rng.standard_normal(len(x)).astype(np.float32)
            # 1-pole lowpass for fan/room rumble
            pink = np.empty_like(white)
            acc = 0.0
            for idx_w, w_val in enumerate(white):
                acc = 0.92 * acc + 0.08 * float(w_val)
                pink[idx_w] = acc
            noise = 0.7 * pink + 0.3 * white
            sig_rms = float(np.sqrt(np.mean(x * x)) + 1e-8)
            noi_rms = float(np.sqrt(np.mean(noise * noise)) + 1e-8)
            scale = sig_rms / (noi_rms * (10.0 ** (snr_db / 20.0)))
            x = x + noise * scale
        x = np.clip(x * float(np_rng.uniform(0.7, 1.3)), -3.0, 3.0)
        return ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)

    np_rng = np.random.default_rng(1000 + rank)
    t0 = time.time()
    step = 0
    best_cer = 1.0
    epoch = 0
    ddp_model.train()
    optimizer.zero_grad(set_to_none=True)

    while time.time() - t0 < MAX_TRAIN_SECONDS:
        epoch += 1
        rng = random.Random(42 + epoch)
        shuffled = train_shards.copy()
        rng.shuffle(shuffled)
        for sh in shuffled:
            stop_flag = torch.tensor([1 if (time.time() - t0 >= MAX_TRAIN_SECONDS) else 0], dtype=torch.int32, device=device)
            if world_size > 1:
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                break
            shard_rng = random.Random(f"{epoch}:{sh}")
            all_rows = load_shard_rows(sh, balanced=True, shard_rng=shard_rng)
            shard_rng.shuffle(all_rows)
            n_batches = len(all_rows) // (world_size * BATCH_SIZE)
            if n_batches == 0:
                continue
            rows = all_rows[rank : n_batches * world_size * BATCH_SIZE : world_size]
            for i in range(0, len(rows), BATCH_SIZE):
                stop_step = torch.tensor([1 if (time.time() - t0 >= MAX_TRAIN_SECONDS) else 0], dtype=torch.int32, device=device)
                if world_size > 1:
                    dist.broadcast(stop_step, src=0)
                if int(stop_step.item()) == 1:
                    break
                batch = rows[i : i + BATCH_SIZE]
                batch_audio = [augment_for_real_mic(x[0], np_rng) for x in batch]
                fe = feat_extractor(batch_audio, sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")
                inp = fe["input_features"].to(device)
                mask = fe["attention_mask"].to(device)
                max_l = max(len(x[1]) for x in batch)
                labels = torch.full((len(batch), max_l), -100, dtype=torch.long, device=device)
                for b, (_, ids, _) in enumerate(batch):
                    labels[b, : len(ids)] = torch.tensor(ids, dtype=torch.long)

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = ddp_model(input_features=inp, attention_mask=mask, labels=labels).loss / GRAD_ACCUM
                scaler.scale(loss).backward()

                if (step + 1) % GRAD_ACCUM == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                step += 1
                if rank == 0 and step % 100 == 0:
                    print(f"[ep={epoch} step={step}] loss={loss.item()*GRAD_ACCUM:.4f} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
                if step % 500 == 0:
                    if rank == 0:
                        cer, wer = eval_val()
                        print(f"[eval step={step}] val_CER={cer:.4f} val_WER={wer:.4f} best_CER={best_cer:.4f}", flush=True)
                        if cer < best_cer:
                            best_cer = cer
                            raw_model = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
                            raw_model.save_pretrained(best_dir)
                    if world_size > 1:
                        dist.barrier()

    if rank == 0:
        cer, wer = eval_val()
        if cer <= best_cer or not (best_dir / "config.json").is_file():
            best_cer = cer
            raw_model = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
            raw_model.save_pretrained(best_dir)
        summary = {
            "base_model": BASE_MODEL,
            "num_hidden_layers": 12,
            "dataset": f"{REPO_ID}/{DATA_PREFIX}",
            "epochs": epoch,
            "steps": step,
            "best_val_cer": round(best_cer, 4),
            "final_val_wer": round(wer, 4),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }
        print("[done] Training summary:", json.dumps(summary), flush=True)
        export_and_upload(best_dir, vocab, summary, hf_token)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        run_worker()
        return

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    ensure_deps()
    hf_token = get_secret("HF_TOKEN_II") or get_secret("HF_TOKEN")
    os.environ["HF_TOKEN"] = hf_token
    os.environ["HF_TOKEN_II"] = hf_token
    os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"
    os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Rank-0 pre-download of base model so DDP workers don't race
    from transformers import AutoFeatureExtractor, Wav2Vec2BertModel
    print(f"[main] Pre-fetching {BASE_MODEL} (MIT license)...", flush=True)
    AutoFeatureExtractor.from_pretrained(BASE_MODEL)
    Wav2Vec2BertModel.from_pretrained(BASE_MODEL)

    import torch
    n_gpus = max(1, torch.cuda.device_count())
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={n_gpus}",
        "--master_port=29505",
        __file__,
        "--worker",
    ]
    print(f"[main] Launching DDP on {n_gpus} GPUs (max {MAX_TRAIN_SECONDS/3600:.2f}h)...", flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
