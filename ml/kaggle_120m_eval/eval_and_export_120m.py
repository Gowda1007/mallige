"""Evaluate & export ai4bharat/indicconformer_stt_kn_hybrid_ctc_rnnt_large (120M, MIT).

1. Loads the 120M Kannada-only hybrid CTC+RNNT .nemo checkpoint.
2. Evaluates FP32 CTC vs FP32 RNNT on `final_v4_0085.parquet` (first 250 clips).
3. Exports standalone ONNX encoder + CTC decoder + preprocessor config + vocab.
4. Quantizes with `per_channel=True, reduce_range=True, MatMul-only` (and tests CPU INT8 parity + latency).
5. Uploads `models/indicconformer_120m_ctc_int8/` to HF dataset repo if `HF_TOKEN_II`/`HF_TOKEN` is set.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODEL_REPO = "ai4bharat/indicconformer_stt_kn_hybrid_ctc_rnnt_large"
NEMO_FILE = "indicconformer_stt_kn_hybrid_rnnt_large.nemo"
DATA_REPO = "nithyanandagowda/mathadu-mallige-kannada-shards-v2"
VAL_SHARD = "final_dataset_v4/final_v4_0085.parquet"
HF_OUT_PREFIX = "models/indicconformer_120m_ctc_int8"
WORK_DIR = Path("/kaggle/working/indicconformer_120m")
SAMPLE_RATE = 16000


def get_secret(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient
        return (UserSecretsClient().get_secret(name) or "").strip()
    except Exception:
        return ""


def ensure_deps() -> None:
    from importlib.util import find_spec
    pkgs = []
    if find_spec("jiwer") is None:
        pkgs.append("jiwer")
    if find_spec("soundfile") is None:
        pkgs.append("soundfile")
    if find_spec("onnxruntime") is None:
        pkgs.append("onnxruntime")
    if find_spec("onnxscript") is None:
        pkgs.append("onnxscript")
    if find_spec("nemo") is None:
        pkgs.append("nemo_toolkit[asr]")
    if pkgs:
        print(f"[setup] Installing {pkgs}...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def decode_ctc_ids(ids: list[int], vocab: list[str], blank_id: int) -> str:
    out: list[str] = []
    prev = -1
    for i in ids:
        if i == prev:
            continue
        prev = i
        if i == blank_id or i < 0 or i >= len(vocab):
            continue
        out.append(vocab[i])
    return "".join(out).replace("\u2581", " ").strip()


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    hf_read_token = get_secret("HF_TOKEN") or get_secret("HF_TOKEN_II")
    hf_data_token = get_secret("HF_TOKEN_II") or get_secret("HF_TOKEN")

    # Fast 2-second check before spending minutes installing NeMo
    from huggingface_hub import HfApi, hf_hub_download
    try:
        HfApi(token=hf_read_token or None).model_info(MODEL_REPO)
    except Exception as e:
        raise SystemExit(
            f"[precheck] Cannot access {MODEL_REPO}: {e}\n"
            "Ensure you clicked Agree on HuggingFace AND ticked HF_TOKEN in Kaggle Add-ons -> Secrets."
        )

    ensure_deps()

    import jiwer
    import nemo.collections.asr as nemo_asr
    import numpy as np
    import onnxruntime as ort
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    nemo_path = hf_hub_download(MODEL_REPO, NEMO_FILE, token=hf_read_token or None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[load] Loading {NEMO_FILE} on {device}...", flush=True)
    try:
        model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(nemo_path, map_location=device)
    except KeyError as e:
        print(f"[load] Upstream NeMo restore_from hit KeyError({e}); patching model_config.yaml...", flush=True)
        import tarfile
        import yaml
        extract_dir = WORK_DIR / "nemo_unpacked"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(nemo_path, "r:*") as tf:
            tf.extractall(extract_dir)
        cfg_path = extract_dir / "model_config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        tok = cfg.get("tokenizer", {})
        if "dir" not in tok:
            langs = tok.get("langs", {})
            kn_tok = langs.get("kn", {}) if isinstance(langs, dict) else {}
            tok_dir = str(kn_tok.get("dir", extract_dir))
            tok_type = kn_tok.get("type", tok.get("type", "bpe"))
            cfg["tokenizer"] = {
                "dir": tok_dir,
                "type": tok_type,
                "model_path": str(extract_dir / os.path.basename(kn_tok.get("model_path", "tokenizer.model")).removeprefix("nemo:")),
                "vocab_path": str(extract_dir / os.path.basename(kn_tok.get("vocab_path", "vocab.txt")).removeprefix("nemo:")),
                "spe_tokenizer_vocab": str(extract_dir / os.path.basename(kn_tok.get("spe_tokenizer_vocab", "tokenizer.vocab")).removeprefix("nemo:")),
            }
            print(f"[load] Patched tokenizer config: {cfg['tokenizer']}", flush=True)
        for section in ("decoder", "joint"):
            if isinstance(cfg.get(section), dict):
                for bad_k in ("multisoftmax", "language_keys", "multilingual"):
                    cfg[section].pop(bad_k, None)
        if isinstance(cfg.get("aux_ctc"), dict) and isinstance(cfg["aux_ctc"].get("decoder"), dict):
            for bad_k in ("multisoftmax", "language_keys", "multilingual"):
                cfg["aux_ctc"]["decoder"].pop(bad_k, None)
        patched_cfg = WORK_DIR / "model_config_patched.yaml"
        patched_cfg.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
            nemo_path, map_location=device, override_config_path=str(patched_cfg)
        )
    model.eval()

    ctc_head = getattr(model, "ctc_decoder", None) or getattr(getattr(model, "aux_ctc", None), "decoder", None)
    if ctc_head is None:
        raise RuntimeError("Could not locate CTC decoder head (model.ctc_decoder / model.aux_ctc.decoder).")
    vocab = list(getattr(ctc_head, "vocabulary", None) or model.decoder.vocabulary)
    blank_id = len(vocab)
    pre_cfg = dict(model.cfg.preprocessor)
    print(f"[cfg] vocab={len(vocab)} blank_id={blank_id} pre={pre_cfg}", flush=True)

    # Load 250 validation clips
    val_parquet = hf_hub_download(DATA_REPO, VAL_SHARD, repo_type="dataset", token=hf_data_token)
    pf = pq.ParquetFile(val_parquet)
    clips: list[tuple[np.ndarray, str]] = []
    for batch in pf.iter_batches(batch_size=256, columns=["wav_bytes", "text"]):
        for wb, txt in zip(batch["wav_bytes"].to_pylist(), batch["text"].to_pylist()):
            if not wb or not txt:
                continue
            audio, sr = sf.read(io.BytesIO(wb), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr == SAMPLE_RATE and 4000 <= len(audio) <= 20 * SAMPLE_RATE:
                clips.append((audio, txt.strip()))
            if len(clips) >= 250:
                break
        if len(clips) >= 250:
            break

    wav_dir = WORK_DIR / "tmp_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    wav_paths = []
    refs = []
    for idx, (audio, txt) in enumerate(clips):
        p = wav_dir / f"c_{idx:04d}.wav"
        sf.write(p, audio, SAMPLE_RATE)
        wav_paths.append(str(p))
        refs.append(txt)

    def run_transcribe(dec_type: str) -> list[str]:
        try:
            model.change_decoding_strategy(decoder_type=dec_type)
        except Exception:
            model.cur_decoder = dec_type
        raw = model.transcribe(wav_paths, batch_size=16)
        if isinstance(raw, tuple):
            raw = raw[0]
        return [h.text if hasattr(h, "text") else str(h) for h in raw]

    ctc_hyps = run_transcribe("ctc")
    rnnt_hyps = run_transcribe("rnnt")

    ctc_cer, ctc_wer = jiwer.cer(refs, ctc_hyps), jiwer.wer(refs, ctc_hyps)
    rnnt_cer, rnnt_wer = jiwer.cer(refs, rnnt_hyps), jiwer.wer(refs, rnnt_hyps)
    print(f"[fp32] CTC  CER={ctc_cer:.4f} WER={ctc_wer:.4f}", flush=True)
    print(f"[fp32] RNNT CER={rnnt_cer:.4f} WER={rnnt_wer:.4f}", flush=True)

    # Export CTC ONNX on CPU
    model = model.cpu().eval()
    export_dir = WORK_DIR / "onnx_export"
    export_dir.mkdir(parents=True, exist_ok=True)

    enc_fp32 = export_dir / "encoder.onnx"
    ctc_fp32 = export_dir / "ctc_decoder.onnx"
    enc_int8 = export_dir / "encoder_int8.onnx"
    ctc_int8 = export_dir / "ctc_decoder_int8.onnx"

    # Export encoder & CTC head separately via NeMo submodules
    dummy_mel = torch.randn(1, int(pre_cfg.get("features", 80)), 200, dtype=torch.float32)
    dummy_len = torch.tensor([200], dtype=torch.int64)
    torch.onnx.export(
        model.encoder,
        (dummy_mel, dummy_len),
        str(enc_fp32),
        input_names=["audio_signal", "length"],
        output_names=["outputs", "encoded_lengths"],
        dynamic_axes={"audio_signal": {0: "batch", 2: "frames"}, "length": {0: "batch"},
                      "outputs": {0: "batch", 2: "out_frames"}, "encoded_lengths": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    dummy_enc = torch.randn(1, int(model.encoder._feat_out), 50, dtype=torch.float32)
    torch.onnx.export(
        ctc_head,
        (dummy_enc,),
        str(ctc_fp32),
        input_names=["encoder_output"],
        output_names=["logprobs"],
        dynamic_axes={"encoder_output": {0: "batch", 2: "out_frames"}, "logprobs": {0: "batch", 1: "out_frames"}},
        opset_version=17,
        dynamo=False,
    )

    quantize_dynamic(str(enc_fp32), str(enc_int8), per_channel=True, reduce_range=True,
                     weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
    quantize_dynamic(str(ctc_fp32), str(ctc_int8), per_channel=True, reduce_range=True,
                     weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])

    # CPU INT8 parity + latency benchmark
    sess_enc = ort.InferenceSession(str(enc_int8), providers=["CPUExecutionProvider"])
    sess_ctc = ort.InferenceSession(str(ctc_int8), providers=["CPUExecutionProvider"])

    int8_hyps = []
    with torch.no_grad():
        for audio, _ in clips:
            sig = torch.from_numpy(audio).unsqueeze(0)
            sig_len = torch.tensor([len(audio)], dtype=torch.int64)
            mel, mel_len = model.preprocessor(input_signal=sig, length=sig_len)
            enc_out, _ = sess_enc.run(
                None,
                {"audio_signal": mel.detach().contiguous().numpy(), "length": mel_len.detach().contiguous().numpy()},
            )
            logits = sess_ctc.run(None, {"encoder_output": enc_out})[0][0]
            if logits.shape[-1] != len(vocab) + 1 and logits.shape[0] == len(vocab) + 1:
                logits = logits.T
            pred_ids = np.argmax(logits, axis=-1).tolist()
            int8_hyps.append(decode_ctc_ids(pred_ids, vocab, blank_id))

    int8_cer, int8_wer = jiwer.cer(refs, int8_hyps), jiwer.wer(refs, int8_hyps)
    print(f"[int8] CTC  CER={int8_cer:.4f} WER={int8_wer:.4f}", flush=True)

    latencies = {}
    for sec in (3, 5, 10):
        d_mel = np.random.randn(1, int(pre_cfg.get("features", 80)), sec * 100).astype(np.float32)
        d_len = np.array([sec * 100], dtype=np.int64)
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            eo, _ = sess_enc.run(None, {"audio_signal": d_mel, "length": d_len})
            _ = sess_ctc.run(None, {"encoder_output": eo})
            times.append((time.perf_counter() - t0) * 1000.0)
        latencies[f"{sec}s_p95_ms"] = round(float(np.percentile(times, 95)), 1)

    report = {
        "model": MODEL_REPO,
        "clips": len(clips),
        "fp32_ctc_cer": round(ctc_cer, 4),
        "fp32_ctc_wer": round(ctc_wer, 4),
        "fp32_rnnt_cer": round(rnnt_cer, 4),
        "fp32_rnnt_wer": round(rnnt_wer, 4),
        "int8_ctc_cer": round(int8_cer, 4),
        "int8_ctc_wer": round(int8_wer, 4),
        "encoder_int8_mb": round(enc_int8.stat().st_size / 1e6, 2),
        "ctc_int8_mb": round(ctc_int8.stat().st_size / 1e6, 2),
        "cpu_latency": latencies,
    }
    print("[report]", json.dumps(report, indent=2), flush=True)
    (export_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    (export_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (export_dir / "model_manifest.json").write_text(
        json.dumps({"base_model": MODEL_REPO, "blank_id": blank_id, "preprocessor": {k: str(v) for k, v in pre_cfg.items()}}, indent=2),
        encoding="utf-8",
    )

    if hf_data_token:
        api = HfApi(token=hf_data_token)
        for p in sorted(export_dir.iterdir()):
            if p.is_file() and (p.name.endswith("_int8.onnx") or p.name.endswith("_int8.onnx.data") or p.name in ("vocab.json", "model_manifest.json", "eval_report.json")):
                api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{HF_OUT_PREFIX}/{p.name}",
                                repo_id=DATA_REPO, repo_type="dataset")
        print(f"[upload] Uploaded {HF_OUT_PREFIX} to {DATA_REPO}", flush=True)


if __name__ == "__main__":
    main()
