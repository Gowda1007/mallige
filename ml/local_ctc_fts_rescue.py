#!/usr/bin/env python3
"""Local CPU Dual-Teacher CTC + SQLite FTS5 Rescue Engine (Zero API Cost).

Uses:
  1. SQLite FTS5 (`trigram`) over `open_kannada_wordlist.txt` (222k words) +
     `kanglish_lexicon.json` (2,028 Kannada<->English pairs).
  2. Local `IndicConformer-600M CTC INT8` (`reduce_range=True`) ONNX session.
  3. Cross-checks `NEEDS_LLM` clips in `pipeline_state.db` against `TinyASR` +
     `600M CTC` + Kanglish normalization to auto-rescue `GOLD` clips locally.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

from build_gold_benchmark_v2 import char_error_rate, eval_normalize_kn

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "ml" / "data" / "gold_bench_v2" / "pipeline_state.db"
DEFAULT_FTS_DB = ROOT / "ml" / "data" / "gold_bench_v2" / "lexicon_fts.db"
WORDLIST_PATH = ROOT / "ml" / "data" / "open_kannada_wordlist.txt"
KANGLISH_PATH = ROOT / "ml" / "data" / "kanglish_lexicon.json"
PREP_ONNX = ROOT / "ml" / "data" / "indic_conformer_ctc_int8" / "preprocessor.onnx"
ENC_ONNX = ROOT / "ml" / "data" / "indic_conformer_ctc_int8_rr" / "encoder_int8.onnx"
DEC_ONNX = ROOT / "ml" / "data" / "indic_conformer_ctc_int8" / "ctc_decoder_int8.onnx"
VOCAB_JSON = ROOT / "ml" / "data" / "indic_conformer_ctc_int8" / "vocab.json"
MASKS_JSON = ROOT / "ml" / "data" / "indic_conformer_ctc_int8" / "language_masks.json"


def build_fts_index(fts_db: Path) -> None:
    fts_db.parent.mkdir(parents=True, exist_ok=True)
    if fts_db.exists():
        fts_db.unlink()
    conn = sqlite3.connect(str(fts_db))
    conn.execute("CREATE VIRTUAL TABLE vocab USING fts5(word, kind, tokenize='trigram')")
    conn.execute("CREATE TABLE kanglish (kn TEXT PRIMARY KEY, en TEXT NOT NULL)")

    words = [
        (w.strip(), "kn")
        for w in WORDLIST_PATH.read_text(encoding="utf-8").splitlines()
        if w.strip()
    ]
    conn.executemany("INSERT INTO vocab(word, kind) VALUES (?, ?)", words)

    kanglish = json.loads(KANGLISH_PATH.read_text(encoding="utf-8"))
    conn.executemany("INSERT OR IGNORE INTO kanglish(kn, en) VALUES (?, ?)", list(kanglish.items()))
    conn.executemany("INSERT INTO vocab(word, kind) VALUES (?, 'en')", [(en.lower(),) for en in kanglish.values()])
    conn.commit()
    print(f"Built SQLite FTS5 trigram index ({len(words)} kn + {len(kanglish)} kanglish) -> {fts_db}")


def load_kanglish_maps() -> tuple[dict[str, str], dict[str, str]]:
    kn_to_en = json.loads(KANGLISH_PATH.read_text(encoding="utf-8"))
    en_to_kn = {en.lower(): kn for kn, en in kn_to_en.items()}
    return kn_to_en, en_to_kn


def normalize_with_kanglish(text: str, en_to_kn: dict[str, str]) -> str:
    norm = eval_normalize_kn(text)
    tokens = [en_to_kn.get(tok.lower(), tok) for tok in norm.split()]
    return " ".join(tokens)


def read_wav_f32(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


class IndicConformerCTC:
    def __init__(self) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.prep = ort.InferenceSession(str(PREP_ONNX), opts, providers=["CPUExecutionProvider"])
        self.enc = ort.InferenceSession(str(ENC_ONNX), opts, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(DEC_ONNX), opts, providers=["CPUExecutionProvider"])
        self.vocab_kn = json.loads(VOCAB_JSON.read_text(encoding="utf-8"))["kn"]
        mask = np.array(json.loads(MASKS_JSON.read_text(encoding="utf-8"))["kn"], dtype=bool)
        self.kn_indices = np.where(mask)[0]
        self.blank_id = len(self.vocab_kn) - 1

    def transcribe(self, wav_path: str) -> str:
        audio = read_wav_f32(wav_path)
        if audio.size == 0:
            return ""
        sig = audio[None, :]
        sig_len = np.array([audio.shape[0]], dtype=np.int64)
        feats, feat_len = self.prep.run(None, {"input_signal": sig, "length": sig_len})
        enc_out, enc_len = self.enc.run(None, {"audio_signal": feats, "length": feat_len})
        logprobs = self.dec.run(None, {"encoder_output": enc_out})[0]
        t_len = int(enc_len[0])
        kn_lp = logprobs[0, :t_len, self.kn_indices]
        ids = np.argmax(kn_lp, axis=-1).tolist()
        pieces = []
        prev = -1
        for idx in ids:
            if idx != prev and idx != self.blank_id and 0 <= idx < len(self.vocab_kn):
                pieces.append(self.vocab_kn[idx])
            prev = idx
        return "".join(pieces).replace("▁", " ").strip()


def cmd_rescue(db_path: Path, batch_size: int) -> None:
    conn = sqlite3.connect(str(db_path))
    cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
    if "hyp_ctc_600m" not in cols:
        conn.execute("ALTER TABLE clips ADD COLUMN hyp_ctc_600m TEXT DEFAULT ''")
        conn.commit()

    rows = conn.execute(
        "SELECT clip_id, wav_path, raw_ref, norm_ref, hyp_tinyasr FROM clips WHERE status='NEEDS_LLM' AND hyp_ctc_600m='' LIMIT ?",
        (batch_size,),
    ).fetchall()
    if not rows:
        print("No NEEDS_LLM clips need local 600M CTC rescue.")
        return

    _, en_to_kn = load_kanglish_maps()
    asr = IndicConformerCTC()
    rescued = 0
    for i, (clip_id, wav_path, raw_ref, norm_ref, hyp_tiny) in enumerate(rows, 1):
        hyp_ctc = asr.transcribe(wav_path)
        ctc_kn = normalize_with_kanglish(hyp_ctc, en_to_kn)
        tiny_kn = normalize_with_kanglish(hyp_tiny, en_to_kn)
        raw_kn = normalize_with_kanglish(raw_ref, en_to_kn)

        cer_dual = char_error_rate(ctc_kn, tiny_kn) if (ctc_kn and tiny_kn) else 1.0
        cer_ctc_raw = char_error_rate(raw_kn, ctc_kn) if (raw_kn and ctc_kn) else 1.0

        if cer_ctc_raw <= 0.08:
            conn.execute(
                "UPDATE clips SET hyp_ctc_600m=?, status='GOLD', gold_ref=?, llm_provider='local_600m_ctc', llm_reason=?, updated_at=? WHERE clip_id=?",
                (hyp_ctc, raw_kn, f"auto_600m_raw_cer_{cer_ctc_raw:.3f}", time.time(), clip_id),
            )
            rescued += 1
        elif cer_dual <= 0.12:
            # Two independent local ASR models agree on what was spoken
            chosen = tiny_kn if len(tiny_kn) >= len(ctc_kn) else ctc_kn
            conn.execute(
                "UPDATE clips SET hyp_ctc_600m=?, status='GOLD', gold_ref=?, llm_provider='local_dual_asr', llm_reason=?, updated_at=? WHERE clip_id=?",
                (hyp_ctc, chosen, f"auto_dual_asr_cer_{cer_dual:.3f}", time.time(), clip_id),
            )
            rescued += 1
        else:
            conn.execute(
                "UPDATE clips SET hyp_ctc_600m=?, updated_at=? WHERE clip_id=?",
                (hyp_ctc, time.time(), clip_id),
            )
        if i % 25 == 0:
            conn.commit()
    conn.commit()
    print(f"Local 600M CTC processed {len(rows)} clips -> auto-rescued {rescued} GOLD clips (0 API calls).")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--fts-db", type=Path, default=DEFAULT_FTS_DB)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-fts")
    s2 = sub.add_parser("rescue-ctc")
    s2.add_argument("--batch-size", type=int, default=400)
    args = p.parse_args()

    if args.cmd == "build-fts":
        build_fts_index(args.fts_db)
    elif args.cmd == "rescue-ctc":
        cmd_rescue(args.db, args.batch_size)


if __name__ == "__main__":
    main()
