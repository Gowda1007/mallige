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
        kn_lp = logprobs[0, :t_len, :][:, self.kn_indices]
        ids = np.argmax(kn_lp, axis=-1).tolist()
        pieces = []
        prev = -1
        for idx in ids:
            if idx != prev and idx != self.blank_id and 0 <= idx < len(self.vocab_kn):
                pieces.append(self.vocab_kn[idx])
            prev = idx
        return "".join(pieces).replace("▁", " ").strip()


DIALECT_V4_PATH = ROOT / "ml" / "data" / "dialect_lexicon_v4.json"
_ALIAS_MAP = {
    "Bijapur": "Vijayapura",
    "Gulbarga": "Kalaburagi",
    "Belgaum": "Belagavi",
    "Bellary": "Ballari",
    "Shimoga": "Shivamogga",
    "Tumkur": "Tumakuru",
    "Mysore": "Mysuru",
    "Chikkaballapur": "Chikkaballapura",
    "Bangalore Rural": "Bengaluru Rural",
    "Bangalore Urban": "Bengaluru Urban",
}
_NEWS_MARKERS = ("ಬ್ರೇಕಿಂಗ್ ನ್ಯೂಸ್", "ನಮಸ್ಕಾರ ವೀಕ್ಷಕರೇ", "ಪ್ರಮುಖ ಸುದ್ದಿಗಳು", "ನೇರ ಪ್ರಸಾರ", "ಪಬ್ಲಿಕ್ ಟಿವಿ", "ಟಿವಿ9")
_PHONETIC_TRANS = str.maketrans({"ೆ": "ಿ", "ಟ": "ತ", "ಡ": "ದ", "ಳ": "ಲ", "ಶ": "ಸ", "ಷ": "ಸ"})


def load_dialect_lexicon_v4() -> set[str]:
    if not DIALECT_V4_PATH.exists():
        return set()
    try:
        return set(json.loads(DIALECT_V4_PATH.read_text(encoding="utf-8")).get("mappings", {}).keys())
    except Exception:
        return set()


def canonical_district(name: str) -> str:
    return _ALIAS_MAP.get(name.strip(), name.strip() or "unknown")


def phonetic_norm_kn(text: str) -> str:
    return text.translate(_PHONETIC_TRANS)


def fts_word_exists(fts_conn: sqlite3.Connection, word: str) -> bool:
    if len(word) < 3:
        return True
    safe_word = word.replace('"', '""')
    row = fts_conn.execute("SELECT 1 FROM vocab WHERE vocab MATCH ? LIMIT 1", (f'"{safe_word}"',)).fetchone()
    if row is not None:
        return True
    # Phonetic-equivalence fallback for dialect vowel/consonant shifts
    p_word = phonetic_norm_kn(safe_word)
    if p_word != safe_word:
        row2 = fts_conn.execute("SELECT 1 FROM vocab WHERE vocab MATCH ? LIMIT 1", (f'"{p_word}"',)).fetchone()
        return row2 is not None
    return False


def harvest_kanglish_pairs(raw_tokens: list[str], tiny_tokens: list[str], out_map: dict[str, int]) -> None:
    """Only harvest aligned English<->Kannada pairs surrounded by matching neighbor words."""
    if len(raw_tokens) != len(tiny_tokens) or len(raw_tokens) < 3:
        return
    for i in range(1, len(raw_tokens) - 1):
        # Require both left and right context tokens to match (prevents shifted-sentence garbage)
        if raw_tokens[i - 1] != tiny_tokens[i - 1] or raw_tokens[i + 1] != tiny_tokens[i + 1]:
            continue
        r_tok, t_tok = raw_tokens[i], tiny_tokens[i]
        if r_tok.isascii() and r_tok.isalpha() and len(r_tok) >= 3 and not t_tok.isascii():
            key = f"{t_tok} -> {r_tok.lower()}"
            out_map[key] = out_map.get(key, 0) + 1
        elif t_tok.isascii() and t_tok.isalpha() and len(t_tok) >= 3 and not r_tok.isascii():
            key = f"{r_tok} -> {t_tok.lower()}"
            out_map[key] = out_map.get(key, 0) + 1


def cmd_rescue(db_path: Path, fts_db: Path, batch_size: int) -> None:
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    fts_conn = sqlite3.connect(str(fts_db), timeout=30) if fts_db.exists() else None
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
    dialect_words = load_dialect_lexicon_v4()
    asr = IndicConformerCTC()
    # Cross-clip word frequency across all existing GOLD/raw transcripts in this DB
    word_freq: dict[str, int] = {}
    for (txt,) in conn.execute("SELECT raw_ref FROM clips WHERE raw_ref != ''").fetchall():
        for tok in eval_normalize_kn(txt).split():
            word_freq[tok] = word_freq.get(tok, 0) + 1

    def gt_plausibility(txt: str) -> float:
        toks = txt.split()
        if not toks:
            return 0.0
        score = 0.0
        for tok in toks:
            in_fts = 1.0 if (fts_conn and fts_word_exists(fts_conn, tok)) else 0.0
            in_dialect = 1.0 if tok in dialect_words else 0.0
            freq_bonus = 0.5 if word_freq.get(tok, 0) >= 3 else 0.0
            score += in_fts + in_dialect + freq_bonus
        return score / len(toks)

    rescued = 0
    discovered_kanglish: dict[str, int] = {}

    for i, (clip_id, wav_path, raw_ref, norm_ref, hyp_tiny) in enumerate(rows, 1):
        hyp_ctc = asr.transcribe(wav_path)
        ctc_kn = normalize_with_kanglish(hyp_ctc, en_to_kn)
        tiny_kn = normalize_with_kanglish(hyp_tiny, en_to_kn)
        raw_kn = normalize_with_kanglish(raw_ref, en_to_kn)
        harvest_kanglish_pairs(raw_ref.split(), hyp_tiny.split(), discovered_kanglish)

        cer_dual = char_error_rate(ctc_kn, tiny_kn) if (ctc_kn and tiny_kn) else 1.0
        cer_ctc_raw = char_error_rate(raw_kn, ctc_kn) if (raw_kn and ctc_kn) else 1.0

        if cer_ctc_raw <= 0.10:
            conn.execute(
                "UPDATE clips SET hyp_ctc_600m=?, status='GOLD', gold_ref=?, llm_provider='local_600m_ctc', llm_reason=?, updated_at=? WHERE clip_id=?",
                (hyp_ctc, raw_kn, f"auto_600m_raw_cer_{cer_ctc_raw:.3f}", time.time(), clip_id),
            )
            rescued += 1
        elif cer_dual <= 0.14:
            # Quantify whether original GT is actually higher quality than ASR via FTS5 + cross-clip frequency
            raw_q = gt_plausibility(raw_kn)
            tiny_q = gt_plausibility(tiny_kn)
            ctc_q = gt_plausibility(ctc_kn)
            if raw_q >= max(tiny_q, ctc_q) and char_error_rate(raw_kn, ctc_kn) <= 0.22:
                chosen = raw_kn
                prov = "local_gt_verified"
            else:
                chosen = tiny_kn if tiny_q >= ctc_q else ctc_kn
                prov = "local_dual_asr"
            conn.execute(
                "UPDATE clips SET hyp_ctc_600m=?, status='GOLD', gold_ref=?, llm_provider=?, llm_reason=?, updated_at=? WHERE clip_id=?",
                (hyp_ctc, chosen, prov, f"auto_dual_cer_{cer_dual:.3f}_q_{raw_q:.2f}", time.time(), clip_id),
            )
            rescued += 1
        else:
            conn.execute(
                "UPDATE clips SET hyp_ctc_600m=?, updated_at=? WHERE clip_id=?",
                (hyp_ctc, time.time(), clip_id),
            )
        if i % 25 == 0:
            conn.commit()
        if i % 50 == 0:
            print(f"[cool-down] 600M CTC processed {i}/{len(rows)} clips; pausing 12s for thermal cooling...", flush=True)
            time.sleep(12)
    conn.commit()
    if discovered_kanglish:
        out_k = db_path.parent / "discovered_kanglish.json"
        out_k.write_text(json.dumps(discovered_kanglish, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Local 600M CTC + FTS5 processed {len(rows)} clips -> auto-rescued {rescued} GOLD clips (0 API calls), harvested {len(discovered_kanglish)} Kanglish pairs.")


def cmd_rescue_triple(db_path: Path, fts_db: Path, batch_size: int) -> None:
    """Run 3rd local teacher (cached faster-whisper-large-v3-turbo INT8) for 2-of-3 consensus."""
    from faster_whisper import WhisperModel

    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    fts_conn = sqlite3.connect(str(fts_db), timeout=30) if fts_db.exists() else None
    cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
    if "hyp_whisper" not in cols:
        conn.execute("ALTER TABLE clips ADD COLUMN hyp_whisper TEXT DEFAULT ''")
        conn.commit()
    if "hyp_ctc_600m" not in cols:
        conn.execute("ALTER TABLE clips ADD COLUMN hyp_ctc_600m TEXT DEFAULT ''")
        conn.commit()

    rows = conn.execute(
        "SELECT clip_id, wav_path, raw_ref, hyp_tinyasr, hyp_ctc_600m FROM clips "
        "WHERE status='NEEDS_LLM' AND hyp_whisper='' LIMIT ?",
        (batch_size,),
    ).fetchall()
    if not rows:
        print("No NEEDS_LLM clips need 3rd-teacher Whisper consensus.")
        return

    _, en_to_kn = load_kanglish_maps()
    model = WhisperModel("mobiuslabsgmbh/faster-whisper-large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
    rescued = 0
    for i, (clip_id, wav_path, raw_ref, hyp_tiny, hyp_ctc) in enumerate(rows, 1):
        audio = read_wav_f32(wav_path)
        if audio.size == 0:
            continue
        segs, _ = model.transcribe(audio, language="kn", beam_size=1, vad_filter=True)
        hyp_wh = " ".join(s.text.strip() for s in segs).strip()

        t_kn = normalize_with_kanglish(hyp_tiny, en_to_kn)
        c_kn = normalize_with_kanglish(hyp_ctc, en_to_kn)
        w_kn = normalize_with_kanglish(hyp_wh, en_to_kn)
        r_kn = normalize_with_kanglish(raw_ref, en_to_kn)

        pairs = [
            ("tiny_wh", t_kn, w_kn, char_error_rate(t_kn, w_kn) if (t_kn and w_kn) else 1.0),
            ("ctc_wh", c_kn, w_kn, char_error_rate(c_kn, w_kn) if (c_kn and w_kn) else 1.0),
            ("raw_wh", r_kn, w_kn, char_error_rate(r_kn, w_kn) if (r_kn and w_kn) else 1.0),
        ]
        best_name, a_txt, b_txt, best_cer = min(pairs, key=lambda x: x[3])
        if best_cer <= 0.14:
            if fts_conn:
                a_hits = sum(1 for w in a_txt.split() if fts_word_exists(fts_conn, w))
                b_hits = sum(1 for w in b_txt.split() if fts_word_exists(fts_conn, w))
                chosen = a_txt if a_hits >= b_hits else b_txt
            else:
                chosen = a_txt if len(a_txt) >= len(b_txt) else b_txt
            conn.execute(
                "UPDATE clips SET hyp_whisper=?, status='GOLD', gold_ref=?, llm_provider='local_triple_asr', llm_reason=?, updated_at=? WHERE clip_id=?",
                (hyp_wh, chosen, f"auto_triple_{best_name}_cer_{best_cer:.3f}", time.time(), clip_id),
            )
            rescued += 1
        else:
            conn.execute(
                "UPDATE clips SET hyp_whisper=?, updated_at=? WHERE clip_id=?",
                (hyp_wh, time.time(), clip_id),
            )
        if i % 15 == 0:
            conn.commit()
        if i % 40 == 0:
            print(f"[cool-down] Whisper processed {i}/{len(rows)} clips; pausing 18s for thermal cooling...", flush=True)
            time.sleep(18)
    conn.commit()
    print(f"Triple-teacher (Whisper-v3-turbo INT8) processed {len(rows)} clips -> rescued {rescued} GOLD clips (0 API calls).")


def cmd_cluster_speakers(db_path: Path, out_dir: Path, batch_size: int, sim_thresh: float = 0.85, max_per_cluster: int = 10) -> None:
    """Extract 1024-dim mean-pooled 600M encoder embeddings & cluster duplicate speakers/anchors."""
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
    if "speaker_cluster" not in cols:
        conn.execute("ALTER TABLE clips ADD COLUMN speaker_cluster INTEGER DEFAULT -1")
        conn.commit()

    rows = conn.execute(
        "SELECT clip_id, wav_path, source FROM clips WHERE status='GOLD' AND speaker_cluster=-1 LIMIT ?",
        (batch_size,),
    ).fetchall()
    if not rows:
        print("All GOLD clips already have speaker_cluster assigned.")
        return

    cache_npz = out_dir / "speaker_embeddings.npz"
    cached: dict[str, np.ndarray] = dict(np.load(cache_npz)) if cache_npz.exists() else {}

    asr = IndicConformerCTC()
    centroids: list[np.ndarray] = []
    counts: list[int] = []

    for i, (cid, wp, _src) in enumerate(rows, 1):
        if cid in cached:
            vec = cached[cid]
        else:
            audio = read_wav_f32(wp)
            if audio.size == 0:
                continue
            feats, flen = asr.prep.run(None, {"input_signal": audio[None, :], "length": np.array([audio.shape[0]], dtype=np.int64)})
            eo, el = asr.enc.run(None, {"audio_signal": feats, "length": flen})
            t_len = max(1, int(el[0]))
            v = eo[0, :, :t_len].mean(axis=-1).astype(np.float32)
            nrm = float(np.linalg.norm(v)) + 1e-8
            vec = v / nrm
            cached[cid] = vec

        best_c, best_sim = -1, -1.0
        for c_id, cen in enumerate(centroids):
            sim = float(np.dot(vec, cen))
            if sim > best_sim:
                best_sim = sim
                best_c = c_id
        if best_sim >= sim_thresh and best_c >= 0:
            counts[best_c] += 1
            centroids[best_c] = (centroids[best_c] * (counts[best_c] - 1) + vec) / counts[best_c]
            centroids[best_c] /= (float(np.linalg.norm(centroids[best_c])) + 1e-8)
            cid_cluster = best_c
        else:
            cid_cluster = len(centroids)
            centroids.append(vec.copy())
            counts.append(1)

        conn.execute("UPDATE clips SET speaker_cluster=? WHERE clip_id=?", (cid_cluster, cid))
        if i % 50 == 0:
            conn.commit()
            print(f"[cool-down] Embedded {i}/{len(rows)} clips ({len(centroids)} speaker clusters); pausing 10s...", flush=True)
            time.sleep(10)

    conn.commit()
    np.savez_compressed(cache_npz, **cached)
    over_cap = sum(1 for c in counts if c > max_per_cluster)
    print(f"Clustered {len(rows)} GOLD clips into {len(centroids)} speaker clusters ({over_cap} clusters exceed cap={max_per_cluster}).")


_DISTRICT_TO_MACRO = {
    "Belagavi": "Kittur Karnataka", "Bagalkot": "Kittur Karnataka", "Dharwad": "Kittur Karnataka",
    "Gadag": "Kittur Karnataka", "Haveri": "Kittur Karnataka", "Vijayapura": "Kittur Karnataka",
    "Uttara Karnataka": "Kittur Karnataka", "Uttara_Karnataka": "Kittur Karnataka", "Kittur Karnataka": "Kittur Karnataka",
    "Ballari": "Kalyana Karnataka", "Bidar": "Kalyana Karnataka", "Kalaburagi": "Kalyana Karnataka",
    "Koppal": "Kalyana Karnataka", "Raichur": "Kalyana Karnataka", "Vijayanagara": "Kalyana Karnataka",
    "Yadgir": "Kalyana Karnataka", "Kalyana Karnataka": "Kalyana Karnataka", "Kalyana_Karnataka": "Kalyana Karnataka",
    "Chamarajanagar": "Old Mysuru", "Chikkaballapura": "Old Mysuru", "Hassan": "Old Mysuru",
    "Kolar": "Old Mysuru", "Mandya": "Old Mysuru", "Mysuru": "Old Mysuru", "Ramanagara": "Old Mysuru",
    "Tumakuru": "Old Mysuru", "Old_Mysuru": "Old Mysuru", "Old Mysuru": "Old Mysuru",
    "Dakshina Kannada": "Karavali / Coastal", "Udupi": "Karavali / Coastal", "Uttara Kannada": "Karavali / Coastal",
    "NorthSouthGoa": "Karavali / Coastal", "Karavali_Malnad": "Karavali / Coastal", "Karavali / Coastal": "Karavali / Coastal",
    "Chikkamagaluru": "Malnad & Central", "Chitradurga": "Malnad & Central", "Davanagere": "Malnad & Central",
    "Kodagu": "Malnad & Central", "Shivamogga": "Malnad & Central", "Malnad & Central": "Malnad & Central",
    "Bengaluru Urban": "Bengaluru / Kanglish", "Bengaluru Rural": "Bengaluru / Kanglish",
    "Urban_Kanglish": "Bengaluru / Kanglish", "Bengaluru & East": "Bengaluru / Kanglish",
    "Kanglish / Urban": "Bengaluru / Kanglish", "Bengaluru / Kanglish": "Bengaluru / Kanglish",
    "Standard / Formal": "Standard / Formal", "Formal-Read": "Standard / Formal",
    "Pan-Karnataka-Casual": "Pan-Karnataka-Casual", "Pan-Karnataka-General": "Pan-Karnataka-General", "News_Broadcast": "News_Broadcast",
}

_EXTENDED_DIALECT_PATTERNS: dict[str, dict[str, float]] = {
    "Kittur Karnataka": {
        "ಐತಿ": 3.0, "ಅಯ್ತಿ": 3.2, "ಐತ್ರಿ": 3.5, "ಅದಾವೆ": 3.5, "ಅದವು": 3.2,
        "ಅದಾನ": 3.2, "ಅದಾಳ": 3.2, "ಅದಾರ": 3.2, "ಆತು": 2.8, "ಬ್ಯಾರೆ": 2.5,
        "ಉಳ್ಳಾಗಡ್ಡೆ": 3.0, "ಮನ್ಯಾಗ": 2.6, "ಹೌದಲ್ರಿ": 3.5, "ಅಲ್ರಿ": 2.6,
        "ಅಂತಂದ್ರ": 2.6, "ಅಂತಂದ್ರೆ": 2.4, "ನೋಡಕ್": 3.2, "ಮಾಡ್ಯಾರ": 3.5,
        "ಹಾಕ್ಯಾರ": 3.5, "ಕುಂತೀವಿ": 3.5, "ನೋಡ್ರಿ": 3.2, "ಚಲೋ": 3.0,
        "ಇರ್ತೈತಿ": 3.2, "ಆಗೈತಿ": 3.0, "ತಿಳಿದೈತಿ": 3.2, "ಗೊತ್ತೈತಿ": 3.2,
        "ಉಣಕೈತಿ": 3.5, "ಹೋದ್ವಿ": 2.8, "ಒಳಗ": 2.5, "ಮತ್ತ": 2.8,
        "ಮಸ್ತ್": 2.6, "ಬಾಜು": 2.8, "ಬಂದಾನ": 2.8, "ಹೋದಾನ": 2.8,
        "ಮಾಡಿದಾನ": 2.8, "ಬೆಳಗಾಂ": 3.5, "ಚಿತ್ರದಾಗ": 3.0, "ನ್ಯಾಗ": 2.8,
    },
    "Kalyana Karnataka": {
        "ಅಂತಂದೇಳಿ": 3.8, "ನೋಡೋದಾದ್ರೆ": 3.2, "ಅನ್ಸತ್ತೆ": 3.0, "ಮಾಡ್ದೆ": 2.8,
        "ರೈತ್ರ": 3.2, "ಹೇಳ್ತಿದ್ರು": 2.6, "ಹೋಗ್ತಿವಿ": 2.6, "ಮಾಡ್ತಿರ್ತೀವಿ": 2.6,
        "ಮಾಡಿರ್ತೀನಿ": 2.6, "ಆಗೇತಿ": 3.5, "ಹತ್ತೇತಿ": 3.5, "ಬಂದಿವಿ": 3.2,
        "ಹೋಗಿವಿ": 3.2, "ಹೌದಿಲ್ಲ": 3.2, "ಇಲ್ಲರಿ": 2.8, "ಇಲ್ರಿ": 2.8,
        "ಹೌದ್ರೀ": 2.6, "ಯಾಕ್ರೀ": 2.6, "ಏನ್ರಿ": 2.6, "ಮಾಡ್ರಿ": 2.6,
        "ಬರ್ರಿ": 2.4, "ಹೋಗ್ರಿ": 2.4, "ಹೊಂಟೀನಿ": 2.8, "ಹೊಂಟೀವಿ": 3.0, "ಅದಾವ್ರಿ": 3.2, "ಜಲ್ದಿ": 2.5,
        "ಮೆಕ್ಕೆಜೋಳ": 2.6, "ತುಂಬಾನೆ": 2.5, "ಯಾಕಂತಂದರೆ": 2.5,
    },
    "Old Mysuru": {
        "ಕಣ್ರಿ": 3.5, "ಕಣ್ರೀ": 3.5, "ಕಣೋ": 3.2, "ಅಯ್ತದೆ": 3.2, "ಬತ್ತೀನಿ": 3.2,
        "ತಗೊಂಡಿದ್ದೆ": 3.0, "ಅವ್ಳು": 3.5, "ನಮ್ಮಕ್ಕ": 3.2, "ಮಾಡೋಲ್ಲ": 3.2,
        "ಇರೋಲ್ಲ": 2.4, "ಬರೋಲ್ಲ": 2.4, "ಅಂದ್ಬಿಟ್ಟು": 3.2, "ಸಖತ್ತು": 3.0,
        "ತುಂಬನೇ": 2.5, "ಚೆನ್ನಾಗೈತೆ": 2.5, "ಮಾಡ್ಬೌದು": 2.5, "ನೋಡ್ಬೋದಾಗಿದೆ": 3.5,
        "ಮೈಸೂರಲ್ಲಿ": 3.2, "ಕನ್ನಡನ": 3.0, "ಬಂದಿದ್ದೀವಿ": 2.6, "ಹೋಗಿದ್ದೀವಿ": 2.5,
        "ಮಾಡ್ಕೊಳ್ತೀವಿ": 2.6, "ಅದಾದ್ಮೇಲೆ": 2.6, "ಅಲ್ಲವಾ": 2.4, "ತಗೊ": 2.6,
    },
    "Karavali / Coastal": {
        "ಮಾರಾಯ್ರೆ": 4.0, "ಮಾರಾಯ": 3.8, "ಎಂತದು": 3.8, "ಎಂತಾ": 3.2,
        "ಬಪ್ಪ": 3.5, "ಹೋಪ": 3.5, "ಉಂಟಲ್ಲ": 3.8, "ಉಂಟು": 2.1,
        "ಏನಾಗ್ತದೆ": 2.8, "ಹೇಳುದಂದ್ರೆ": 3.8, "ತೆಗೆಯಬೌದು": 3.2, "ನೋಡಬೌದು": 3.2,
        "ಬಳಸ್ತೇವೆ": 3.0, "ಹೇಳೋದಿಲ್ಲ": 2.8, "ಈಗಿಂದು": 3.0, "ಕೊಡುವಂತದ್ದು": 2.8,
        "ಒಳ್ಳೆಯದಾಗ್ತದೆ": 2.6, "ಕೊಂಕಣಿ": 2.6, "ತಂಬುಳಿ": 3.2,
    },
    "Malnad & Central": {
        "ಹೋಗ್ತೇನೆ": 3.2, "ಎಂತಕೆ": 3.5, "ಅನ್ಕೊತಿನಿ": 3.0, "ತೆಗಿತೀನಿ": 3.2,
        "ಆಡೋಕ್ಕೆ": 2.8, "ಸೇವೆಗಳಿದ್ದಾವೆ": 3.2, "ಬೆಳೀತಕ್ಕಂಥ": 3.2, "ಬರೀತೀನಿ": 2.8,
        "ಅದರಾಗೆ": 3.2, "ಮಾಡ್ತಾರಂತೆ": 3.0, "ಹೇಳೋದಾದ್ರೆ": 2.8, "ಬರಿಬೋದು": 3.0,
        "ಅದಲ್ಲದೇನೆ": 3.0, "ಸಂಗತಿಗಳ್ನ": 3.0, "ಇಟ್ಟಿದ್ದೀರಾ": 2.8, "ಹೇಳುತ್ತೆ": 2.5,
    },
}

_REGIONAL_PHRASES: dict[str, dict[str, float]] = {
    "Kittur Karnataka": {"ಹೌದಾ ರೀ": 2.8},
    "Karavali / Coastal": {"ದಕ್ಷಿಣ ಕನ್ನಡ": 1.6},
}

_STD_NOUN_EXCLUDE = {"ವಿಸ್ತಾರ", "ವಕ್ತಾರ", "ಅವತಾರ", "ಪ್ರತಾರ", "ನಿರಂತರ", "ಮತದಾರ", "ಗುತ್ತಿಗೆದಾರ", "ಜಹಗೀರದಾರ"}

_MORPH_SUFFIX_RULES: dict[str, tuple[tuple[str, float], ...]] = {
    "Kittur Karnataka": (
        ("ತೈತಿ", 2.8), ("ೈತಿ", 2.4), ("್ಯಾರ", 3.0), ("್ತಾರ", 2.5),
        ("ಡ್ರಿ", 2.5), ("ವ್ರಿ", 3.0), ("ಡಕ್", 2.8), ("್ತವು", 2.5),
        ("ತತಿ", 2.8), ("ೊಳಗ", 2.6), ("ರದಾಗ", 3.0), ("್ನ್ಯಾಗ", 2.8),
    ),
    "Kalyana Karnataka": (("ದೇಳಿ", 3.2), ("ಾಗೇತಿ", 3.2), ("ತ್ತೇತಿ", 3.2)),
    "Old Mysuru": (("ಂಬನೇ", 2.5),),
}

_URBAN_KANGLISH_TOKENS = {
    "ಆಫೀಸ್", "ಮೀಟಿಂಗ್", "ಲಾಗಿನ್", "ಅಪ್ಲೋಡ್", "ಸಬ್ಸ್ಕ್ರೈಬ್", "ಪ್ರಾಬ್ಲಮ್", "ಪ್ರಾಜೆಕ್ಟ್",
    "ಸಾಫ್ಟ್‌ವೇರ್", "ಲ್ಯಾಪ್‌ಟಾಪ್", "ಅಪಾರ್ಟ್ಮೆಂಟ್", "ಡೆಡ್‌ಲೈನ್", "ಮ್ಯೂಟ್", "ಲೊಕೇಶನ್",
    "ವೀಕೆಂಡ್", "ಮಾರ್ನಿಂಗ್", "ಗ್ರೀನರಿ", "ಎಕ್ಸಿಬಿಷನ್", "ಕನ್ಫರ್ಮ್", "ಕ್ಯಾನ್ಸಲ್",
    "ಡೆಲಿವರಿ", "ಬೆಂಗಳೂರಲ್ಲಿ", "ಬೆಂಗಳೂರಿನಲ್ಲಿ", "ಚಾನೆಲ್", "ಕಮೆಂಟ್", "ಪಾಸ್ವರ್ಡ್",
    "ಇಂಟರ್ನೆಟ್", "ಡೌನ್‌ಲೋಡ್", "ಡೌನ್ಲೋಡ್", "ಇಂಜಿನಿಯರ್", "ಕಂಪ್ಯೂಟರ್", "ಮೆಟ್ರೋ", "ಟ್ರಾಫಿಕ್",
    "ಬ್ರೋ", "ಡ್ಯೂಡ್", "ಗಾಯ್ಸ್", "ಟೆನ್ಷನ್", "ಬ್ಯುಸಿ", "ಪೇಮೆಂಟ್", "ಅಕೌಂಟ್",
    "ಆರ್ಡರ್", "ಫ್ಯಾನ್", "ಬಿಲ್ಡಿಂಗ್", "ಫುಟ್ಪಾತ್", "ಬ್ರಿಡ್ಜ್", "ಸ್ಲಿಪ್ಪರ್ಸ್ಗಳ",
    "ವೆಲ್ಕಮ್", "ಎವ್ರಿ", "ಫ್ರೆಂಡ್ಸ್", "ಡಿಸ್ಕಸ್", "ಕ್ಲಿಕ್", "ಸ್ಟಾರ್ಟ್", "ವಿಡಿಯೋಸ್",
}

_CASUAL_PAN_TOKENS = {
    "ಮಾಡ್ತೀನಿ", "ಹೋಗ್ತೀನಿ", "ಬರ್ತೀನಿ", "ಕೇಳ್ತೀನಿ", "ಹೇಳ್ತೀನಿ", "ತಗೋ", "ತಗೊಳ್ತೀನಿ",
    "ಆಗ್ತದೆ", "ಬರ್ತದೆ", "ಹೋಗ್ತದೆ", "ಇರ್ತದೆ", "ಆಗುತ್ತೆ", "ಬರುತ್ತೆ", "ಹೋಗುತ್ತೆ",
    "ಗೊತ್ತಾಯ್ತು", "ಆಯ್ತಲ್ವ", "ಹ್ಞೂ", "ಗೊತ್ತಾ", "ಹೌದಾ", "ಮಾಡ್ಕೊಂಡು", "ತಗೊಂಡ್",
    "ಮಾಡ್ತಾರೆ", "ಬರ್ತಾರೆ", "ಹೇಳ್ತಾರೆ", "ಬಂದಿದ್ರು", "ಹೋದ್ರು", "ಬಂದ್ರು", "ಮಾಡಿದ್ರು",
}
_CASUAL_PAN_SUFFIXES = ("್ತೀನಿ", "್ತೀವಿ", "್ತಾರೆ", "್ತದೆ", "ುತ್ತೆ", "್ತಿಲ್ಲ", "ೋದು", "ೋಕ್ಕೆ", "್ಕೊಂಡು")

_FORMAL_TOKENS = {
    "ಮಾಡುತ್ತದೆ", "ಆಗುತ್ತದೆ", "ಬರುತ್ತದೆ", "ಇರುತ್ತದೆ", "ನೀಡುತ್ತದೆ", "ಬಳಸಲಾಗುತ್ತದೆ",
    "ಎನ್ನಲಾಗಿದೆ", "ಕರೆಯಲಾಗುತ್ತದೆ", "ಅಂತಾರಾಷ್ಟ್ರೀಯ", "ಪ್ರಧಾನಮಂತ್ರಿ", "ಸುದ್ದಿಗಾರರೊಂದಿಗೆ",
    "ಉಪಮುಖ್ಯಮಂತ್ರಿ", "ಮುಖ್ಯಾಂಶಗಳು",
}
_FORMAL_SUFFIXES = ("ುತ್ತದೆ", "ುತ್ತಾರೆ", "ುತ್ತೇವೆ", "ುತ್ತೇನೆ", "ಲಾಗುತ್ತದೆ")

_LATIN_IGNORE = {
    "utc", "gmt", "ist", "usb", "cpu", "gpu", "led", "lcd", "ram", "rom",
    "atm", "upi", "gst", "emi", "pin", "otp", "sim", "pdf", "app", "url",
    "uid", "sms", "mms", "bps", "fps", "mhz", "ghz", "khz", "wav", "mp3",
    "aac", "rgb", "std", "isd", "rto", "bbc", "cnn", "ndtv",
}


_KANGLISH_CAPTION_EXCLUDE = {"ಫೋಟೋ", "ಕಲರ್", "ಸೊ", "ಗಾರ್ಡನ್", "ಡೆಕೋರೇಷನ್", "ವೈಟ್", "ಗೇಟ್", "ಬಿಲ್ಡಿಂಗ್", "ಬೋರ್ಡ್", "ಪಾರ್ಕ್"}
_KANGLISH_WORDS_CACHE: set[str] | None = None


def _load_kanglish_cues() -> set[str]:
    global _KANGLISH_WORDS_CACHE
    if _KANGLISH_WORDS_CACHE is None:
        if KANGLISH_PATH.exists():
            raw = json.loads(KANGLISH_PATH.read_text(encoding="utf-8"))
            _KANGLISH_WORDS_CACHE = {k for k in raw.keys() if len(k) >= 3 and k not in _KANGLISH_CAPTION_EXCLUDE}
        else:
            _KANGLISH_WORDS_CACHE = set()
    return _KANGLISH_WORDS_CACHE


def macro_dialect_group(tag: str) -> str:
    c = canonical_district(tag)
    return _DISTRICT_TO_MACRO.get(c, c or "unknown")


def infer_text_region(text: str, extra_vocab: dict[str, str] | None = None) -> str:
    """Detect dialect region with exact-token matching, zero formal/casual overlap, Kanglish regional-guard, and Pan-Karnataka-Casual vs Standard/Formal separation."""
    import re
    scores: dict[str, float] = {}
    toks = re.findall(r"[\u0C80-\u0CFF]+|[A-Za-z0-9]+", text or "")
    tok_set = set(toks)
    for region, cues in _EXTENDED_DIALECT_PATTERNS.items():
        sc = sum(w for cue, w in cues.items() if cue in tok_set)
        if sc > 0:
            scores[region] = scores.get(region, 0.0) + sc
    for region, phs in _REGIONAL_PHRASES.items():
        sc = sum(w for ph, w in phs.items() if ph in text)
        if sc > 0:
            scores[region] = scores.get(region, 0.0) + sc
    for tok in toks:
        if len(tok) >= 5 and tok not in _STD_NOUN_EXCLUDE:
            for region, suf_list in _MORPH_SUFFIX_RULES.items():
                for suf, w in suf_list:
                    if tok.endswith(suf):
                        scores[region] = scores.get(region, 0.0) + w
                        break
        if extra_vocab:
            reg = extra_vocab.get(tok)
            if reg and reg in _EXTENDED_DIALECT_PATTERNS:
                scores[reg] = scores.get(reg, 0.0) + 1.0
    if scores:
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        if ranked[0][1] >= 2.4 and (len(ranked) == 1 or ranked[0][1] >= ranked[1][1] * 1.35):
            return ranked[0][0]

    # Urban/Code-Switched Kanglish ONLY when no regional dialect reached >= 2.0
    if max(scores.values(), default=0.0) < 2.0:
        latin_words = [t for t in toks if re.match(r"^[A-Za-z]{3,}$", t) and t.lower() not in _LATIN_IGNORE]
        u_hits = sum(1 for t in tok_set if t in _URBAN_KANGLISH_TOKENS)
        if len(latin_words) >= 2 or (any(len(w) >= 4 for w in latin_words) and (u_hits >= 1 or len(toks) >= 4)) or u_hits >= 2:
            return "Urban_Kanglish"

    if scores:
        return ""
    f_sc = sum(1 for t in tok_set if t in _FORMAL_TOKENS) + sum(1 for t in toks if len(t) >= 6 and t.endswith(_FORMAL_SUFFIXES))
    c_sc = sum(1 for t in tok_set if t in _CASUAL_PAN_TOKENS) + sum(1 for t in toks if len(t) >= 5 and t.endswith(_CASUAL_PAN_SUFFIXES))
    if f_sc >= 1 and c_sc == 0:
        return "Standard / Formal"
    if c_sc >= 1 and f_sc == 0:
        return "Pan-Karnataka-Casual"
    return ""


def cmd_export_shards(db_path: Path, out_dir: Path) -> None:
    """Export open balanced 9+ dialect-class JSONL shards with News cap, speaker propagation & ZeroShot_Holdout."""
    conn = sqlite3.connect(str(db_path), timeout=30)
    shard_dir = out_dir / "dialect_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for old_f in shard_dir.glob("*.jsonl"):
        old_f.unlink()

    cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
    sel_sc = "speaker_cluster" if "speaker_cluster" in cols else "-1"
    rows = conn.execute(
        f"SELECT clip_id, source, split, district, duration_sec, wav_path, gold_ref, {sel_sc} FROM clips WHERE status='GOLD' AND gold_ref != ''"
    ).fetchall()

    # Pass 1: text-level dialect identification + gather per-YT-video & per-speaker regional votes
    vid_votes: dict[str, dict[str, int]] = {}
    spk_votes: dict[int, dict[str, int]] = {}
    prelim: list[tuple] = []
    for cid, src, sp, dist, dur, wp, gref, spk_c in rows:
        # Drop non-Kannada (e.g., Hindi/Telugu) YouTube clips transliterated into Kannada script
        g_toks = set((gref or "").split())
        if len(g_toks & {"ಕೆಲಿಯ", "ಕೆಲಿಯೆ", "ಮೇರೆ", "ಕರೆಂಗೆ", "ಬತಾಜಿ", "ಕ್ಯಾ", "ನಹಿ", "ಹೋಗಾ", "ಕರ್ನಾ"}) >= 2:
            continue
        if any(m in gref for m in _NEWS_MARKERS):
            prelim.append((cid, src, sp, dist, "News_Broadcast", dur, wp, gref, spk_c))
            continue
        inferred = ""
        if src == "vaani_kanglish":
            inferred = infer_text_region(gref)
            if inferred in ("", "Pan-Karnataka-Casual", "Standard / Formal"):
                inferred = "Bengaluru / Kanglish"
        elif dist in ("", "unknown", "Pan-Karnataka-YT") or src == "yodas3":
            inferred = infer_text_region(gref)
        raw_tag = inferred if inferred else ("" if src == "yodas3" else dist)
        if cid.startswith("yodas3_kn_") and inferred and inferred not in ("Standard / Formal", "Pan-Karnataka-Casual"):
            parts = cid.split("_")
            if len(parts) >= 4:
                vid = parts[2]
                vid_votes.setdefault(vid, {})[inferred] = vid_votes.get(vid, {}).get(inferred, 0) + 1
        if spk_c is not None and spk_c >= 0 and raw_tag not in ("", "unknown", "Pan-Karnataka-YT", "Standard / Formal", "Pan-Karnataka-Casual"):
            spk_votes.setdefault(spk_c, {})[raw_tag] = spk_votes.get(spk_c, {}).get(raw_tag, 0) + 1
        prelim.append((cid, src, sp, dist, raw_tag, dur, wp, gref, spk_c))

    def _majority_region(vmap: dict[str, int] | None) -> str:
        if not vmap:
            return ""
        ranked = sorted(vmap.items(), key=lambda kv: -kv[1])
        tot = sum(vmap.values())
        if ranked[0][1] >= 1 and (len(ranked) == 1 or ranked[0][1] >= 0.6 * tot):
            return ranked[0][0]
        return ""

    # Tag & canonicalize (Propagating verified video/speaker regions onto general narration clips cleanly)
    tagged = []
    train_class_counts: dict[str, int] = {}
    spk_counts: dict[int, int] = {}
    news_kept = 0
    spk_dropped = 0
    propagated = 0
    max_news = max(20, int(0.05 * len(rows)))

    import re
    dangling_re = re.compile(r"^[\u0CBE-\u0CCD]")
    for cid, src, sp, orig_dist, raw_tag, dur, wp, gref, spk_c in prelim:
        if dangling_re.match(gref.strip()) or len(gref.strip()) < 5:
            continue
        if spk_c is not None and spk_c >= 0 and str(sp).startswith("train_"):
            if spk_counts.get(spk_c, 0) >= 10:
                spk_dropped += 1
                continue
            spk_counts[spk_c] = spk_counts.get(spk_c, 0) + 1
        is_news = any(m in gref for m in _NEWS_MARKERS)
        if is_news:
            if news_kept >= max_news:
                continue
            news_kept += 1
            tag = "News_Broadcast"
        else:
            if raw_tag in ("", "unknown", "Pan-Karnataka-YT"):
                prop = ""
                if cid.startswith("yodas3_kn_"):
                    prop = _majority_region(vid_votes.get(cid.split("_")[2]))
                if not prop and spk_c is not None and spk_c >= 0:
                    prop = _majority_region(spk_votes.get(spk_c))
                if prop:
                    raw_tag = prop
                    propagated += 1
                elif src in ("fleurs", "shrutilipi", "openslr79"):
                    raw_tag = "Standard / Formal"
                else:
                    raw_tag = "Pan-Karnataka-General"
            tag = canonical_district(raw_tag)
        kind = "train" if str(sp).startswith("train_") else "bench"
        if kind == "train":
            train_class_counts[tag] = train_class_counts.get(tag, 0) + 1
        tagged.append((cid, src, sp, tag, kind, dur, wp, gref))

    buckets: dict[str, list[dict]] = {}
    for cid, src, sp, tag, kind, dur, wp, gref in tagged:
        # Promote classes with >=30 train clips; hold smaller emerging dialects in ZeroShot_Holdout
        effective_tag = tag if (kind == "bench" or train_class_counts.get(tag, 0) >= 30) else "ZeroShot_Holdout"
        key = f"{kind}_{effective_tag}".replace(" ", "_").replace("/", "_")
        buckets.setdefault(key, []).append({
            "clip_id": cid, "source": src, "split": sp, "dialect_class": tag,
            "macro_class": macro_dialect_group(tag),
            "duration_sec": dur, "wav_path": wp, "ref": gref,
        })
    for key, items in sorted(buckets.items()):
        p = shard_dir / f"{key}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Exported {len(tagged)} GOLD clips (propagated={propagated}, news_kept={news_kept}, spk_capped={spk_dropped}) across {len(buckets)} dialect-class shards -> {shard_dir}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--fts-db", type=Path, default=DEFAULT_FTS_DB)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-fts")
    s2 = sub.add_parser("rescue-ctc")
    s2.add_argument("--batch-size", type=int, default=400)
    s3 = sub.add_parser("rescue-triple")
    s3.add_argument("--batch-size", type=int, default=200)
    s3b = sub.add_parser("cluster-speakers")
    s3b.add_argument("--batch-size", type=int, default=400)
    s3b.add_argument("--sim-thresh", type=float, default=0.85)
    s3b.add_argument("--max-per-cluster", type=int, default=10)
    s4 = sub.add_parser("export-shards")
    s4.add_argument("--out-dir", type=Path, default=DEFAULT_DB.parent)
    args = p.parse_args()

    if args.cmd == "build-fts":
        build_fts_index(args.fts_db)
    elif args.cmd == "rescue-ctc":
        cmd_rescue(args.db, args.fts_db, args.batch_size)
    elif args.cmd == "rescue-triple":
        cmd_rescue_triple(args.db, args.fts_db, args.batch_size)
    elif args.cmd == "cluster-speakers":
        cmd_cluster_speakers(args.db, args.db.parent, args.batch_size, args.sim_thresh, args.max_per_cluster)
    elif args.cmd == "export-shards":
        cmd_export_shards(args.db, args.out_dir)


if __name__ == "__main__":
    main()
