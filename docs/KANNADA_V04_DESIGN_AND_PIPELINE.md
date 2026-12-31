# Mallige `v0.4` Kannada ASR — Complete Engineering Design & Automation Report

> **Scope Lock (`v0.4`):** **100% Kannada & Kannada Dialects only.** Other South Indian languages (`ta`, `te`, `ml`) are deferred until the Kannada `TinyASR` (`Zapformer-c6` INT4 `.tzf.gz`) model beats stock `TelegramMessenger/TinyASR` (`ta-te-kn-ml.tzf`) across all **9+ dialect classes** and zero-shot holdouts.

---

## 1. Current Verified Baseline (Ground Truth as of `task-1608`)

| Metric / Asset | Current Verified State | Location |
| --- | --- | --- |
| **Gold Verified Clips** | **`2,443` `GOLD`** (`948` TinyASR auto, `643` 600M CTC+FTS5, `487` Vaaya Gemma, `235` Dual-ASR, `120` GT-Verified, `9` ROVER-3T, `121` prefiltered out) | `ml/data/gold_bench_v2/pipeline_state.db` |
| **Pending `NEEDS_LLM`** | **`1,090` clips** (queued for 4th-teacher + daily quota rotator) | `ml/data/gold_bench_v2/pipeline_state.db` |
| **Dialect Shards Exported** | **`53` JSONL shards** (`mallige_dialect_shards_v2.tar.gz` synced to HF `nithyanandagowda/mathadu-mallige-kannada-shards-v2`) | `ml/data/gold_bench_v2/dialect_shards/` |
| **Raw Rural Pool Ready** | **`56` Zstd Parquet shards (`55,441` clips, `~116.9h`)** from `IndicVoices`, `Vaani`, `Shrutilipi`, `Kathbath`, `FLEURS` (`1,527` ingested from shards `0–1`, `473` dropped) | `ml/data/v3_master_balanced/` |
| **Unseen Open Pool** | **`12` shards (`~100 GB`, `CC-BY-4.0`)** `espnet/yodas3` (`kn`) | HuggingFace `espnet/yodas3` |
| **Local Lexicons & FTS5** | **`222,621`** Kannada words + **`2,028+`** Kanglish pairs + **`125`** dialect mappings + **`148,521`** ARPA 1-grams | `ml/data/gold_bench_v2/lexicon_fts.db` |
| **Local Disk Free** | **`206.7 GB` free** (`48.35 GB` redundant caches reclaimed) | Workspace disk |
| **Kaggle Smoke Test (`v9`)** | Trained **500 steps (`1000→1500`) in 32 min with 0 OOM** (`--max-duration 240`), stopped on `lhotse` `require_graph_restorable_sources` at `save_checkpoint` | `ml/kaggle_tinyasr_finetune/train_tinyasr_kn.py` |

---

## 2. Whispered Speech & Multi-Speaker Audio: `v0.4` vs. `v0.5` Decision

| Capability | Recommendation | Engineering Rationale |
| --- | --- | --- |
| **Whispered Speech (unvoiced / F0-absent)** | **Gain perturbation (`-15 dB` to `+6 dB`) in `v0.4`; true whisper training in `v0.5`** | True whispered speech lacks vocal-fold pitch harmonics (`F0`). Training a compact `~38 MB` `Zapformer` heavily on scarce/synthetic whispers risks degrading normal-voice dialect prosody. Random gain scaling (`-15 dB` to `+6 dB`) covers quiet/distant laptop mics safely in `v0.4`. |
| **Multi-Speaker / Background Chatter** | **Light background babble (`10–20 dB` SNR) in `v0.4`; full overlap/diarization in `v0.5`** | `TinyASR` is a single-speaker transducer (`1` transcript per clip). Training on equal-volume (`0 dB`) 2-speaker overlap teaches the decoder to jump between speakers or drop words. Mixing `MUSAN` background speech/noise at `10–20 dB` SNR hardens office/café dictation without hurting single-speaker accuracy. |

---

## 3. End-to-End Architecture (Offline PC ↔ HuggingFace ↔ Kaggle `2× T4`)

```
[v3_master_balanced (56 shards)] + [espnet/yodas3 kn (12 shards)]
                     │
                     ▼  (OFFLINE PC: 4 threads, thermal cool-downs, $0 API)
  1. Prefilter: drop `--` truncations, <1.2s / >15s, canonicalize districts
  2. Dedup: News_Broadcast flag (<=5%) + 1024-dim cosine>0.85 speaker cap (<=10/anchor)
  3. 4-Teacher + Phonetic GT Rescue:
       TinyASR + 600M (CTC+RNNT) + Whisper-v3-turbo + MMS-1B
       + FTS5 phonetic equiv + ARPA + cross-clip frequency (`local_gt_verified`) + ROVER
  4. Speaker-Disjoint 9+ Class Tagging -> train_*.jsonl (HF) & ZeroShot bench_*.jsonl (Local)
                     │
                     ▼  (DAILY QUOTA ROTATOR: OS Task Scheduler, 0 chat tokens)
  Unresolved `NEEDS_LLM` -> Vaaya Gemma-4-26B / Gemini -> `429` checkpoint & exit 0
                     │
                     ▼  (KAGGLE 2× T4 GPU: 100% Kannada)
  Zapformer-c6 (`ta-te-kn-ml` float32) + 9-Class MIX_JSON (80% old + 20% yodas3)
  + SpecAugment + Speed(0.9-1.1x) + Gain(-15..+6dB) + 8kHz HFP + MUSAN(5-20dB) + 5% empty
  -> Checkpoint Soup -> 600-step QAT -> INT4 `mallige-kn-v04.tzf.gz` (~28-38 MB)
                     │
                     ▼  (OFFLINE RELEASE GATE)
  Benchmark vs stock TinyASR / 600M / Whisper across all 9+ classes + ZeroShot + <200ms CPU
  -> Ship in Mallige Desktop (<30 MB) + Static WASM Web Demo (`sw.js`)
```

---

## 4. Open 9+ Dialect Classes & Balancing Weights

### 4.1 Canonicalization & Open-Class Guardrails
- **District Alias Normalization:** `Bijapur` → `Vijayapura`, `Gulbarga` → `Kalaburagi`, `Belgaum` → `Belagavi`.
- **Open-Class Promotion Rule:** Any newly discovered region/micro-dialect (e.g., `Havyaka`, `Kundapura`, `Beary/Tulu-Kannada`, `Soliga`) is promoted to its own weighted training class once it reaches **`>= 30` verified clips across `>= 3` distinct speakers**. Clips below that threshold remain tagged in metadata and are held in **`ZeroShot_Holdout`** for benchmarking.

### 4.2 Target Training Weights (`MIX_JSON`, 100% Kannada)

| Class | Source Mix | Target Weight | Purpose |
| --- | --- | ---: | --- |
| **Standard / Formal** | `v3_master_balanced` + `FLEURS` replay | **`0.20`** | Preserves clean office dictation, punctuation, and numerals |
| **Kittur Karnataka** | `IndicVoices` + `Vaani` + `yodas3` | **`0.18`** | Belagavi, Dharwad, Bagalkot, Vijayapura, Gadag, Haveri, UK |
| **Kalyana Karnataka** | `IndicVoices` + `Vaani` + `yodas3` | **`0.18`** | Kalaburagi, Bidar, Yadgir, Raichur, Koppal, Ballari, Vijayanagara |
| **Old Mysuru** | `IndicVoices` + `Vaani` + `yodas3` | **`0.11`** | Mysuru, Mandya, Hassan, Chamarajanagar, Tumakuru, Ramanagara |
| **Kanglish / Urban** | `yodas3` + `vaani_kanglish` | **`0.10`** | Everyday code-switching (`traffic`, `meeting`, `budget`, `laptop`) |
| **Malnad & Central** | `IndicVoices` + `Vaani` | **`0.09`** | Shivamogga, Chikkamagaluru, Davanagere, Chitradurga |
| **Karavali / Coastal** | `IndicVoices` + `Vaani` | **`0.07`** | Dakshina Kannada, Udupi (coastal prosody & Tulu-Kannada) |
| **Bengaluru & East** | `IndicVoices` + `Vaani` | **`0.05`** | Bengaluru Rural, Kolar, Chikkaballapura |
| **Kodagu / Border** | `IndicVoices` + `ZeroShot` | **`0.02`** | Protects thin border/Kodava-accented Kannada from underfitting |
| **News_Broadcast** *(cap)* | Filtered `yodas3` | **`<= 0.05` cap** | Prevents TV anchor voices from flooding everyday speech |

---

## 5. Daily Free-Quota Automation (Zero Antigravity Token Burn)

Instead of overnight agent timers (which waste chat tokens):
1. **Resumable Local Worker (`ml/run_daily_quota_worker.py`):**
   - Runs as a plain OS background script (Windows Task Scheduler, e.g. daily at `06:00 IST` after quota reset).
   - Pulls next `NEEDS_LLM` batch from `pipeline_state.db` (`WAL` mode, `timeout=30`), rotates across `Vaaya Gemma-4-26B` (`google/gemma-4-26b-a4b-it:free`) and `Gemini` (if enabled), commits every clip, writes a 1-line summary to `.agents/WORKLOG.jsonl`, and **exits `0` immediately on `429`/quota exhaustion** so the next day resumes from the exact next clip.
2. **Offline Local Rescue (`ml/run_master_pipeline.py`):**
   - Runs `TinyASR` + `600M CTC/RNNT` + `Whisper-v3-turbo INT8` (disputed only) + `MMS-1B` + `FTS5` + `ROVER` with `OMP_NUM_THREADS=4` and automatic `12s`/`18s` thermal cooling pauses.

---

## 6. Known Blocker Fix for Kaggle `v10`

`v9` proved `Zapformer-c6` trains cleanly on a `15 GB` T4 at `--max-duration 240` (`500` steps in `32 min`, zero OOM), failing only at `save_checkpoint` (`icefall/checkpoint.py:88` → `lhotse/dynamic_bucketing.py:226` `require_graph_restorable_sources`).

**Exact `v10` Fix:**
1. Ensure `lhotse` cuts loaded via `mix.json` are lazy/restorable (or pass `--use-lazy-cuts` / pin compatible `lhotse` behavior in `train_tinyasr_kn.py` before launching `finetune.sh`, and also forward `--max-duration 240` inside `qat_and_export.sh` so QAT doesn't default back to `1200` and OOM).
2. Add on-the-fly **`8 kHz` HFP**, **`-15..+6 dB` gain**, **`MUSAN`/BGM (`5–20 dB`)**, and **`5%` empty-target noise cuts**.

---

## 7. Release Gate (`v0.4` Ship Criteria)

`mallige-kn-v04.tzf.gz` ships **only if**:
1. **Beats stock `ta-te-kn-ml.tzf`** on normalized `WER`/`CER` across **all 9+ dialect classes** and the **Zero-Shot Holdout** in `Gold Benchmark v2`.
2. **No regression** (`<= +0.5%` CER) on `Standard / Formal` (`FLEURS`).
3. **Model size `<= 38 MB`** (`.tzf.gz` INT4) and **CPU median latency `< 200 ms`** on 3s–10s utterances.
