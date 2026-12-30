# Mallige — South India & Multi-Language Pipeline Plan (`kn · ta · te · ml`)

> **Core Moat:** Offline, `< 30 MB` installer + downloadable `~38 MB` pure-Rust `TinyASR` (`Zapformer` INT4) packs that accurately understand **rural & regional Indian accents** — backed by dialect-balanced open corpora, multi-teacher consensus, and per-language `5-gram` KenLM + open lexicons.

---

## 1. Strategic Principles
1. **One Dialect-Balanced Pack per Language / Family (Never 30 Micro-Models):**
   - Ship **`ta-te-kn-ml.tzf.gz` (`~38 MB` INT4)** as the default South India engine (pure Rust `tinyasr`, built-in `Silero VAD`, `~45 MB` RAM), with **`IndicConformer-120M` (`~130–160 MB` INT8)** as an optional high-accuracy pack.
2. **100% Open, Reproducible Data (Zero Private Scrapes):**
   - Combine **`espnet/yodas3`** (`CC-BY-4.0`, real YouTube acoustics) + **`ai4bharat/IndicVoices`** (`CC-BY-4.0`) + **`ARTPARK-IISc/Vaani`** (`CC-BY-4.0`, district-tagged) + **`ai4bharat/Shrutilipi`** + **`OpenSLR`** (`79/65/66/63`) + **`google/fleurs`** (frozen held-out eval).
3. **Skip Heavy Studio Denoising on Clean Corpora:**
   - Run `AST AudioSet` + `Silero VAD` + `25 ms` edge-trim **only** on YouTube/noisy web audio (`yodas3`); keep `IndicVoices`/`Vaani` raw and inject `40%` on-the-fly **real-mic augmentation** (`8 kHz` Bluetooth, synthetic RIR `60–160 ms`, fan/room noise `SNR 8–20 dB`) during training.
4. **Keep the Core App Lean & Modular:**
   - When expanding beyond Kannada, split `ml/` into **`Gowda1007/mallige-asr`** (parameterized `--lang` training factory + `packs.json` manifests), keeping `Gowda1007/mallige` pure Tauri + Rust + React.

---

## 2. Automated 5-Stage Pipeline (Per Language `--lang kn|ta|te|ml`)

### Stage 1 — Stream & Dialect-Balance (`0` GPU hrs)
- Stream `IndicVoices` + `Vaani` + `yodas3` + `OpenSLR` (`~30–60h` per language).
- Freeze **`google/fleurs` (`<lang>`)** + a **multi-district held-out slice** (`0` overlap via audio MD5 + normalized text guard).
- Cap formal/broadcast share (`<= 22%`) and upsample underrepresented rural districts.

### Stage 2 — Multi-Teacher Transcript Audit (`Kaggle 2× T4`)
Run independent teachers on every non-eval clip:
1. **`IndicConformer` (CTC + RNNT)** — primary Indic acoustic & rural vocabulary teacher.
2. **`TinyASR` (`ta-te-kn-ml`)** — student baseline check & timestamp/punctuation signal.
3. **Selective `Whisper-large-v3-turbo` (`language="<lang>"` forced)** — triggered on disagreements / code-switched clips only (`kannada/target_script_ratio` guard).

### Stage 3 — Daily Free-Quota LLM Consensus Repair (`0` GPU hrs)
- Auto-accept clips where teachers agree (`sim >= 0.85`).
- Batch **disagreements only** to free-tier LLM pool (`Gemini` + `Vaaya Gemma-4-26B` + `Groq` + `OpenRouter`) on a daily quota schedule:
  - Fix spelling/sandhi typos and loanword errors.
  - **Strictly preserve authentic rural dialect words** (never "standardize" regional vocabulary).

### Stage 4 — Fine-Tune `TinyASR` (`Zapformer` FP32 → INT4 `.tzf.gz`)
- Start from `TelegramMessenger/TinyASR/checkpoints/float32/ta-te-kn-ml/model.safetensors` (`Apache-2.0`).
- Fine-tune jointly on balanced `kn + ta + te + ml` with `40%` real-mic noise/RIR/`8 kHz` augmentation + SpecAugment.
- Apply QAT (`fake_quant.py`) and export **`south-india-v1.tzf.gz` (`~38 MB` INT4)**.

### Stage 5 — Per-Language `5-Gram` KenLM + Open Lexicon + Codec
Modular per-language bundle (`packs/<lang>/`):
- **`lexicon.db`:** Open dictionary (`Alar` + district lexicons for `kn`; equivalent open Wiktionary/IndicCorp/university wordlists for `ta`, `te`, `ml`).
- **`5gram.arpa`:** Pruned KenLM trained on cleaned transcripts + open corpus (`0` eval leaks) — shared by **both** ASR beam rescoring and hand-typing next-word suggestions.
- **`codec` + `postproc`:** Language-agnostic Rust trait in `crates/` with pluggable phonetic/DTP maps (Nudi/Baraha for `kn`, Bamini/TAB for `ta`, Anu for `te`, ML-TTKarthika for `ml`).

---

## 3. Apples-to-Apples Release Gate (Before Shipping Any Pack)
1. **`google/fleurs` Parity:** Beat `TinyASR`'s published baseline (e.g., Kannada `< 19.01% WER / < 6.08% CER`).
2. **Rural District Gate:** Beat baseline across all held-out districts (closing `Vijayapura / Bagalkot / Haveri / Gulbarga` style gaps).
3. **Real-Mic Gate:** Pass `50+` self-recorded noisy laptop & `8 kHz` Bluetooth HFP clips.
4. **Footprint Gate:** Pack `<= 45 MB` (`TinyASR` tier) or `<= 160 MB` (`IndicConformer-120M` tier), CPU latency `< 200 ms` streaming.

---

## 4. Scaling to Community Contributors (Creators & Native Linguists)
Each new Indian language needs **zero core Rust changes** — only 1 contributor PR adding `languages/<lang>.json`:
- **Audio sources:** `IndicVoices` + `Vaani` + `yodas3` language codes.
- **Open lexicon & `5-gram` corpus:** Open dictionary + Wikipedia/Wiktionary + dialect wordlist (curated by native creators like `pkp3232` for Kannada).
- **Optional typing/DTP map:** Phonetic + regional layout + legacy font table.
