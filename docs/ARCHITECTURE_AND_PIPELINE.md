# Mallige — Engineering Story, Pipeline & Architecture Tradeoffs

> How we went from noisy crowd-sourced Kannada speech to a multi-teacher, dialect-first, offline streaming ASR pipeline (`~265 MB`) — and every tradeoff along the way.

---

## 1. The Core Problem
Big top-down multilingual models (and global Whisper checkpoints) optimize for broad standard speech across dozens of languages. On everyday **regional Kannada** (*Belgaum, Kalaburagi, Koppal, Yadgir, Kundapura, Old Mysuru, Urban Kanglish*), they routinely fail — misrecognizing accented Kannada as neighboring scripts/languages or losing regional vocabulary.

**Mallige's bet:** go **bottom-up and dialect-first** on Kannada first, keeping the shipped desktop engine **100% offline, streaming, and lightweight (`~265 MB`)**.

---

## 2. Evolution of the Data & Model Pipeline (`v2 → v3 → Next`)

### Stage A — Error-Slice Diagnosis (827 Held-Out Multi-Accent Clips)
- Measured per-district CER/WER across `827` frozen held-out clips before touching any training recipe.
- Found a **~3× WER spread** between cleanest regions (`Mandya ~18.9%`, `Bidar ~19.1%`, `Dakshina Kannada ~19.9%`) and hardest regions (`Koppal ~56.1%`, `Yadgir ~53.3%`, `Gadag ~52.5%`, `Haveri ~52.3%`, `Kanglish ~50.0%`).
- **Key discovery:** Raw crowd-sourced references often contained misspelled English loanwords (`ಮೂಸೆಯಂ` vs `ಮ್ಯೂಸಿಯಂ`, `ಅರಂಜಿಮೆಂಟ್` vs `ಅರೇಂಜ್ಮೆಂಟ್`, `ಥೇಟರ್` vs `ಥಿಯೇಟರ್`) — meaning the ASR teacher was frequently cleaner than the original dataset labels.

### Stage B — 4-Stage Neural Audio Cleaning
1. **`HTDemucs` (`--two-stems=vocals`):** Strips background music and non-vocal beds before ASR listens.
2. **`DeepFilterNet3` (48 kHz → 16 kHz):** Removes room echo, reverb, and mic hiss.
3. **`RMS` normalization (`target_rms=0.1`):** Equalizes quiet and loud recordings without clipping.
4. **`Silero VAD`:** Measures true human speech coverage and slices cleanly with speech padding.

### Stage C — Non-Destructive Multi-Signal Audit & Edge-SFX Trimming
Instead of blindly deleting imperfect clips:
- **Full-clip 2s sliding `AST AudioSet` (`MIT/ast-finetuned-audioset-10-10-0.4593`):** Detects singing, music beds, and short `< 1s` comedy/SFX bursts (`quack`, `drum`, `laughter`, `boom`, `gasp`, `sigh`) that 10s classifiers average out.
- **25 ms Cosine Edge-SFX Trimming:** Leading/trailing SFX bursts are trimmed non-destructively while keeping clean speech intact.
- **3-Tier Classification:** `KEEP_CLEAN`, `REVIEW_BORDERLINE` (salvageable), and `QUARANTINE_BAD` — nothing is silently destroyed.

### Stage D — Multi-Teacher Consensus (`IndicConformer-600M` + `Whisper` + LLM)
Each clip is cross-checked by independent "ears":
1. **`IndicConformer-600M` RNNT:** Primary Kannada & rural dialect backbone (fluent phrasing).
2. **`IndicConformer-600M` CTC:** Frame-independent check with no LM hallucination bias (exposes dropped words, singing, and garbled audio via `RNNT ↔ CTC` similarity).
3. **`Whisper-large-v3-turbo` (selective cross-check):** Triggered on disagreements / high-Kanglish clips to rescue English loanwords (`TikTok`, `reunion`, `Flipkart`).
   - *Lesson learned:* Unprompted Whisper can hallucinate neighboring languages (Tamil, Indonesian, English) on heavy Kannada accents — always force `language="kn"` and filter `kannada_ratio < 0.40` or repeat loops before consensus!
4. **LLM Consensus Repair (Disagreements Only):** Merges `(orig, RNNT, CTC, clean_whisper)` into one faithful **single-script Kannada** target — fixing phonetic typos while **strictly preserving authentic regional dialect words**.

---

## 3. Key Architecture & Product Tradeoffs

| Decision | Choice Made | Rejected Alternative | Why / Tradeoff |
| :--- | :--- | :--- | :--- |
| **Kanglish script** | Keep **Kannada script** in ASR training; convert `ಫ್ಲಿಪ್ಕಾರ್ಟ್ → Flipkart` at **runtime** | Mixed Kannada + Latin targets during training | Mixing two alphabets splits probability mass and hurts CER/WER + `5-gram ARPA`. Runtime conversion is reversible and user-toggleable without retraining. |
| **Shipped desktop model** | Distill all teachers into **1 `65M` Streaming Zipformer-RNNT+CTC (`~265 MB`)** | Ship `IndicConformer-600M` + `Demucs` + `Whisper` (`~5 GB`) | Desktop dictation needs `< 200 ms` streaming latency and low RAM/battery. Multi-condition noisy-to-clean training bakes denoising/SFX rejection into the `65M` encoder. |
| **Dataset balancing** | Cap `Standard / Formal` at **`22%`**, upweight hardest regional districts, prune boilerplate | Train on raw skewed `173h` pool (`45%+` formal) | Raw pools overfit to textbook Kannada. Downsampling formal + weighted sampling lifts rural dialect accuracy without hurting standard speech. |
| **Evaluation hygiene** | Freeze **`827` held-out multi-accent clips** (`0` leakage checks on every shard) | Evaluate on random splits or AI-repaired refs | Guarantees honest, apples-to-apples CER/WER comparison across model generations. |
| **Desktop stack** | **Tauri v2 + Rust + React 19 + ONNX Runtime + `5-gram ARPA`** | Electron / cloud-only API | Native tray & floating pill, minimal idle RAM, 100% offline privacy, and future ARM64 Android portability using the same quantized model. |

---

## 4. Target End-State (Desktop & Model Roadmap)
1. **Complete dataset audit + repair + dialect-preserving prune** → locked, leak-free training pool.
2. **Distill & train `65M` Streaming Zipformer-RNNT+CTC** + refreshed `5-gram ARPA` LM.
3. **Verify on all `827` held-out clips** against `v3` baseline (`11.71% CER / 39.60% WER`).
4. **Desktop polish:** Dynamic Island-style floating pill, Tailwind v4 + `shadcn/ui`, toggleable Kanglish formatter, and personal dictionary.

---

## 5. UX Inspiration: Hex-Style "Invisible Utility" Design
Inspired by **Hex** (`kitlangton/Hex` → `anomalyco/hex`), `Mallige`'s desktop UX follows an **"invisible utility"** philosophy rather than a heavy chat/dashboard app:
- **Zero-friction tray-first life:** Launches silently to the system tray (`visible: false`) with no login wall; only the compact floating pill appears while speaking.
- **Hold-or-Tap single hotkey:** Hold for quick 2-second replies, or double-tap/tap to lock hands-free long dictation — backed by a strict deterministic state machine (`Idle → Listening → Transcribing → Pasting`) so fast key presses never jam the mic.
- **Universal cursor-drop:** OS-level paste works across *every* app (IDEs, terminals, WhatsApp, browsers) without per-app integrations.
- **Deterministic substitutions:** Post-processes output with ZWNJ rules, `spelling_normalizer.json`, personal dictionary, and the toggleable **Kanglish formatter**.
- **Where `Mallige` goes beyond Hex:** Instead of generic Whisper/Parakeet (which struggle on Indian regional accents), `Mallige` pairs Hex-grade minimalism with a dedicated **Kannada dialect-first `65M` Streaming Zipformer-RNNT + `5-gram ARPA`** engine.
