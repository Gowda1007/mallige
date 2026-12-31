# Mallige ASR — Complete End-to-End Master Architecture (Zero-Trust Re-Audit → Dream Kannada Model)

> **Core Mandate:** Treat all existing machine transcripts, dialect tags, and SQLite lexicons as **untrusted hypotheses**, NOT ground truth. Purge every non-open/social clip, isolate ShareAlike (`CC-BY-SA` / `ODbL`) vs permissive (`CC-BY-4.0` / `CC0` / `MIT` / `Apache-2.0`) assets for clean desktop + mobile distribution, cover all **31 Karnataka districts + border dialects**, solve **homophones, dragged matras, BGM/singing, field interviews, and 8 kHz Bluetooth HFP**, and run heavy neural passes on **Kaggle `2× T4` (`30h/week`)** with **automatic quota-resumable checkpoints**.

---

## 0. Forensic Audit of Past Bugs Found on Disk & HF (Why Re-Auditing Everything Matters)

| Asset Inspected | Verified Bug / Defect Discovered | Mandatory Fix in This Pipeline |
|---|---|---|
| `ml/data/v3_master_balanced/` (`56` shards, `55,441` clips, `124.06h`) | Still contains **`221` `youtube_region`** clips + **`56` `Creator:pkp3232`** tags; districts split across legacy/modern aliases (`Bijapur 3,928` vs `Vijayapura 43`, `Belgaum 5,844` vs `Belagavi 2`, `Gulbarga 456` vs `Kalaburagi 3`); **`23,995` clips (`57.2h`) have empty district `""`**; **`Haveri (20)`, `Bengaluru Urban (15)`, `Kodagu (13)`** severely under-represented; `~21%` corrupt transcripts (`--`, dangling matras) in shards `0–19`. | **Purge `youtube_region` / social creators completely**; canonicalize all 31 districts; pull fresh thin-district speech from `Vaani` / `IndicVoices` / `RESPIN` / field news vox-pop; gate corrupt text & acoustics before training. |
| HF `final_dataset_v4/manifest_report.json` (`86` shards, `85,848` clips, `172.68h`) | **`Standard / Formal` exploded to `67.9%` (`58,320` clips / `114.6h`)**; **`Kanglish / Urban` had `0` clips** (`max(1,0)` bug produced absurd `6867.84×` weight); `Bengaluru & East` had only `588` clips; **`dropped_ai: 2`** shows almost no machine error pruning actually occurred. | Reconstruct from unpruned `audit_v4` (`88` shards) + `v3_master_balanced` (`56`) + new open corpora with **zero hardcoded zero-division weights** and verified code-switch detection. |
| `ml/data/kannada_32district_lexicon.db` (`89,684` words, `153,841` district entries) | **`Unknown` is the largest bucket (`24,175` words, freq `104,039`)**; `Bijapur` (`15,262`) & `Vijayapura` (`144`) split; noisy ASR typos & `--` artifacts entered `words` without morphological validation. | **Re-build from scratch as `mallige_lexicon_v5.db`** using only `>= 2` source-attested words + `kannada_grammar.py` stem verification + canonical 31-district mapping. |
| `ml/data/kannada_ai_suite.db` & `mallige_lexicon.db` | `alar_entries` (`156,650`) is **`ODbL-1.0`** (database ShareAlike!); `mallige_lexicon.db` has **`dialects = 0` rows, `loanwords = 18` rows**. | Keep `Alar` (`ODbL-1.0`) **strictly as an offline auditor tool** — never copy `ODbL` tables directly into closed/MIT app binaries unless publishing the DB under `ODbL`. |
| Historical class-map mismatch (`prune_and_pack_final.py`) | Mapped `Uttara Kannada` → `Karavali`, `Kodagu` → `Old Mysuru`, and missed distinct `Kodagu / Border` protection. | Unified 31-district table separating `Kodagu / Border` and coastal vs malnad border nuances cleanly. |

---

## 1. 100% Copyright & Redistribution License Matrix (Desktop + Mobile App Safe)

Every corpus is tagged `tier=permissive` or `tier=sharealike` at ingest so **no unlicensed or restrictive clip ever enters training or redistribution**:

| Corpus / Asset | Scope & Estimated Kannada Size | Verified License | Redistribution Rule for Mallige Apps |
|---|---|---|---|
| **AI4Bharat `IndicVoices` + `IndicVoices-R`** | Conversational & regional districts (~100h+ raw / enhanced) | **`CC-BY-4.0`** | **Tier A (Permissive):** Commercial + closed/open app packaging OK with attribution. |
| **IISc / ARTPARK `Project Vaani`** | **District-level rural speech** across Karnataka | **`MIT` / `CC-BY-4.0`** | **Tier A (Permissive):** Best rural district backbone. |
| **IISc SPIRE `RESPIN`** | Dialectal Kannada ASR corpus | **`CC-BY-4.0`** | **Tier A (Permissive):** Fills thin rural & dialectal gaps. |
| **IISc SPIRE `SYSPIN`** | Studio-clean multi-speaker Kannada | **`CC-BY-4.0`** | **Tier A (Permissive):** Clean acoustic anchor & synthetic augmentation base. |
| **AI4Bharat `Shrutilipi`** | Broadcast/clean speech (`2,451`+ clips) | **`CC-BY-4.0`** | **Tier A (Permissive):** Apply conservative ED-1 spell repair where needed. |
| **`espnet/yodas3` (`kn`)** | Open YouTube `CC-BY` web speech (`12` shards, `~100 GB`) | **`CC-BY-4.0`** | **Tier A (Permissive):** Use word-timestamp slicing + anchor-stripping diarization. |
| **Google `FLEURS` (`kn_in`)** | Clean formal eval & replay (`1,206` clips) | **`CC-BY-4.0`** | **Tier A (Permissive):** Clean formal baseline & validation slice. |
| **Mozilla `Common Voice` (`kn`)** | Crowdsourced Kannada speech | **`CC0`** (Public Domain) | **Tier A (Permissive):** Zero restrictions. |
| **`OpenSLR-28` (RIRs) & `OpenSLR-17` (`MUSAN`)** | Room Impulse Responses + Music/Speech/Noise | **`Apache-2.0` / `CC-BY-4.0`** | **Tier A (Permissive):** Safe for reverb, cafe chatter, and BGM mixing. |
| **`GTSinger` / `MUSAN music` + Vocal/Synth** | Singing techniques / CC instrumental stems | **`CC-BY-4.0` / open academic** | **Tier A:** Use instrumental beds + vocal stretch (verify non-commercial flags before bundling!). |
| **`OpenSLR-79` (`4,400` clips) & `Kathbath`** | Multi-speaker read speech (`41.3h` + `8.8h`) | **`CC-BY-SA-4.0`** | **Tier B (ShareAlike):** Trained neural weights carry no binary lock, **but** isolate Tier-B from any redistributed open *dataset* unless shared under `CC-BY-SA-4.0`. |
| **`Wikipedia kn` (`20231101.kn`) & `Alar`** | Reference vocabulary (`156k` entries) | **`CC-BY-SA-4.0` / `ODbL-1.0`** | **Offline Audit-Only:** Use strictly to verify spelling during curation; **never** bundle verbatim inside closed app DBs *(note: `src-tauri/src/asr.rs` currently resolves `suite_db = kannada_ai_suite.db` — remove from release bundle or ship under `ODbL-1.0` attribution!)*. |
| **`youtube_region` (`221`), `Creator:pkp3232` (`56`), `mallige tts & asr/scrape-audio/`, TV/Film scrapes** | Unlicensed / scraped audio & transcripts | **Unverified / Copyrighted** | **Audio & Transcripts PURGED (`0` clips).** *Isolated general vocabulary words/dialect spellings derived during earlier research may be retained cleanly in the audited lexicon (no copied sentences), since single words are non-copyrightable linguistic facts.* |

### Filling the Casual / Social / Thin-District Gap Openly (Zero Unlicensed Scrapes)
- **Spontaneous web/conversational speech:** `espnet/yodas3` (`kn`, 12 shards `~100 GB`) + `VoxLingua107` (`kn` pseudo-labeled via 4-teacher agreement) + `IndicVoices` extempore/conversational + `Project Vaani` (`MIT/CC-BY-4.0`, targeted re-pull for thin districts: `Bengaluru Urban`, `Haveri`, `Kodagu`, `Raichur`, `Bagalkot`, `Yadgir`).
- **Regional dialectal & studio speech:** `RESPIN` (`CC-BY-4.0`), `SYSPIN` (`CC-BY-4.0`), `Common Voice kn` (`CC0`), `SPICOR` / Spoken-Tutorial (`CC-BY-4.0`).

---

## 2. Complete Challenge Coverage (Beyond Homophones — Full 2-Workspace Synthesis)

### A. Text, Morphology, Homophones, Sandhi, ITN & Nudi DTP Challenges
1. **Homophones & Acoustic Mergers** (`ಬಲೆ/ಬಳೆ`, `ಹಾಲು/ಹಾಳು`, `ಸಾಲ/ಶಾಲ`, `ಮಲೆ/ಮಳೆ`, `ಕಾಲ/ಕಾಳ`, `ಳ↔ಲ`, `ಶ/ಷ↔ಸ`, `ಟ/ಠ↔ತ/ಥ`, `ಡ/ಢ↔ದ/ಧ`, `ಣ↔ನ`, `ೆ↔ಿ`, `ೊ↔ು`, aspiration, gemination):
   - **Fix:** Acoustic teachers alone cannot distinguish exact-sound pairs in rural or `8 kHz` audio. Score competing candidates in `(prev_word, candidate, next_word)` context using **verified corpus trigrams + `kannada_5gram.arpa` + `candidate_stems()` + dialect vocab**; route only low-margin ties (`Bucket D`) to surgical LLM context judges with `district_prompt_context()`.
2. **Pause-Aware Sandhi Verification (`verify_sandhi_with_align.py`):**
   - **Fix:** Never blindly merge or split adjacent words. Check **CTC Viterbi inter-word acoustic pause (`> 0.15s` → keep split; `~0s` → valid Sandhi join)** + `kannada_grammar.py` `candidate_stems()` before changing spacing or merging tokens.
3. **Word-Level Disagreement Surgery (`rescue_rejected_wordwise.py`):**
   - **Fix:** When teachers agree on most of an utterance and differ on 1–2 tokens, run **word-level `difflib` CTC A/B logprob scoring** on those exact slots rather than discarding or hallucinating full sentences.
4. **Confident Code-Switched English Discovery (`find_english_words_v3.py`) & Kanglish Guard:**
   - **Fix:** Run a lightweight English LID gate (`whisper-tiny` `<|en|>` vs `<|nospeech|>` → `whisper-tiny.en`) on open corpora (`Vaani`, `IndicVoices`, `yodas3`) so real urban English words (`meeting`, `traffic`, `login`, `recharge`) are preserved cleanly without turning Kannada words into English gibberish. Harvest transliteration pairs only when both left and right context tokens match (`len >= 3`, English dictionary verified).
5. **Re-Tagging the `23,995` Empty-District Clips (`cluster_unlabeled_dialects.py`):**
   - **Fix:** Extract **130-dim MFCC/prosodic + `1024-dim` 600M embeddings** → whitened PCA + L2-norm + nearest-labeled-district clustering across the `31,446` labeled clips + district lexical hints, recovering dialect tags for unlabeled `Kathbath`/`Shrutilipi` rows instead of mislabeling everything as `Standard / Formal`.
6. **Runtime Contract: Verbatim Mode, ITN, Punctuation & Nudi/Baraha DTP (`src-tauri/src/asr.rs`, `fonts.rs`):**
   - **Fix:** Keep acoustic model output **strictly verbatim + clean `NFC` Unicode** (vital for `Nudi`/`Baraha` *arkavattu* `ರ್+C` and halant rendering in CorelDraw/Word!). Handle **Indic ITN** (`ಇಪ್ಪತ್ತೈದು ರೂಪಾಯಿ → ₹25`, dates/times) and optional punctuation cleanup strictly in the post-processor/normalizer layer (`AsrMode`), never corrupting acoustic ground truth.
7. **Truncated Clips, Rolled Captions & Unit Corruptions:**
   - **Fix:** Reject `--`, `—`, `[unintelligible]`, `<noise>`, `^[\u0CBE-\u0CCD]`, non-Kannada lines; slice `yodas3` by **`seg["words"]` timestamps** (`CER 1.28 → 0.0–0.16`); strict word-boundary unit normalization `(?<!\S)...(?!\S)`.

### B. Audio, Field News, Dragged Matras, Singing, VTLP & Noise Challenges
8. **News Broadcast Anchor Stripping vs. Authentic Field Reporters & Callers:**
   - **Fix (Diarized Anchor Stripping):** Run **`pyannote/speaker-diarization-3.1` + `SpeechBrain ECAPA-TDNN`** on `yodas3` news/public videos on Kaggle `2× T4`. Build an anchor-voice gallery using the **opening-speaker rule + cross-episode cosine similarity (`> 0.78`)**, **strip ONLY anchor segments & cross-talk overlaps**, and **keep clean field reporters, street vox-pop interviews, and district callers** (capped `<= 10` clips per speaker cluster, anchor remnant strictly `<= 2%`).
9. **Dragged Matras / Elongated Vowels, Chanting & Singing Speech:**
   - **Fix:** Apply **Phase-Vocoder / WSOLA selective vowel time-stretching (`1.3×–2.2×`)** on ~8% of clean training utterances without shifting formants/pitch, plus **`MUSAN` CC-BY instrumental music beds (`0–15 dB` SNR)** onto `SYSPIN`/`IndicVoices-R`/singing-style clips so the Transducer tracks lyrics behind melodies and held vowels without blank-collapse or duplicate characters.
10. **Speaker Age/Gender Invariance (`VTLP`), Reverb (`OpenSLR-28`), Noise & Bluetooth `8 kHz` HFP:**
    - **Fix:**
      - **Ingest gates:** DC-offset removal + `80 Hz` 4th-order Butterworth HPF + silence trim (`top_db=30`) + drop `dur < 1.2s` or `> 15s`, `SNR < 8 dB`, `spectral_flatness >= 0.42`, `clipping >= 0.5%`, abnormal `pace_cps`.
      - **On-the-fly training augmentations:** **`VTLP` (Vocal Tract Length Perturbation)** for child/elder/pitch-shift invariance, **`OpenSLR-28` RIRs** (rooms/cars), **`MUSAN` babble/traffic/music (`5–20 dB`)**, **`8 kHz` HFP bandpass (`250–3600 Hz`, 20%)**, **gain `-15..+6 dB`**, **speed `0.9–1.1×`**, **SpecAugment**, and **`5%` empty-noise cuts**.

### C. Hardware & Compute Strategy (Kaggle `2× T4` vs `TPU v5e-8` vs Local CPU)
- **Use Kaggle `2× NVIDIA T4` (`30h/week`, `12h/session`, `32 GB` total VRAM) as the primary heavy engine:**
  - `Icefall / Zapformer-c6` + custom CUDA `_k2` + pruned TDT loss require native CUDA (do **not** run on TPU — PyTorch-XLA triggers constant recompilation on variable-length audio).
  - Run multi-teacher GPU passes (`IndicConformer-600M` CTC+RNNT **full FP16**, `Whisper-large-v3-turbo` **FP16**, `MMS-1B-all` tie-breaker, `pyannote/ECAPA-TDNN` diarization/embeddings) at **10×–20× local CPU speed** with zero laptop thermal throttling.
- **Reserve Kaggle `TPU v5e-8` (`20h/week`, `9h/session`, `128 GB HBM`) ONLY if needed** for stateless Flax/JAX/XLA large-batch scoring (`Whisper` JAX batch decoding on `100k+` clips) to effectively unlock **`50h/week` combined accelerator compute**.
- **Quota-Resumable State Machine:** Every stage checkpoints by `clip_id` + `shard_id` in SQLite (`WAL`) synced to HF; `429` or `11.5h` Kaggle session limit cleanly flushes, uploads delta shards via `HF_TOKEN_II`, logs to `.agents/WORKLOG.jsonl`, and exits `0` ready for next-day auto-resume.

---

## 3. End-to-End 7-Stage Pipeline Architecture

```mermaid
flowchart TD
    S0["Stage 0: Zero-Trust Source Audit & License Quarantine<br/>Purge youtube_region (221) + Creator tags | Separate Tier-A vs Tier-B"] --> S1
    S1["Stage 1: Thin-District Harvest + News Anchor Stripping (Kaggle 2x T4)<br/>Vaani + IndicVoices + RESPIN + yodas3 pyannote/ECAPA-TDNN vox-pop extraction"] --> S2
    S2["Stage 2: Fast Local Text & Acoustic Gating<br/>80Hz HPF | SNR>=8dB | flatness<0.42 | clip<0.5% | pace_cps | MD5+text leak lock"] --> S3
    S3["Stage 3: 4-Teacher GPU Ensemble + Speaker Embeddings (Kaggle 2x T4)<br/>TinyASR (local) + 600M CTC & RNNT (FP16) + Whisper-v3-turbo (FP16) + MMS-1B + ECAPA 1024-d"] --> S4
    S4["Stage 4: Zero-Trust Lexicon & Homophone/Context Resolver<br/>ROVER+MBR | kannada_grammar stems | 5-gram ARPA + corpus trigrams | Buckets A/B/C vs D"] --> S5
    S5["Stage 5: Surgical Quota-Resumable Dual LLM Audit (Bucket D only)<br/>gemini-3.1-flash-lite + Vaaya Gemma-4-26B + district_prompt_context() | exit 0 on 429"] --> S6
    S6["Stage 6: 31-District Class Balancing & Clean 5-Gram Rebuild<br/>Speaker cap <=10/cluster | All 31 districts weighted + ZeroShot holdout (<30 clips)"] --> S7
    S7["Stage 7: Full Kaggle 2x T4 DDP Training -> Checkpoint Soup -> 600-step QAT -> INT4 .tzf.gz<br/>RIR + MUSAN + Dragged-Vowel WSOLA + 8kHz HFP + Gain + 5% empty-noise"]
```

---

## 4. Target 31-District Normalization & 9+ Dialect Class Balancing

Every alias (`Bijapur → Vijayapura`, `Gulbarga → Kalaburagi`, `Belgaum → Belagavi`, `Bellary → Ballari`, `Shimoga → Shivamogga`, `Mysore → Mysuru`, `Tumkur → Tumakuru`, `Bangalore* → Bengaluru*`) is canonicalized before splitting. Clips in classes with `< 30` verified clips or `< 3` distinct speakers stay out of training inside **`ZeroShot_Holdout`**; any newly attested dialect/micro-region promotes automatically at **`>= 30` clips across `>= 3` speakers**.

| Dialect Class | Districts / Scope Covered | Target Epoch Weight |
|---|---|---:|
| **Standard / Formal** | `IndicVoices-R`, `SYSPIN`, `FLEURS`, `Common Voice`, clean formal | **`0.18`** |
| **Kittur Karnataka** | Belagavi, Dharwad, Bagalkot, Vijayapura, Gadag, Haveri | **`0.17`** |
| **Kalyana Karnataka** | Kalaburagi, Bidar, Yadgir, Raichur, Koppal, Ballari, Vijayanagara | **`0.17`** |
| **Old Mysuru** | Mysuru, Mandya, Hassan, Chamarajanagar, Tumakuru, Ramanagara | **`0.11`** |
| **Kanglish / Urban** | Verified code-switched speech (`Vaani`, `yodas3`, Bengaluru Urban) | **`0.10`** |
| **Malnad & Central** | Shivamogga, Chikkamagaluru, Davanagere, Chitradurga | **`0.09`** |
| **Karavali / Coastal** | Dakshina Kannada, Udupi, Uttara Kannada | **`0.08`** |
| **Bengaluru & East** | Bengaluru Urban, Bengaluru Rural, Kolar, Chikkaballapura | **`0.05`** |
| **Expressive / Singing / Field** | Dragged-vowel, field vox-pop, high-BGN verified speech | **`0.03`** |
| **Kodagu / Border** | Kodagu & border variants (protected minimum weight) | **`0.02`** |

---

## 5. LLM & Free-Quota Assignment (Strict Quality Routing)

| Role | Provider & Model | Guardrail |
|---|---|---|
| **Bucket D Context & Homophone Judge (Kannada)** | **Native `gemini-3.1-flash-lite` + `Vaaya` (`google/gemma-4-26b-a4b-it:free`)** | Dual-agreement or clear acoustic+context tie-break; prompt injects top-40 `district_prompt_context()` words; auto-checkpoints and exits `0` on `429`. |
| **Pipeline Code, JSON, SQL, CI Audits Only** | **`Groq` (`qwen/qwen3.8-27b`), `NVIDIA NIM`, `OpenRouter`** | **Blocked from editing Kannada dialect transcripts.** |

---

## 6. Release Gate (Objective Pass/Fail Before App Integration)

The final `mallige-kn-v04.tzf.gz` model (`Zapformer-c6` INT4) only replaces the `v0.3` stack (`src-tauri/`, `mallige_lexicon_v5.db`, `dialect_lexicon_v4.json`) if it passes **every** check on held-out speaker-disjoint sets:
1. **Beats stock `TelegramMessenger/TinyASR` (`ta-te-kn-ml.tzf`)** on normalized WER/CER across **all 9+ dialect classes** AND **`ZeroShot_Holdout`**.
2. **Beats stock `TinyASR`** on the **Homophone Minimal-Pair slice**, **Dragged-Vowel / BGM slice**, **unseen newer `yodas3` shards (`6–11`) / modern OOV words**, and **real `8 kHz` Bluetooth HFP live mic recordings**.
3. **No regression** (`<= +0.5%` CER) on `Standard / Formal` (`FLEURS` test).
4. **Footprint & Real-Time Latency:** `.tzf.gz` `<= 38 MB`, streaming chunk (`16/32`) RTF `< 0.25`, and end-of-utterance CPU latency **`< 200 ms`** on 3–10s clips.
5. **100% License Compliance:** Clean attribution file + zero `youtube_region`/social/`scrape-audio`/unlicensed data + Tier-A/Tier-B separation verified.

---

## 7. Concrete Unified Script Stack & Execution Sequence

Every piece lives inside one clean pipeline (`ml/` + `ml/kaggle_*`), resumable by `clip_id` & `shard_id` with zero wasted runs:

| Order | Module (Existing / Next) | Exact Function |
|---|---|---|
| **1** | `ml/build_gold_benchmark_v2.py` | Local SQLite state machine (`pipeline_state.db`), acoustic/text pre-gates, `yodas3` word-aligned streaming, `ingest-v3-balanced` (purging `youtube_region` & `Creator:*`), `ingest-openslr79` (Tier B), `TinyASR` baseline hypothesis, MD5+text leak lock. |
| **2** | [ml/kaggle_gpu_teachers/run_gpu_teachers.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/kaggle_gpu_teachers/run_gpu_teachers.py) | Single **Kaggle `2× T4`** pass (**100% commercial-safe, zero `CC-BY-NC`**): **`MIT/ast-finetuned-audioset-10-10-0.4593`** (`Apache-2.0`), **`Silero VAD`** (`MIT`), **`librosa.yin`** (`pitch_std_st`), `80 Hz` HPF/SNR/flatness/clipping gates, **`ECAPA-TDNN`** (`Apache-2.0`), **`Whisper-v3-turbo`** (`MIT`), **`vasista22/whisper-kannada-small`** (`Apache-2.0`), and non-destructive **`KEEP_CLEAN / REVIEW_BORDERLINE / QUARANTINE_BAD`** tiers → `gpu_teachers.jsonl.gz`. |
| **3** | [ml/kannada_audit_rules.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/kannada_audit_rules.py) + [ml/homophone_context_resolver.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/homophone_context_resolver.py) + [ml/kannada_grammar.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/kannada_grammar.py) + [ml/kannada_spellcheck.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/kannada_spellcheck.py) | Unifies `MID_SWARA_RE` (Sandhi/Swara flags, acronym-safe), `DOUBLE_MARK_RE`, `repetition_loop_detected()`, `clean_whisper_hypothesis()`, `candidate_stems()`, full `dialect_lexicon_v4.json`, homophone trigram/`5-gram` scoring, `>= 3` teacher guard, and `district_prompt_hint` surgical queue. |
| **4** | [ml/build_lexicon_v5.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/build_lexicon_v5.py) | Zero-trust rebuild of **`mallige_lexicon_v5.db`** from `>= 2` attested Tier-A sources + morphological verification + canonical 31-district mapping + offline `Alar` (`ODbL-1.0`) cross-check (replacing legacy `kannada_32district_lexicon.db` & `kannada_ai_suite.db` in app builds). |
| **5** | [ml/run_daily_quota_worker.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/run_daily_quota_worker.py) + [ml/run_dream_orchestrator.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/run_dream_orchestrator.py) | Armed end-to-end runner (`MalligeDreamDaily` at `06:00 IST`): `gemini-3.1-flash-lite` + `Vaaya Gemma-4-26B` on Bucket D only, checkpointing every clip and exiting `0` cleanly on `429`. |
| **6** | [ml/build_eval_leakage_guard.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/build_eval_leakage_guard.py) + [ml/train_kannada_arpa_v3.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/train_kannada_arpa_v3.py) + [ml/local_ctc_fts_rescue.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/local_ctc_fts_rescue.py) | Leakage guard (`eval_exclusion_hashes.json`), speaker-cluster cap (`<= 10`), 10-class balancing + `ZeroShot_Holdout`, clean `kannada_v3_5gram.arpa` rebuild, and synced HF dataset upload (`HF_TOKEN_II`). |
| **7** | [ml/kaggle_tinyasr_finetune/train_tinyasr_kn.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/kaggle_tinyasr_finetune/train_tinyasr_kn.py) | Full **`2× T4` DDP** `Zapformer-c6` training with **`OpenSLR-28` RIR + `MUSAN` + `WSOLA` dragged-vowel + `VTLP` + `8 kHz` HFP + `-15..+6 dB` gain + `5%` empty-noise cuts** → Checkpoint Soup → 600-step QAT → INT4 `mallige-kn-v04.tzf.gz` → Release-Gate Eval → Rust Desktop (`src-tauri/`) + Static WASM Web (`sw.js`). |

---

## 8. Real-Time Streaming & Unseen-Word Generalization Contract

To guarantee strong **live dictation performance** and **zero-shot accuracy on unseen newer words/topics** (never overfitting memorized training sentences):

1. **Streaming Causal & Dynamic Chunk Training (`zapformer_c6.json`):** Keep `causal=1`, multi-chunk `chunk-size=16,32,64,-1`, `left-context-frames=64,128,256,-1`, and TDT skipping `tdt-durations=0,1,2,3,4` so live partial typing and full-utterance finalization stay below **`< 200 ms` CPU latency**.
2. **Live VAD Boundary & Prefix-Cut Resilience:** Include random leading/trailing micro-silences (`0.1–0.4s`), `5%` pure noise/empty-target cuts, and prefix/partial utterance slices during fine-tuning so live Silero VAD endpointing neither drops the final word nor hallucinates during mic pauses.
3. **Zero Inline LLM Latency Blocking:** Live keystroke injection (`dictation_fsm.rs`) runs **strictly sub-5 ms deterministic post-processing** (ARPA `5-gram` rescorer + `mallige_lexicon_v5.db` O(1) lookup + Nudi/ITN) — zero blocking cloud calls during real-time typing.
4. **Anti-Memorization & Subword Generalization:** Enforce **`<= 3–5` max repeats per normalized sentence**, **`<= 10` clips per ECAPA speaker cluster**, checkpoint **Model Soup (`SOUP_CKPTS`)**, gentle LR cooldown (`v5-lr-scale=0.3`), and broad modern lexical diversity (`yodas3` + `Common Voice` + `IndicVoices` + Kanglish OOV terms) so the `4,128`-piece tokenizer composes brand-new unseen Kannada/English words phonetically.
5. **Unseen OOD Validation Before Shipping:** Benchmark every release candidate strictly on held-out `yodas3` shards (`6–11`, zero topic overlap), `ZeroShot_Holdout` districts, live Bluetooth HFP/laptop mic recordings, and streaming chunk RTF (`< 0.25`).

---

## 9. Speaking-Style Stratification, Commercial Model Policy & Gap-Dialect / Emotional Speech Rules

1. **Zero `CC-BY-NC` Models or Data in Commercial Pipeline:** Replaced Meta `facebook/mms-1b-all`, `mms-tts-kan` (`CC-BY-NC-4.0`), and `k2-fsa/OmniVoice` (`CC-BY-NC` weights; restricted strictly to offline preview via `--allow-noncommercial-preview`) with 100% commercial-safe teachers, data, and synthesizers:
   - **ASR Teachers:** `faster-whisper-large-v3-turbo` (`MIT`), `vasista22/whisper-kannada-small` (`Apache-2.0`), `ai4bharat/indic-conformer-600m` (`MIT`), `TinyASR` (`MIT`), plus `gemini-3.5-transcribe` multimodal audio tie-breaker on split Bucket D clips.
   - **Real Human Emotional Kannada (`CC-BY-4.0`):** `ai4bharat/Rasa` (`Kannada`: `27,820 train + 3,092 test`, `~58h` across `ANGER`, `HAPPY`, `SAD`, `FEAR`, `SURPRISE`, `DISGUST`, `CONV`, `BOOK`, `PROPER NOUN`, `ALEXA`) — teaches genuine human voice modulation, pitch variation, and emotion without synthetic vocoder artifacts (`test` slice powers emotional benchmark; style-balanced train cap feeds training).
   - **Commercial-Safe Expressive / Pitch-Controlled TTS:** `ai4bharat/indic-parler-tts` (`Apache-2.0`, prompt-controlled pitch/rate/emotion), `ROLEX014/kannada-parler-tts-v5` (`Apache-2.0`), `ai4bharat/IndicF5` (`MIT`, zero-shot regional accent & prosody transfer), `ai4bharat/vits_rasa_13` (`CC-BY-4.0`), `reenigne314/chatterbox-indic-lora` (`MIT`, emotion exaggeration slider), and `gemini-2.5-flash-preview-tts` (bounded inspection/probe).
2. **2-Axis Balance (Dialect Region × Speaking Register):** Do not balance solely by district while ignoring style (`News_Broadcast <= 2%`, `Read/Narrated <= 20%`, `Radio/Formal <= 15%`, `Spontaneous Casual >= 35%`, `Field Vox-Pop/Interviews >= 15%`, `Kanglish Urban >= 10%`, `Expressive/Rasa/Singing >= 3–5%`). Prevents both overfitting to formal/narrated speech and underfitting everyday casual rural speech.
3. **Strict Anti-Overfitting Rules for Gap-Dialect TTS ([ml/generate_gap_dialect_tts.py](file:///c:/Users/Nithyananda/Desktop/mallige/ml/generate_gap_dialect_tts.py)):**
   - Synthesize **only** for severe low-resource gaps (`Kodagu`, `Haveri`, `Raichur`, `Bagalkot`, `Bengaluru Urban`, `Expressive/Dragged-Vowel`).
   - Cap synthetic audio **`<= 8%` per class (`<= 5%` of total dataset)** and keep **0%** in eval/benchmarks.
   - Require **multi-teacher round-trip intelligibility (`min(TinyASR_CER, 600M_CTC_CER) <= 0.15`)** + inspect in `gap_tts_inspector.html`, then pass synthetic clips through **`OpenSLR-28` RIR + `MUSAN` noise + `VTLP`** during training so the ASR cannot overfit to clean vocoder artifacts.



