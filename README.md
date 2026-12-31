# Mallige · ಮಲ್ಲಿಗೆ

[![Cross-OS CI](https://github.com/Gowda1007/mallige/actions/workflows/ci.yml/badge.svg)](https://github.com/Gowda1007/mallige/actions/workflows/ci.yml)
[![Release](https://github.com/Gowda1007/mallige/actions/workflows/release.yml/badge.svg)](https://github.com/Gowda1007/mallige/actions/workflows/release.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-teal.svg)](./LICENSE)

**Speak freely in Kannada. Type anywhere.**

Mallige is a free, open-source, offline Kannada voice dictation and typing bridge for **Windows, macOS, and Linux** built with Tauri 2 and Rust. Press a shortcut, speak naturally in your accent, and drop clean Unicode Kannada (or Legacy Nudi ASCII for DTP apps) straight into whatever window you are using.

> **Current release:** `v0.3.5` (`IndicConformer-600M CTC INT8` + `mallige_lexicon_v5` offline engine, with `Zapformer-c6` `mallige-kn-v04` training & automated GitHub Pages one-click installers).

---

## Start Here

1. **Install:** Download the latest Windows `.msi` / `.exe` installer (or Linux/macOS bundle) from [Releases](https://github.com/Gowda1007/mallige/releases/latest) or the [Download Page](https://gowda1007.github.io/mallige/).
2. **Launch:** Mallige starts quietly in your system tray with a compact floating pill.
3. **Dictate:** Use your PC microphone or scan the QR code from your phone (`phone-qr-web/`) to stream speech straight to your cursor.
4. **DTP / Legacy Support:** Switch between Unicode Kannada and Legacy **Nudi / Baraha** output for CorelDRAW, PageMaker, and Word.

---

## What Is Included

| Component | What It Does |
| :--- | :--- |
| **Offline Kannada ASR** | Local INT8 ONNX speech recognition + `5-gram ARPA` language model — no account, no subscription, works offline. |
| **Multi-Accent Focus** | Supports regional Kannada input across Karnataka (Kittur, Kalyana, Old Mysuru, Malnad, Karavali, Bengaluru/Kanglish). |
| **Legacy Nudi & Baraha Codec** | Standalone Rust crate (`crates/kannada_codec/`) converting deterministically between Unicode Kannada and Nudi 01e/4.x/5.0/6.0 & Baraha. |
| **Word / DTP Guard** | Detects active DTP/office windows (`app_context.rs`) and switches cleanly to safe paste injection. |
| **Hand Typing Layouts** | Built-in Phonetic (Kanglish), KaGaPa, and InScript layouts (`typing_engine.rs`). |
| **Phone QR Mic Relay** | Optional Next.js companion (`phone-qr-web/`) for using your phone as a wireless mic over LAN or internet. |
| **Bilingual UI (EN / ಕನ್ನಡ)** | Full English and Kannada interface verified at build time (`scripts/check-i18n.mjs`). |

---

## Workspace Layout

- `src/` — Desktop UI (React 19 + TypeScript + Vite) and EN/KN translations (`src/i18n.ts`).
- `src-tauri/` — Tauri 2 shell, offline ONNX ASR (`asr.rs`, `indic_ctc.rs`), text injection (`injector.rs`), LAN bridge (`server.rs`), and typing engine.
- `crates/kannada_codec/` — Standalone deterministic Unicode ↔ Nudi/Legacy & Kanglish converter.
- `phone-qr-web/` — Optional Next.js wireless microphone relay.
- `docs/` — Engineering architecture, pipeline design, and tradeoffs ([ARCHITECTURE_AND_PIPELINE.md](./docs/ARCHITECTURE_AND_PIPELINE.md)).
- `ml/` — Training, alignment, and benchmark evaluation scripts.

> **Note for local builds:** Large model weights and local data directories are gitignored; place `mallige_lexicon_v5.db` under `ml/data/`, `mallige-kn-v04.tzf.gz` under `ml/models/`, and ONNX bundles under `ml/kaggle_output/export/kannada-asr-int8/` before packaging installers with `npm run tauri build`.

### Held-Out Kannada Benchmarks (Verified)

| Model | Held-Out CER | Scope |
|---|---|---|
| `vasista22/whisper-kannada-small` | `54.25%` | `827` multi-accent clips |
| `facebook/mms-1b-all` (`kan`) | `30.08%` | `827` multi-accent clips (`CC-BY-NC-4.0`, benchmark only) |
| `TelegramMessenger/TinyASR` (`ta-te-kn-ml`) | `13.87%` | `863` held-out `GOLD` clips |
| `IndicConformer-600M CTC` (`INT8`) | `11.86%` | `128`-clip held-out subset (not directly comparable to `827`-clip rows) |

---

## Development & Tests

```powershell
npm install
npm run build        # runs i18n check, tsc, and Vite build
cargo test --workspace
```

To package desktop installers:

```powershell
npm run tauri build
```

---

## Contributing & Security

Pull requests and bug reports are welcome — see [CONTRIBUTING.md](./CONTRIBUTING.md), [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md), and [SECURITY.md](./SECURITY.md). All commits require a `Signed-off-by` trailer (`git commit -s`). Never include personal audio, dictated text, tokens, or private IP addresses in issues or logs.

## License

- **Application & Libraries:** Licensed under **GPL-3.0-or-later**. See [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
- **Speech Models (Open Weights):** Shipped ONNX model bundles are distributed separately on HuggingFace under permissive open-weight licenses (**MIT** / **Apache-2.0**).
