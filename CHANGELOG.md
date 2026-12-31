# Changelog

All notable changes to **Mallige** are documented in this file.

## [0.3.5] — 2026-12-31
### Added
- Hex-style `DictationFsm` (`Hold >= 350ms` vs `Tap < 350ms`) with `global_start_mic` / `global_stop_mic` sync and a 15-second one-click `↩ Undo` window in both the desktop card and floating pill.
- Runtime dictation post-processing (`crates/kannada_codec/src/dictation_postproc.rs`): spoken punctuation, safe leading-filler cleanup, 45-entry Kanglish toggle, ZWJ/repetition-loop cleanup, and `Casual` / `Formal` / `Kanglish` style switcher.
- `120 Hz` DC/rumble high-pass pre-filter in `src-tauri/src/asr.rs`, dialect-preserving correction thresholds, and `mallige_lexicon_v5.db` commercial-safe lexicon wiring (ODbL `kannada_ai_suite.db` no longer required for release).
- `Zapformer-c6` (`mallige-kn-v04.tzf.gz`) sidecar hook (`ml/tinyasr_sidecar.py`), automated GitHub Pages one-click installer deployment (`release.yml`), and multi-LLM CI watcher (`ml/github_ci_watch_swarm.py`).
- Standalone web mic + in-browser 16 kHz mono WAV audio/video transcriber on `phone-qr-web` with a collapsed-by-default CC-BY-4.0 opt-in contribution gate.
- `CODEOWNERS`, DCO `Signed-off-by` CI workflow, and `docs/CONTRIBUTION_AND_PRIVACY.md`.

### Changed
- Renamed user-facing branding, Cargo crate (`mallige` / `mallige_lib`), npm packages, tray ID, and AppData paths (with legacy fallback) to **Mallige** (`ಮಲ್ಲಿಗೆ`).
- Hardened `set_lan_ip` in `src-tauri/src/server.rs` to reject link-local, multicast, and broadcast addresses.
- Modularized `src/main.tsx` into `FloatingPill`, `FontsTab`, `UpdatesTab`, `Icons`, `lib/`, and `types/`.

## [0.3.0] — 2026-12-21
### Added
- Launch-to-tray default (`visible: false`) with a compact Windows floating pill (`276×46`).
- Single-click pill controls (open Settings, pin/unpin, mic start/stop, offline-ready indicator).
- `IndicConformer-600M CTC INT8` + `5-gram ARPA` offline Kannada ASR pipeline (`11.71% CER / 39.60% WER` across 827 held-out multi-accent clips).
- Embedded cloud ASR companion fallback (`ml/hf_space/app.py`, `ml/render_asr/server.py`) and Next.js phone-to-PC relay (`phone-qr-web/`).
- Linux CI fix (`libayatana-appindicator3-dev`) and signed cross-OS release builds.

## [0.2.0] — 2026-12-07
### Added
- Offline INT8 ONNX Kannada ASR engine (`src-tauri/src/asr.rs`).
- Deterministic Unicode ↔ Legacy Nudi / Baraha codec (`crates/kannada_codec/`).
- Word/DTP Paste Mode context detection (`app_context.rs`) and hand-typing layouts (Phonetic, KaGaPa, InScript).
- Bilingual English / ಕನ್ನಡ UI with build-time translation gate (`scripts/check-i18n.mjs`).

## [0.1.0] — 2026-11-28
### Added
- Initial Tauri 2 desktop shell, system tray, and LAN phone QR microphone bridge.
