# Mallige ML Pipeline (`v0.4` Kannada First → South India Scale)

See the complete architecture, 9+ dialect class weights, daily quota automation, and Kaggle `v10` release gate in [docs/KANNADA_V04_DESIGN_AND_PIPELINE.md](../docs/KANNADA_V04_DESIGN_AND_PIPELINE.md).

Clean, reproducible ML workspace for **Mallige** — zero private/unreproducible datasets. Every benchmark, lexicon, and model pack is built from open-licensed corpora (`IndicVoices`, `Vaani`, `FLEURS`, `espnet/yodas3` CC-BY-4.0, `alar-dict`).

## Core Scripts

- **`build_gold_benchmark_v2.py`** — Reproducible Gold Benchmark `v2` & resumable daily multi-LLM verifier:
  1. `ingest-existing`: Filters out `--` truncations and `< 1.2s` / `> 15s` clips from `multi_accent_manifest.jsonl`.
  2. `pull-yodas3`: Streams unseen `espnet/yodas3` (`kn`, `CC-BY-4.0`) clips into `ml/data/gold_bench_v2/`.
  3. `run-tinyasr`: Runs `TinyASR` (`ta-te-kn-ml.tzf` + `silero_vad.onnx`) acoustic cross-check; auto-accepts normalized `CER <= 8%`.
  4. `verify-llm`: Rotates configured free LLMs (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`) to preserve authentic Kannada dialects (`KEEP_DIALECT`), fix crowd typos (`REPAIR`), or `DROP`, saving checkpoints in `pipeline_state.db` on `429`/quota exhaustion.
  5. `export`: Writes `gold_manifest_v2.jsonl` + `review_disputed.html` audio reviewer.
- **`build_open_lexicon.py` & `build_unified_lexicon_db.py`** — Merges `alar-dict` (`140,010` entries) and dialect lexicons into `ml/data/open_kannada_wordlist.txt` (`222,621` words) and `ml/data/mallige_lexicon.db`.
- **`kaggle_120m_eval/`** — Kaggle `2× T4` evaluation & ONNX export for `IndicConformer-120M` (`MIT`).
- **`quantize_indicconformer_ctc.py`** — `MatMul`-only INT8 quantization with `reduce_range=True` (prevents x86 non-VNNI blank collapse).
- **`review_flagged_with_free_ais.py` & `shard_cache.py`** — Multi-provider free-LLM consensus reviewer and credit-budget guard.
