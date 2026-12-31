#!/usr/bin/env python3
"""Unified AI Provider Registry, Live Quota Logger & Multi-Role Swarm Router.

Maintains live capability & quota telemetry across ALL `.env` inference keys:
  - Gemini (`gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `gemma-4-26b-a4b-it`, `gemini-3.5-transcribe`)
  - Vaaya (`google/gemma-4-26b-a4b-it:free`, `deepseek/deepseek-v4.1-flash:free`, `openai/whisper-large-v3-turbo:free`)
  - OpenRouter (18 `:free` models incl. `nvidia/nemotron-3.5-lightning:free`, `google/gemma-4-31b-it:free`, 50 RPD / 20 RPM)
  - FreeAI (`cheaperinference/nemotron-3.5-lightning-free` 1M ctx, `auto/coding:free`, `flint-v1.1`)
  - Malibu (`gpt-6-luna-free` 131k ctx, 1M token bucket, concurrency cap 2)
  - Groq (`qwen/qwen3.8-27b`, `openai/gpt-oss-120b`; 100 RPD, 8,000 TPM strict English/JSON/code cap)
  - NVIDIA NIM (`minimaxai/minimax-m3.1-flash`, 33 catalog models, low-priority fallback)
  - Inferway (`I` & `II`: cataloged, currently HTTP 402 payment_required)

Writes unified telemetry to `.agents/ai_provider_quota_log.jsonl` and
`.agents/ai_quota_snapshot.json`, synced cleanly with `free-llm-mcp`.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
AGENTS_DIR = ROOT / ".agents"
REGISTRY_PATH = AGENTS_DIR / "ai_provider_registry.json"
QUOTA_LOG_PATH = AGENTS_DIR / "ai_provider_quota_log.jsonl"
QUOTA_SNAP_PATH = AGENTS_DIR / "ai_quota_snapshot.json"

_LOCK = threading.Lock()

PROVIDER_CATALOG: dict[str, dict[str, Any]] = {
    "gemini": {
        "env_key": "GEMINI_API_KEY",
        "kind": "gemini_rest",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "roles": ["kannada_judge", "multimodal_audio", "vision_ocr"],
        "models": [
            {"id": "gemini-3.1-flash-lite", "ctx": 1048576, "max_out": 65536, "status": "verified_200"},
            {"id": "gemini-3.5-flash-lite", "ctx": 1048576, "max_out": 65536, "status": "catalog"},
            {"id": "gemini-3.5-transcribe", "ctx": 98304, "max_out": 32768, "status": "audio_asr"},
            {"id": "gemma-4-26b-a4b-it", "ctx": 262144, "max_out": 32768, "status": "kannada"},
            {"id": "gemma-4-31b-it", "ctx": 262144, "max_out": 32768, "status": "kannada_bursty_503"},
        ],
        "limits": {"rpm": 15, "reset": "midnight_PT"},
    },
    "vaaya": {
        "env_key": "VAAYA_API_KEY",
        "kind": "openai",
        "base_url": "https://vaaya.ai/api/llm/v1",
        "roles": ["kannada_judge", "long_ctx_auditor", "whisper_asr"],
        "models": [
            {"id": "google/gemma-4-26b-a4b-it:free", "ctx": 262144, "max_out": 32768, "status": "verified_200"},
            {"id": "deepseek/deepseek-v4.1-flash:free", "ctx": 1048576, "max_out": 65536, "status": "free"},
            {"id": "openai/gpt-oss-120b:free", "ctx": 131072, "max_out": 32768, "status": "free"},
            {"id": "openai/whisper-large-v3-turbo:free", "ctx": 448, "max_out": 448, "status": "audio_asr"},
        ],
        "limits": {"measured_kannada_daily": 466},
    },
    "openrouter": {
        "env_key": "OPENROUTER_API_KEY",
        "kind": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "roles": ["long_ctx_auditor", "kannada_judge_secondary", "code_review"],
        "models": [
            {"id": "nvidia/nemotron-3.5-lightning:free", "ctx": 1000000, "max_out": 65536, "status": "verified_200"},
            {"id": "google/gemma-4-31b-it:free", "ctx": 262144, "max_out": 32768, "status": "rate_limited_upstream"},
            {"id": "google/gemma-4-26b-a4b-it:free", "ctx": 262144, "max_out": 32768, "status": "rate_limited_upstream"},
            {"id": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", "ctx": 256000, "max_out": 65536, "status": "multimodal"},
            {"id": "nvidia/nemotron-3-ultra-550b-a55b:free", "ctx": 1000000, "max_out": 65536, "status": "free"},
            {"id": "z-ai/glm-5.3:free", "ctx": 1048576, "max_out": 131072, "status": "free"},
            {"id": "prime-intellect/intellect-4:free", "ctx": 1048576, "max_out": 131072, "status": "free"},
            {"id": "liquid/lfm-3-1.7b:free", "ctx": 262144, "max_out": 8192, "status": "tiny_fallback"},
        ],
        "limits": {"rpm": 20, "rpd_free": 50},
    },
    "freeai": {
        "env_key": "FREE_AI_API_KEY",
        "kind": "openai",
        "base_url": "https://www.freeai.com/api/v1",
        "roles": ["long_ctx_auditor", "code_review"],
        "models": [
            {"id": "cheaperinference/nemotron-3.5-lightning-free", "ctx": 1000000, "max_out": 65000, "status": "verified_200"},
            {"id": "auto/coding:free", "ctx": 128000, "max_out": 16384, "status": "free"},
            {"id": "cheaperinference/flint-v1.1", "ctx": 262144, "max_out": 131072, "status": "free"},
        ],
        "limits": {"free_tier": True},
    },
    "malibu": {
        "env_key": "MALIBU_API_KEY",
        "kind": "openai",
        "base_url": "https://api.malibu.tech/v1",
        "roles": ["fast_code_reviewer", "long_ctx_auditor"],
        "models": [
            {"id": "gpt-6-luna-free", "ctx": 131072, "max_out": 32768, "status": "verified_200"},
        ],
        "limits": {"token_bucket": 1000000, "concurrent_req_cap": 2},
    },
    "groq": {
        "env_key": "GROQ_API_KEY",
        "kind": "openai",
        "base_url": "https://api.groq.com/openai/v1",
        "roles": ["fast_code_reviewer", "json_triage"],
        "models": [
            {"id": "qwen/qwen3.8-27b", "ctx": 131072, "max_out": 800, "status": "verified_200"},
            {"id": "openai/gpt-oss-120b", "ctx": 131072, "max_out": 800, "status": "active"},
            {"id": "whisper-large-v3-turbo", "ctx": 448, "max_out": 448, "status": "audio_asr"},
        ],
        "limits": {"rpd": 100, "tpm": 8000, "max_prompt_chars": 18000},
    },
    "nvidia": {
        "env_key": "NVIDIA_API_KEY",
        "kind": "openai",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "roles": ["secondary_opinion"],
        "models": [
            {"id": "minimaxai/minimax-m3.1-flash", "ctx": 128000, "max_out": 8192, "status": "slow_timeout_risk"},
            {"id": "qwen/qwen4-35b-a3b", "ctx": 128000, "max_out": 8192, "status": "catalog"},
        ],
        "limits": {"rpm": 40},
    },
    "inferway": {
        "env_key": "INFERWAY_API_KEY",
        "kind": "openai",
        "base_url": "https://api.inferway.ai/v1",
        "roles": ["dormant_until_funded"],
        "models": [{"id": "qwen/qwen4-35b-a3b", "ctx": 1048576, "max_out": 32768, "status": "payment_required_402"}],
        "limits": {"rpm": 1200, "wallet_required": True, "backup_env_key": "INFERWAY_API_KEY_II"},
    },
}

ROLE_ROUTES: dict[str, list[tuple[str, str]]] = {
    "kannada_judge": [
        ("gemini", "gemini-3.1-flash-lite"),
        ("vaaya", "google/gemma-4-26b-a4b-it:free"),
        ("openrouter", "google/gemma-4-31b-it:free"),
        ("openrouter", "google/gemma-4-26b-a4b-it:free"),
    ],
    "long_ctx_auditor": [
        ("freeai", "cheaperinference/nemotron-3.5-lightning-free"),
        ("openrouter", "nvidia/nemotron-3.5-lightning:free"),
        ("vaaya", "deepseek/deepseek-v4.1-flash:free"),
        ("malibu", "gpt-6-luna-free"),
    ],
    "fast_code_reviewer": [
        ("groq", "qwen/qwen3.8-27b"),
        ("freeai", "cheaperinference/nemotron-3.5-lightning-free"),
        ("malibu", "gpt-6-luna-free"),
        ("openrouter", "nvidia/nemotron-3.5-lightning:free"),
    ],
}


def load_env() -> dict[str, str]:
    env = dict(os.environ)
    env_p = ROOT / ".env"
    if env_p.exists():
        for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if v:
                    env.setdefault(k, v)
                    os.environ.setdefault(k, v)
    return env


def record_quota_event(
    provider: str,
    model: str,
    http_status: int,
    ok: bool,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    ratelimit: dict[str, str] | None = None,
    latency_ms: int = 0,
    note: str = "",
) -> None:
    """Thread-safe append to unified quota JSONL + live snapshot JSON."""
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    entry = {
        "ts": ts,
        "provider": provider,
        "model": model,
        "http_status": http_status,
        "ok": ok,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ratelimit": ratelimit or {},
        "latency_ms": latency_ms,
        "note": note[:160],
    }
    with _LOCK:
        AGENTS_DIR.mkdir(parents=True, exist_ok=True)
        with QUOTA_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        snap = {}
        if QUOTA_SNAP_PATH.exists():
            try:
                snap = json.loads(QUOTA_SNAP_PATH.read_text(encoding="utf-8"))
            except Exception:
                snap = {}
        provs = snap.setdefault("providers", {})
        prev = provs.get(provider, {"calls": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0})
        provs[provider] = {
            **prev,
            "last_model": model,
            "last_status": http_status,
            "last_ok": ok,
            "calls": int(prev["calls"]) + 1,
            "errors": int(prev["errors"]) + (0 if ok else 1),
            "prompt_tokens": int(prev["prompt_tokens"]) + prompt_tokens,
            "completion_tokens": int(prev["completion_tokens"]) + completion_tokens,
            "ratelimit": ratelimit if ratelimit else prev.get("ratelimit", {}),
            "cooldown_until": (
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 60))
                if http_status == 429
                else prev.get("cooldown_until")
            ),
            "updated_at": ts,
        }
        snap["updated_at"] = ts
        QUOTA_SNAP_PATH.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")


def write_registry() -> Path:
    env = load_env()
    out = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "roles": ROLE_ROUTES,
        "providers": {
            name: {**cfg, "configured": bool(env.get(cfg["env_key"]))}
            for name, cfg in PROVIDER_CATALOG.items()
        },
    }
    AGENTS_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return REGISTRY_PATH


def call_role_model(provider: str, model: str, system: str, prompt: str, max_tokens: int = 800, temperature: float = 0.1) -> tuple[bool, str, dict[str, Any]]:
    """Call a configured provider model safely, honoring caps and logging quota telemetry."""
    env = load_env()
    cfg = PROVIDER_CATALOG[provider]
    key = env.get(cfg["env_key"], "")
    if not key:
        return False, f"Missing {cfg['env_key']}", {}
    t0 = time.time()
    max_chars = cfg.get("limits", {}).get("max_prompt_chars")
    if max_chars and len(prompt) > max_chars:
        prompt = prompt[:max_chars] + "\n... [clipped to TPM cap]"

    try:
        if cfg["kind"] == "gemini_rest":
            url = f"{cfg['base_url']}/models/{model}:generateContent?key={key}"
            body = json.dumps({
                "contents": [{"parts": [{"text": f"{system}\n\n{prompt}".strip()}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
            }).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=40) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                um = data.get("usageMetadata") or {}
                record_quota_event(provider, model, resp.status, True, um.get("promptTokenCount", 0), um.get("candidatesTokenCount", 0), latency_ms=int((time.time() - t0) * 1000))
                return True, txt, {"usage": um}
        else:
            url = f"{cfg['base_url']}/chat/completions"
            cap_out = min(max_tokens, int((cfg.get("models") or [{}])[0].get("max_out") or max_tokens)) if provider == "groq" else max_tokens
            hdr = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "mallige-swarm/1.0"}
            if provider == "openrouter":
                hdr["HTTP-Referer"] = "https://github.com/Gowda1007/mallige"
                hdr["X-Title"] = "mallige"
            body = json.dumps({
                "model": model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": cap_out,
            }).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=hdr)
            with urllib.request.urlopen(req, timeout=40) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items() if any(t in k.lower() for t in ("rate", "limit", "remaining"))}
                data = json.loads(resp.read().decode("utf-8"))
                msg = (data["choices"][0] or {}).get("message") or {}
                txt = (msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                us = data.get("usage") or {}
                record_quota_event(provider, model, resp.status, bool(txt), us.get("prompt_tokens", 0), us.get("completion_tokens", 0), hdrs, int((time.time() - t0) * 1000))
                return bool(txt), txt, {"ratelimit": hdrs, "usage": us}
    except urllib.error.HTTPError as e:
        hdrs = {k.lower(): v for k, v in e.headers.items() if any(t in k.lower() for t in ("rate", "limit", "remaining"))}
        msg = e.read().decode("utf-8", errors="ignore")[:220]
        record_quota_event(provider, model, e.code, False, ratelimit=hdrs, latency_ms=int((time.time() - t0) * 1000), note=msg)
        return False, f"HTTP {e.code}: {msg}", {"ratelimit": hdrs}
    except Exception as e:
        record_quota_event(provider, model, 0, False, latency_ms=int((time.time() - t0) * 1000), note=str(e))
        return False, str(e), {}


def call_gemini_audio_transcribe(
    wav_path: str | Path,
    prompt: str = "Transcribe the exact spoken Kannada/Kanglish words in Kannada script only. Preserve regional dialect words faithfully.",
    model: str = "gemini-3.5-transcribe",
) -> tuple[bool, str]:
    """Send 16 kHz WAV audio directly to Gemini multimodal audio model as acoustic tie-breaker."""
    import base64

    env = load_env()
    key = env.get("GEMINI_API_KEY", "").strip()
    wp = Path(wav_path)
    if not key or not wp.exists() or wp.stat().st_size > 8 * 1024 * 1024:
        return False, ""
    t0 = time.time()
    b64 = base64.b64encode(wp.read_bytes()).decode("ascii")
    url = f"{PROVIDER_CATALOG['gemini']['base_url']}/models/{model}:generateContent?key={key}"
    body = json.dumps({
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inlineData": {"mimeType": "audio/wav", "data": b64}},
            ]
        }],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 300},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            txt = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            um = data.get("usageMetadata") or {}
            record_quota_event("gemini", model, resp.status, bool(txt), um.get("promptTokenCount", 0), um.get("candidatesTokenCount", 0), latency_ms=int((time.time() - t0) * 1000), note="audio_tiebreak")
            return bool(txt), txt
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="ignore")[:180]
        record_quota_event("gemini", model, e.code, False, latency_ms=int((time.time() - t0) * 1000), note=msg)
        return False, ""
    except Exception as e:
        record_quota_event("gemini", model, 0, False, latency_ms=int((time.time() - t0) * 1000), note=str(e))
        return False, ""


def swarm_fanout(role: str, system: str, prompt: str, max_workers: int = 3, max_tokens: int = 2400) -> list[dict[str, Any]]:
    """Run parallel heterogeneous API workers for a role (swarm consensus pattern)."""
    targets = ROLE_ROUTES.get(role) or ROLE_ROUTES["fast_code_reviewer"]
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(targets))) as ex:
        futs = {ex.submit(call_role_model, p, m, system, prompt, max_tokens): (p, m) for p, m in targets[:max_workers]}
        for fut in as_completed(futs):
            p, m = futs[fut]
            ok, txt, meta = fut.result()
            results.append({"provider": p, "model": m, "ok": ok, "text": txt, "meta": meta})
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sync-registry", help="Write canonical .agents/ai_provider_registry.json")
    sub.add_parser("status", help="Print live OpenRouter credits + quota snapshot ledger")
    ask = sub.add_parser("swarm-ask", help="Run parallel heterogeneous swarm query for a role")
    ask.add_argument("--role", default="fast_code_reviewer", choices=sorted(ROLE_ROUTES))
    ask.add_argument("--prompt", required=True)
    ask.add_argument("--system", default="Be concise and exact.")
    args = p.parse_args()

    if args.cmd == "sync-registry":
        out = write_registry()
        print("Wrote registry ->", out)
    elif args.cmd == "status":
        env = load_env()
        or_key = env.get("OPENROUTER_API_KEY", "")
        or_live = None
        if or_key:
            try:
                req = urllib.request.Request("https://openrouter.ai/api/v1/auth/key", headers={"Authorization": f"Bearer {or_key}"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    or_live = json.loads(r.read().decode()).get("data", {}).get("free_model_daily_requests")
            except Exception:
                pass
        snap = json.loads(QUOTA_SNAP_PATH.read_text()) if QUOTA_SNAP_PATH.exists() else {}
        print(json.dumps({"openrouter_free_daily": or_live, "snapshot": snap}, indent=2))
    elif args.cmd == "swarm-ask":
        write_registry()
        res = swarm_fanout(args.role, args.system, args.prompt)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
