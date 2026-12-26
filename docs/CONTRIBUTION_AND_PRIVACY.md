# Mallige — Contribution & Privacy/NER Scrubbing Spec

**File:** `docs/CONTRIBUTION_AND_PRIVACY.md`
**Status:** v0.1 (draft)
**Scope:** Web home (`mallige.nithyanandagowda.tech`), contribution gate, pre-storage scrubbing pipeline.

---

## 1. Web Home

### 1.1 Purpose
Single-page app that turns mic / uploaded audio / uploaded video into a Kannada transcript, and optionally relays a phone recording to a paired PC session.

### 1.2 Endpoints

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | UI (record, upload, relay pairing) |
| `/api/transcribe` | POST | Multipart: `audio` or `video` → `{ transcript, segments, lang }` |
| `/api/relay/pair` | POST | Phone → 6-digit code, returns `{ code, expires_at }` |
| `/api/relay/upload` | POST | Phone uploads blob with `code`; PC polls `/api/relay/fetch` |
| `/api/relay/fetch` | GET | PC retrieves pending blob by `code` |
| `/api/contribute` | POST | Opt-in submission (see §2) |

### 1.3 Inference
- Backend calls a **Hugging Face Space** (free tier) exposing a Kannada ASR model (e.g. Whisper-family fine-tune).
- Timeout: 60 s. On failure, return `503` with `{ error: "asr_unavailable" }`; do **not** queue silently.
- No audio is persisted on the web tier for the transcribe-only path. Blobs live in memory for the request lifetime.

### 1.4 Phone-to-PC Relay
- Pairing code: 6 digits, TTL 10 min, single-use.
- Blob max size: 50 MB. MIME allowlist: `audio/*`, `video/*`.
- Relay blobs are **not** stored server-side beyond the TTL window; PC must fetch before expiry.
- Relay path is **not** a contribution path. Contribution requires §2.

---

## 2. Opt-in Contribution Gate

Contribution is **off by default**. The gate appears only when the user clicks *Contribute this clip*.

### 2.1 Required checkboxes (both must be checked)

1. **Rights ownership** — *"I own the rights to this recording, or have explicit permission from all speakers to license it."*
2. **License consent** — *"I license this recording and its transcript under CC-BY-4.0."*

Submission is blocked unless both are `true`. Server re-validates; client-side state is not trusted.

### 2.2 Optional metadata

| Field | Type | Notes |
|---|---|---|
| `district` | enum (Karnataka districts) | Optional |
| `dialect_tag` | free string ≤ 32 chars | Optional, e.g. `north-karnataka`, `coastal`, `mysuru` |
| `speaker_count` | int 1–10 | Optional |
| `notes` | string ≤ 280 chars | Optional, no PII (validated) |

### 2.3 Request shape

```json
{
  "consent": { "rights": true, "cc_by_4_0": true },
  "meta": { "district": "Dharwad", "dialect_tag": "north-karnataka" },
  "blob_ref": "relay:<code> | upload:<tmp_id>"
}
```

Server rejects with `400 consent_required` if either flag is missing.

---

## 3. PII & NER Scrubbing (pre-storage)

Runs **after** consent validation, **before** any durable write. Failure = quarantine, never silent drop.

### 3.1 Pipeline

```
blob → container/EXIF strip → ASR transcript → regex pass → NER pass
     → redact or quarantine → write to storage (or /quarantine)
```

### 3.2 Metadata stripping
- Strip EXIF, XMP, ID3, MP4 `udta`/`meta` atoms, GPS, device model, timestamps.
- Re-encode audio to 16 kHz mono WAV; video to H.264 + AAC, no metadata atoms.
- Use `ffmpeg -map_metadata -1 -fflags +bitexact`.

### 3.3 Regex pass (transcript + any OCR'd on-screen text)

| Class | Pattern (indicative) | Action |
|---|---|---|
| Phone (IN) | `\b(?:\+91[\-\s]?)?[6-9]\d{9}\b` | Redact |
| Email | RFC-5322-lite | Redact |
| OTP | `\b\d{4,8}\b` near `OTP|one[- ]time|code` | Redact |
| Aadhaar | `\b\d{4}\s?\d{4}\s?\d{4}\b` | Redact |
| PAN | `\b[A-Z]{5}\d{4}[A-Z]\b` | Redact |
| UPI | `\b[\w.\-]{2,}@(?:ok(?:axis|hdfcbank|icici|sbi)|ybl|paytm|upi)\b` | Redact |
| Bank acct / IFSC | `\b[A-Z]{4}0[A-Z0-9]{6}\b`, `\b\d{9,18}\b` near `a/c|account` | Redact |
| URL w/ query | `https?://\S+\?\S+` | Redact query |

Redaction token: `[REDACTED:<class>]`.

### 3.4 NER pass
- Model: lightweight multilingual NER (e.g. `ai4bharat/IndicNER` or spaCy `xx_ent_wiki_sm` fallback).
- Labels of interest: `PERSON`, `GPE`/`LOC` (street-level), `ORG` (only when co-occurring with a person name), `ADDRESS`.
- Policy:
  - **PERSON** → replace with `[SPEAKER]` if it matches a diarized speaker label; otherwise `[NAME]`.
  - **Address-like LOC** (house no