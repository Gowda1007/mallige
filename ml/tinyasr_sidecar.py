#!/usr/bin/env python3
"""Lightweight CLI sidecar for Zapformer-c6 (.tzf / .tzf.gz) Kannada inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="Path to mallige-kn-v04.tzf.gz or ta-te-kn-ml.tzf")
    p.add_argument("--wav", type=Path, required=True, help="Path to 16kHz mono PCM16 WAV")
    p.add_argument("--lang", default="kn")
    args = p.parse_args()

    if not args.model.is_file() or args.model.stat().st_size < 1_000_000:
        print("", end="")
        sys.exit(2)
    try:
        from tinyasr import TinyASR  # type: ignore
    except ImportError:
        sys.exit(3)

    asr = TinyASR(str(args.model))
    txt = asr.transcribe(str(args.wav), lang=args.lang) or ""
    print(txt.strip())


if __name__ == "__main__":
    main()
