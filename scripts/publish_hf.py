#!/usr/bin/env python3
"""CLI entrypoint for publishing CyberLLM curated dataset and model/GGUF artifacts to Hugging Face Hub."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from cyberllm.publish.hf_hub import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
