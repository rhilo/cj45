#!/usr/bin/env python3
"""CLI entrypoint for BF16 LoRA training."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cyberllm.train.trainer import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
