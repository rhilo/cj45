#!/usr/bin/env python3
"""Self-bootstrapping entrypoint for CyberLLM TUI (`python3 tui.py`).

On a fresh RunPod PyTorch pod right after `git clone`:
1. Installs Astral `uv` (if missing) and creates a persistent venv (`/workspace/.venv` or `.venv`)
   with `UV_PYTHON_INSTALL_DIR` kept inside persistent `.cache/uv-python`.
2. Installs ONLY lightweight TUI dependencies (`textual`, `rich`, `pyyaml`) in ~2-4 seconds.
3. Re-execs into `<venv>/bin/python` and opens the interactive Textual TUI, which automatically
   provisions Unsloth + PyTorch CUDA + Hugging Face data stack visually with progress & logs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

_REPO_DIR = Path(__file__).resolve().parent
_SRC_DIR = _REPO_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cyberllm.tui.provision import (  # noqa: E402
    build_cache_env,
    check_environment_status,
    find_uv_binary,
    is_running_in_venv,
    resolve_runtime_paths,
    write_env_file,
)


def _ensure_uv(env: dict[str, str]) -> str:
    uv_bin = find_uv_binary()
    if uv_bin:
        return uv_bin
    print("[cyberllm] Installing Astral uv package manager...", flush=True)
    subprocess.run(
        ["bash", "-lc", "curl -LsSf https://astral.sh/uv/install.sh | sh"],
        env=env,
        check=True,
    )
    uv_bin = find_uv_binary()
    if not uv_bin:
        raise RuntimeError("Astral uv installation completed, but `uv` binary was not found.")
    return uv_bin


def _has_tui_deps(python_exe: Path, venv_dir: Path) -> bool:
    if is_running_in_venv(venv_dir):
        return all(importlib.util.find_spec(m) is not None for m in ("textual", "rich", "yaml"))
    proc = subprocess.run(
        [
            str(python_exe),
            "-c",
            "import textual, rich, yaml",
        ],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def _bootstrap_venv_and_reexec(passthrough_args: list[str]) -> None:
    paths = resolve_runtime_paths(_REPO_DIR)
    env = os.environ.copy()
    env.setdefault("LANG", "C.UTF-8")
    env.setdefault("LC_ALL", "C.UTF-8")
    env.setdefault("PYTHONUTF8", "1")
    env.update(build_cache_env(paths))
    write_env_file(paths)

    if is_running_in_venv(paths.venv_dir) and _has_tui_deps(paths.venv_python, paths.venv_dir):
        return

    uv_bin = _ensure_uv(env)
    if not paths.venv_python.exists():
        print(f"[cyberllm] Creating persistent venv at {paths.venv_dir}...", flush=True)
        subprocess.run(
            [uv_bin, "venv", str(paths.venv_dir), "--python", "3.12", "--seed"],
            env=env,
            check=True,
        )

    if not _has_tui_deps(paths.venv_python, paths.venv_dir):
        print("[cyberllm] Installing TUI core (textual, rich, pyyaml) via uv...", flush=True)
        subprocess.run(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(paths.venv_python),
                "textual>=1.0.0",
                "rich>=13.9.0",
                "pyyaml>=6.0",
            ],
            env=env,
            check=True,
        )

    print(f"[cyberllm] Launching TUI inside {paths.venv_python}...", flush=True)
    os.execve(
        str(paths.venv_python),
        [str(paths.venv_python), str(Path(__file__).resolve()), "--no-bootstrap", *passthrough_args],
        env,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CyberLLM Self-Bootstrapping TUI")
    parser.add_argument(
        "--no-bootstrap",
        action="store_true",
        help="Skip creating/switching into the managed venv and run with current Python.",
    )
    parser.add_argument(
        "--no-auto-setup",
        action="store_true",
        help="Do not automatically start dependency provisioning on TUI launch.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Print resolved runtime paths and environment status JSON, then exit.",
    )
    args, remainder = parser.parse_known_args(argv)

    if args.check_only:
        paths = resolve_runtime_paths(_REPO_DIR)
        status = check_environment_status(sys.executable, paths=paths)
        payload = {
            "repo_dir": str(_REPO_DIR),
            "workspace_dir": str(paths.workspace_dir),
            "venv_dir": str(paths.venv_dir),
            "env_file": str(paths.env_file),
            "status": status,
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not args.no_bootstrap:
        passthrough = [*remainder]
        if args.no_auto_setup:
            passthrough.append("--no-auto-setup")
        _bootstrap_venv_and_reexec(passthrough)

    from cyberllm.tui.app import main as tui_main  # noqa: E402

    tui_args = ["--repo-dir", str(_REPO_DIR)]
    if args.no_auto_setup:
        tui_args.append("--no-auto-setup")
    return tui_main(tui_args)


if __name__ == "__main__":
    raise SystemExit(main())
