"""Portable workspace path resolution so configs never hardcode host-specific paths."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_workspace_dir(repo_dir: Path | None = None) -> Path:
    """Resolve persistent /workspace on RunPod pods or fall back to repo_dir / cwd."""
    env_ws = os.environ.get("CYBERLLM_WORKSPACE")
    if env_ws:
        return Path(env_ws).resolve()
    ws = Path("/workspace")
    if ws.exists() and os.access(ws, os.W_OK):
        return ws
    return (repo_dir or Path.cwd()).resolve()


def resolve_workspace_path(
    raw_path: str | Path,
    workspace_dir: Path | None = None,
) -> Path:
    """Resolve a config path against workspace_dir when relative; keep absolute paths intact."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    base = workspace_dir if workspace_dir is not None else resolve_workspace_dir()
    return base / p


def to_workspace_relative(path: str | Path, workspace_dir: Path) -> str:
    """Convert an absolute path inside workspace_dir back into a portable relative POSIX path."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    try:
        rel = p.resolve().relative_to(workspace_dir.resolve())
        return rel.as_posix()
    except ValueError:
        return p.as_posix()
