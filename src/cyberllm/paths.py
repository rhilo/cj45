"""Portable workspace path resolution and S3/FUSE-safe filesystem helpers."""

from __future__ import annotations

import os
from pathlib import Path
import shutil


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


def existing_anchor(path: Path) -> Path:
    """Walk up to the nearest existing directory so stat/probe works before creation."""
    cur = path
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def dir_supports_chmod(directory: Path) -> bool:
    """Return True if directory allows POSIX chmod (False on RunPod Global S3/FUSE mounts)."""
    anchor = existing_anchor(directory)
    probe = anchor / f".cyberllm_chmod_probe_{os.getpid()}"
    try:
        probe.write_text("", encoding="utf-8")
        os.chmod(probe, 0o600)
        return True
    except OSError:
        return False
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass


def dir_supports_hardlink(directory: Path) -> bool:
    """Return True if directory allows POSIX hardlinks."""
    anchor = existing_anchor(directory)
    src = anchor / f".cyberllm_hl_src_{os.getpid()}"
    dst = anchor / f".cyberllm_hl_dst_{os.getpid()}"
    try:
        src.write_text("", encoding="utf-8")
        os.link(src, dst)
        return True
    except OSError:
        return False
    finally:
        for p in (dst, src):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def same_filesystem(a: Path, b: Path) -> bool:
    """Return True if paths a and b reside on the same filesystem device."""
    try:
        return existing_anchor(a).stat().st_dev == existing_anchor(b).stat().st_dev
    except OSError:
        return False


def local_posix_cache_root() -> Path:
    """Local POSIX NVMe scratch/cache root used when /workspace is a non-POSIX S3/FUSE mount."""
    return Path.home() / ".cache" / "cyberllm"


def resolve_live_log_path(
    raw_path: str | Path,
    workspace_dir: Path | None = None,
) -> Path:
    """Keep high-frequency append logs/metrics on POSIX disk when /workspace is S3/FUSE."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    ws = workspace_dir if workspace_dir is not None else resolve_workspace_dir()
    if dir_supports_chmod(ws):
        return ws / p
    return local_posix_cache_root() / p


def copy_file_sequential(src: Path, dst: Path) -> None:
    """Copy bytes sequentially without copystat/chmod/utime (safe on S3/FUSE mounts)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def copy_tree_sequential(src_dir: Path, dst_dir: Path) -> None:
    """Recursively copy a directory tree using raw byte copies (zero chmod/copystat calls)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.rglob("*")):
        rel = item.relative_to(src_dir)
        target = dst_dir / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            copy_file_sequential(item, target)
