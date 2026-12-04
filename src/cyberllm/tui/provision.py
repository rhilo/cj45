"""Environment inspection and uv-powered self-provisioning for CyberLLM."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from cyberllm.hardware.gpu import query_nvidia_gpus
from cyberllm.paths import resolve_workspace_dir


@dataclass(slots=True)
class RuntimePaths:
    """Resolved workspace, virtual environment, and persistent cache locations."""

    workspace_dir: Path
    venv_dir: Path
    venv_python: Path
    cache_dir: Path
    uv_cache_dir: Path
    uv_python_dir: Path
    hf_home: Path
    hf_token_path: Path
    torch_extensions_dir: Path
    pip_cache_dir: Path
    logs_dir: Path
    env_file: Path


@dataclass(slots=True)
class ProvisionStep:
    """Single provisioning command executed with live stdout/stderr streaming."""

    step_id: str
    label: str
    command: list[str]
    env_overrides: dict[str, str]
    optional: bool = False
    description: str = ""


def _existing_anchor(path: Path) -> Path:
    cur = path
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def _dir_supports_chmod(directory: Path) -> bool:
    """Return True if directory allows POSIX chmod (False on restricted network/FUSE mounts)."""
    anchor = _existing_anchor(directory)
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


def _dir_supports_hardlink(directory: Path) -> bool:
    """Return True if directory supports hardlinks (False on restricted network/FUSE mounts)."""
    anchor = _existing_anchor(directory)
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


def _same_filesystem(a: Path, b: Path) -> bool:
    try:
        return _existing_anchor(a).stat().st_dev == _existing_anchor(b).stat().st_dev
    except OSError:
        return False


def _resolve_posix_dir(env_var: str, fallback: Path) -> Path:
    """Use env_var if set AND its filesystem supports chmod; otherwise fall back to POSIX local disk."""
    raw = os.environ.get(env_var)
    if raw:
        candidate = Path(raw)
        if _dir_supports_chmod(candidate):
            return candidate
    return fallback


def resolve_runtime_paths(repo_dir: Path) -> RuntimePaths:
    """Pick persistent /workspace on RunPod pods or repo-local dirs on macOS/Linux."""
    workspace = resolve_workspace_dir(repo_dir)
    posix_ok = _dir_supports_chmod(workspace)

    cache_dir = workspace / ".cache"
    # Wheel/archive extraction (uv, pip, uv-python) and compiled .so extensions call chmod;
    # override even pre-set container env vars (e.g. UV_CACHE_DIR=/workspace/.cache/uv) when
    # their target mount rejects chmod, while keeping HF weights & outputs on /workspace.
    exec_cache_root = cache_dir if posix_ok else (Path.home() / ".cache" / "cyberllm")
    default_venv = (workspace / ".venv") if posix_ok else (exec_cache_root / "venv")
    venv_dir = _resolve_posix_dir("CYBERLLM_VENV", default_venv)

    bin_py = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    # Hugging Face Hub uses filelock (flock), symlinks, and hf_xet/hf_transfer writes
    # that deadlock on S3-backed FUSE mounts (e.g. RunPod Global volumes); keep HF_HOME on POSIX disk.
    hf_home = _resolve_posix_dir("HF_HOME", exec_cache_root / "huggingface")

    return RuntimePaths(
        workspace_dir=workspace,
        venv_dir=venv_dir,
        venv_python=bin_py,
        cache_dir=cache_dir,
        uv_cache_dir=_resolve_posix_dir("UV_CACHE_DIR", exec_cache_root / "uv"),
        uv_python_dir=_resolve_posix_dir("UV_PYTHON_INSTALL_DIR", exec_cache_root / "uv-python"),
        hf_home=hf_home,
        hf_token_path=hf_home / "token",
        torch_extensions_dir=_resolve_posix_dir(
            "TORCH_EXTENSIONS_DIR", exec_cache_root / "torch_extensions"
        ),
        pip_cache_dir=_resolve_posix_dir("PIP_CACHE_DIR", exec_cache_root / "pip"),
        logs_dir=workspace / "logs",
        env_file=workspace / ".env.sh",
    )


def build_cache_env(paths: RuntimePaths) -> dict[str, str]:
    """Environment variables ensuring POSIX-safe caches and fast HF pulls."""
    can_hardlink = _same_filesystem(paths.uv_cache_dir, paths.venv_dir) and _dir_supports_hardlink(
        paths.uv_cache_dir
    )
    requested_link_mode = os.environ.get("UV_LINK_MODE")
    if requested_link_mode and (requested_link_mode != "hardlink" or can_hardlink):
        link_mode = requested_link_mode
    else:
        link_mode = "hardlink" if can_hardlink else "copy"

    env: dict[str, str] = {
        "UV_CACHE_DIR": str(paths.uv_cache_dir),
        "UV_PYTHON_INSTALL_DIR": str(paths.uv_python_dir),
        "UV_LINK_MODE": link_mode,
        "HF_HOME": str(paths.hf_home),
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TORCH_EXTENSIONS_DIR": str(paths.torch_extensions_dir),
        "PIP_CACHE_DIR": str(paths.pip_cache_dir),
    }

    # Guard against container-preset TMPDIR / XDG / Triton / TorchInductor caches pointing to a no-chmod mount
    raw_tmp = os.environ.get("TMPDIR")
    if raw_tmp and not _dir_supports_chmod(Path(raw_tmp)):
        env["TMPDIR"] = "/tmp"
    exec_root = paths.uv_cache_dir.parent
    raw_xdg = os.environ.get("XDG_CACHE_HOME")
    if raw_xdg and not _dir_supports_chmod(Path(raw_xdg)):
        env["XDG_CACHE_HOME"] = str(exec_root)
    raw_triton = os.environ.get("TRITON_CACHE_DIR")
    if raw_triton and not _dir_supports_chmod(Path(raw_triton)):
        env["TRITON_CACHE_DIR"] = str(exec_root / "triton")
    raw_inductor = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if raw_inductor and not _dir_supports_chmod(Path(raw_inductor)):
        env["TORCHINDUCTOR_CACHE_DIR"] = str(exec_root / "torchinductor")

    return env


def build_job_env(paths: RuntimePaths) -> dict[str, str]:
    """Environment variables for child data/training jobs (disables tqdm \\r progress noise)."""
    env = build_cache_env(paths)
    env.update(
        {
            "TQDM_DISABLE": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "DATASETS_DISABLE_PROGRESS_BARS": "1",
        }
    )
    return env


def is_running_in_venv(venv_dir: Path) -> bool:
    """Detect whether the current interpreter's sys.prefix matches venv_dir (symlink-safe)."""
    try:
        return Path(sys.prefix).resolve() == venv_dir.resolve()
    except OSError:
        return False


def has_hf_token(paths: RuntimePaths | None = None) -> bool:
    """Return True if an HF token is set in env or saved on disk."""
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    if paths is not None and paths.hf_token_path.exists():
        return bool(paths.hf_token_path.read_text(encoding="utf-8").strip())
    default_tok = Path.home() / ".cache" / "huggingface" / "token"
    if default_tok.exists():
        return bool(default_tok.read_text(encoding="utf-8").strip())
    return False


def save_hf_token(paths: RuntimePaths, token: str) -> Path:
    """Persist HF token cleanly to $HF_HOME/token (0600 when supported) so huggingface_hub reads it automatically."""
    cleaned = token.strip()
    if not cleaned:
        raise ValueError("HF token cannot be empty.")
    paths.hf_home.mkdir(parents=True, exist_ok=True)
    paths.hf_token_path.write_text(cleaned + "\n", encoding="utf-8")
    try:
        os.chmod(paths.hf_token_path, 0o600)
    except OSError:
        # Network/FUSE mounts (e.g. RunPod MooseFS) can disallow chmod with EPERM
        pass
    os.environ["HF_TOKEN"] = cleaned
    return paths.hf_token_path


def write_env_file(paths: RuntimePaths) -> Path:
    """Write persistent .env.sh in workspace_dir without touching stored HF token files."""
    paths.workspace_dir.mkdir(parents=True, exist_ok=True)
    for d in (
        paths.cache_dir,
        paths.uv_cache_dir,
        paths.uv_python_dir,
        paths.hf_home,
        paths.torch_extensions_dir,
        paths.pip_cache_dir,
        paths.logs_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    env_map = build_cache_env(paths)
    lines = ["# Auto-generated by cyberllm tui/setup"]
    for k, v in env_map.items():
        lines.append(f'export {k}="{v}"')
    lines.extend(
        [
            f'if [ -f "{paths.venv_dir / "bin" / "activate"}" ]; then',
            f'    source "{paths.venv_dir / "bin" / "activate"}"',
            "fi",
            "",
        ]
    )
    paths.env_file.write_text("\n".join(lines), encoding="utf-8")
    return paths.env_file


def _pkg_version(dist_name: str, module_name: str) -> tuple[bool, str | None]:
    if importlib.util.find_spec(module_name) is None:
        return False, None
    try:
        return True, importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return True, "installed"


def find_uv_binary() -> str | None:
    """Locate uv on PATH or standard Astral installer paths."""
    found = shutil.which("uv")
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / "uv",
        Path.home() / ".cargo" / "bin" / "uv",
        Path("/usr/local/bin/uv"),
    ):
        if candidate.exists() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _nvidia_capabilities() -> tuple[bool, bool]:
    gpus = query_nvidia_gpus(timeout_s=1.0)
    if not gpus:
        return False, False
    return True, any(g.bf16_supported for g in gpus)


def _probe_current_python(paths: RuntimePaths | None = None) -> dict[str, Any]:
    """Inspect active Python packages via importlib ONLY (never imports torch inside TUI)."""
    pkgs: dict[str, dict[str, Any]] = {}
    targets = (
        ("textual", "textual", "textual"),
        ("rich", "rich", "rich"),
        ("pyyaml", "PyYAML", "yaml"),
        ("torch", "torch", "torch"),
        ("unsloth", "unsloth", "unsloth"),
        ("transformers", "transformers", "transformers"),
        ("trl", "trl", "trl"),
        ("datasets", "datasets", "datasets"),
        ("pyarrow", "pyarrow", "pyarrow"),
        ("hf_transfer", "hf_transfer", "hf_transfer"),
        ("cyberllm", "cyberllm", "cyberllm"),
    )
    for key, dist, mod in targets:
        ok, ver = _pkg_version(dist, mod)
        pkgs[key] = {"installed": ok, "version": ver}

    tf_ver = pkgs["transformers"]["version"] or ""
    tf_v5 = False
    if tf_ver:
        try:
            tf_v5 = int(tf_ver.split(".", 1)[0]) >= 5
        except ValueError:
            tf_v5 = False

    cuda_ok, bf16_ok = _nvidia_capabilities()
    venv_active = (
        is_running_in_venv(paths.venv_dir)
        if paths is not None
        else (sys.prefix != sys.base_prefix)
    )

    return {
        "python": sys.executable,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "venv_active": venv_active,
        "uv_available": bool(find_uv_binary()),
        "tmux_available": bool(shutil.which("tmux")),
        "hf_token_set": has_hf_token(paths),
        "cuda_available": cuda_ok,
        "bf16_supported": bf16_ok,
        "transformers_v5_plus": tf_v5,
        "packages": pkgs,
    }


def check_environment_status(
    python_exe: str | None = None,
    paths: RuntimePaths | None = None,
) -> dict[str, Any]:
    """Inspect active or target Python interpreter packages without importing CUDA/torch."""
    same_interpreter = not python_exe or (
        Path(python_exe).parent.resolve() == Path(sys.executable).parent.resolve()
        and Path(python_exe).name == Path(sys.executable).name
    )
    if same_interpreter:
        return _probe_current_python(paths)

    target = Path(python_exe)
    if not target.exists():
        return {
            "python": str(target),
            "python_version": None,
            "venv_active": False,
            "uv_available": bool(find_uv_binary()),
            "tmux_available": bool(shutil.which("tmux")),
            "hf_token_set": has_hf_token(paths),
            "cuda_available": False,
            "bf16_supported": False,
            "transformers_v5_plus": False,
            "packages": {},
        }

    probe_code = (
        "import json, sys, importlib.util, importlib.metadata; "
        "t=[('textual','textual','textual'),('rich','rich','rich'),('pyyaml','PyYAML','yaml'),"
        "('torch','torch','torch'),('unsloth','unsloth','unsloth'),('transformers','transformers','transformers'),"
        "('trl','trl','trl'),('datasets','datasets','datasets'),('pyarrow','pyarrow','pyarrow'),"
        "('hf_transfer','hf_transfer','hf_transfer'),('cyberllm','cyberllm','cyberllm')]; "
        "pkgs={}; "
        "\nfor k,d,m in t:\n"
        " ok=importlib.util.find_spec(m) is not None\n"
        " v=None\n"
        " if ok:\n"
        "  try: v=importlib.metadata.version(d)\n"
        "  except Exception: v='installed'\n"
        " pkgs[k]={'installed':ok,'version':v}\n"
        "pyver=f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}'\n"
        "print(json.dumps({'python':sys.executable,'python_version':pyver,'venv_active':sys.prefix!=sys.base_prefix,'packages':pkgs}))"
    )
    try:
        proc = subprocess.run(
            [str(target), "-c", probe_code],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout.strip())
            tf_ver = data.get("packages", {}).get("transformers", {}).get("version") or ""
            tf_v5 = False
            if tf_ver:
                try:
                    tf_v5 = int(tf_ver.split(".", 1)[0]) >= 5
                except ValueError:
                    tf_v5 = False
            cuda_ok, bf16_ok = _nvidia_capabilities()
            data["uv_available"] = bool(find_uv_binary())
            data["tmux_available"] = bool(shutil.which("tmux"))
            data["hf_token_set"] = has_hf_token(paths)
            data["cuda_available"] = cuda_ok
            data["bf16_supported"] = bf16_ok
            data["transformers_v5_plus"] = tf_v5
            return data
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        pass
    return _probe_current_python(paths)


def is_full_stack_ready(status: dict[str, Any]) -> bool:
    """Return True when all runtime data/training/TUI dependencies are installed."""
    pkgs = status.get("packages", {})
    required = ("textual", "rich", "pyyaml", "torch", "unsloth", "transformers", "datasets", "pyarrow")
    return all(bool(pkgs.get(name, {}).get("installed")) for name in required)


def build_provision_plan(
    paths: RuntimePaths,
    repo_dir: Path,
    status: dict[str, Any],
    force_reinstall: bool = False,
) -> list[ProvisionStep]:
    """Construct minimal, fast uv provisioning steps for the Pod/workspace."""
    env_overrides = build_cache_env(paths)
    extra_bins = [str(Path.home() / ".local" / "bin"), str(Path.home() / ".cargo" / "bin")]
    cur_path = os.environ.get("PATH", "")
    missing_bins = [b for b in extra_bins if b not in cur_path.split(os.pathsep)]
    if missing_bins:
        env_overrides["PATH"] = os.pathsep.join([*missing_bins, cur_path]) if cur_path else os.pathsep.join(missing_bins)
    uv_bin = find_uv_binary() or "uv"
    pkgs = status.get("packages", {})
    steps: list[ProvisionStep] = []
    reinstall_flag = ["--reinstall"] if force_reinstall else []

    if not find_uv_binary():
        steps.append(
            ProvisionStep(
                step_id="install_uv",
                label="Install Astral uv package manager",
                command=["bash", "-lc", "curl -LsSf https://astral.sh/uv/install.sh | sh"],
                env_overrides=env_overrides,
                description="Fast parallel wheel resolver and hardlink cache.",
            )
        )

    if not paths.venv_python.exists():
        steps.append(
            ProvisionStep(
                step_id="create_venv",
                label=f"Create Python 3.12 venv at {paths.venv_dir}",
                command=[uv_bin, "venv", str(paths.venv_dir), "--python", "3.12", "--seed"],
                env_overrides=env_overrides,
                description="Persistent virtual environment.",
            )
        )

    need_unsloth = force_reinstall or not (
        pkgs.get("unsloth", {}).get("installed") and pkgs.get("torch", {}).get("installed")
    )
    if need_unsloth:
        steps.append(
            ProvisionStep(
                step_id="install_unsloth",
                label="Install Unsloth + auto-detected PyTorch CUDA backend",
                command=[
                    uv_bin,
                    "pip",
                    "install",
                    "--python",
                    str(paths.venv_python),
                    *reinstall_flag,
                    "unsloth",
                    "--torch-backend=auto",
                ],
                env_overrides=env_overrides,
                description="Fused Gated DeltaNet kernels & BF16 LoRA backend.",
            )
        )

    data_pkgs = ("datasets", "pyarrow", "pyyaml", "tqdm", "hf_transfer", "textual", "rich", "pytest")
    missing_data = [
        p for p in data_pkgs if force_reinstall or not pkgs.get(p, {}).get("installed")
    ]
    if missing_data or force_reinstall:
        steps.append(
            ProvisionStep(
                step_id="install_stack",
                label="Install Hugging Face data, Parquet, TUI, and test stack",
                command=[
                    uv_bin,
                    "pip",
                    "install",
                    "--python",
                    str(paths.venv_python),
                    *reinstall_flag,
                    *data_pkgs,
                ],
                env_overrides=env_overrides,
                description="datasets, pyarrow, pyyaml, tqdm, hf_transfer, textual, rich, pytest.",
            )
        )

    if (repo_dir / "pyproject.toml").exists() and (
        force_reinstall or not pkgs.get("cyberllm", {}).get("installed")
    ):
        steps.append(
            ProvisionStep(
                step_id="install_editable",
                label="Install cyberllm editable package",
                command=[
                    uv_bin,
                    "pip",
                    "install",
                    "--python",
                    str(paths.venv_python),
                    *reinstall_flag,
                    "-e",
                    str(repo_dir),
                    "--no-deps",
                ],
                env_overrides=env_overrides,
                description="Expose cyberllm-tui / preprocess / train / eval / export CLI.",
            )
        )

    steps.append(
        ProvisionStep(
            step_id="verify_stack",
            label="Verify Unsloth, CUDA, BF16, and transformers",
            command=[
                str(paths.venv_python),
                "-c",
                (
                    "from unsloth import FastLanguageModel; "
                    "import torch, transformers; "
                    "c=torch.cuda.is_available(); "
                    "b=torch.cuda.is_bf16_supported() if c else False; "
                    "g=torch.cuda.get_device_name(0) if c else 'CPU'; "
                    "print(f'VERIFY OK | torch={torch.__version__} | cuda={c} ({g}) | bf16={b} | transformers={transformers.__version__}')"
                ),
            ],
            env_overrides=env_overrides,
            description="Final import and hardware sanity check.",
        )
    )
    return steps
