"""NVIDIA driver snitch via nvidia-smi plus host CPU/RAM/disk telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time


@dataclass(slots=True)
class GpuSnapshot:
    """Point-in-time telemetry snapshot for a single NVIDIA GPU."""

    index: int
    name: str
    vram_total_mb: int
    vram_used_mb: int
    vram_free_mb: int
    gpu_util_pct: float
    mem_util_pct: float
    temp_c: float
    power_w: float
    power_limit_w: float
    sm_clock_mhz: int
    driver_version: str
    compute_cap: str
    bf16_supported: bool
    available: bool = True
    timestamp: float = field(default_factory=time.time)

    @property
    def vram_total_gb(self) -> float:
        return round(self.vram_total_mb / 1024.0, 2)

    @property
    def vram_used_gb(self) -> float:
        return round(self.vram_used_mb / 1024.0, 2)

    @property
    def vram_free_gb(self) -> float:
        return round(self.vram_free_mb / 1024.0, 2)

    @property
    def vram_pct(self) -> float:
        if self.vram_total_mb <= 0:
            return 0.0
        return round((self.vram_used_mb / self.vram_total_mb) * 100.0, 1)


@dataclass(slots=True)
class SystemSnapshot:
    """Combined GPU and host system telemetry snapshot."""

    gpus: list[GpuSnapshot]
    cpu_cores: int
    ram_total_gb: float
    ram_used_gb: float
    disk_path: str
    disk_total_gb: float
    disk_free_gb: float
    timestamp: float = field(default_factory=time.time)

    @property
    def primary_gpu(self) -> GpuSnapshot | None:
        return self.gpus[0] if self.gpus else None


def _parse_int(raw: str, default: int = 0) -> int:
    val = raw.strip()
    if not val or val.startswith("["):
        return default
    try:
        return int(float(val))
    except ValueError:
        return default


def _parse_float(raw: str, default: float = 0.0) -> float:
    val = raw.strip()
    if not val or val.startswith("["):
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _supports_bf16(compute_cap: str) -> bool:
    """Ampere (8.0+), Ada (8.9), Hopper (9.0), and Blackwell (10.0/12.0) support native BF16."""
    clean = compute_cap.strip()
    if not clean or clean.startswith("["):
        return False
    try:
        major = int(clean.split(".", 1)[0])
        return major >= 8
    except ValueError:
        return False


def parse_nvidia_smi_csv(csv_text: str) -> list[GpuSnapshot]:
    """Parse `nvidia-smi --format=csv,noheader,nounits` output into GpuSnapshot items."""
    snapshots: list[GpuSnapshot] = []
    now = time.time()

    for line in csv_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 13:
            continue
        compute_cap = parts[12]
        snapshots.append(
            GpuSnapshot(
                index=_parse_int(parts[0]),
                name=parts[1],
                vram_total_mb=_parse_int(parts[2]),
                vram_used_mb=_parse_int(parts[3]),
                vram_free_mb=_parse_int(parts[4]),
                gpu_util_pct=_parse_float(parts[5]),
                mem_util_pct=_parse_float(parts[6]),
                temp_c=_parse_float(parts[7]),
                power_w=_parse_float(parts[8]),
                power_limit_w=_parse_float(parts[9]),
                sm_clock_mhz=_parse_int(parts[10]),
                driver_version=parts[11],
                compute_cap=compute_cap,
                bf16_supported=_supports_bf16(compute_cap),
                available=True,
                timestamp=now,
            )
        )

    return snapshots


_NVIDIA_SMI_QUERY = (
    "index,name,memory.total,memory.used,memory.free,"
    "utilization.gpu,utilization.memory,temperature.gpu,"
    "power.draw,power.limit,clocks.current.graphics,"
    "driver_version,compute_cap"
)


def query_nvidia_gpus(timeout_s: float = 2.0) -> list[GpuSnapshot]:
    """Query local NVIDIA GPUs via nvidia-smi; returns [] cleanly when unavailable."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [
                exe,
                f"--query-gpu={_NVIDIA_SMI_QUERY}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    return parse_nvidia_smi_csv(proc.stdout)


def _query_host_ram_gb() -> tuple[float, float]:
    """Return (ram_total_gb, ram_used_gb) on Linux or macOS without external deps."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            values: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if ":" not in line:
                    continue
                k, rest = line.split(":", 1)
                num = rest.strip().split(" ", 1)[0]
                if num.isdigit():
                    values[k] = int(num)
            total_kb = values.get("MemTotal", 0)
            avail_kb = values.get("MemAvailable", values.get("MemFree", 0))
            if total_kb > 0:
                total_gb = total_kb / (1024.0 * 1024.0)
                used_gb = max(0.0, (total_kb - avail_kb) / (1024.0 * 1024.0))
                return round(total_gb, 1), round(used_gb, 1)
        except OSError:
            pass

    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                total_bytes = int(proc.stdout.strip())
                return round(total_bytes / (1024.0**3), 1), 0.0
        except (OSError, subprocess.SubprocessError):
            pass

    return 0.0, 0.0


def query_system_snapshot(workspace_dir: str = "/workspace") -> SystemSnapshot:
    """Gather NVIDIA GPU telemetry alongside CPU, RAM, and workspace disk stats."""
    gpus = query_nvidia_gpus()
    cpu_cores = os.cpu_count() or 1
    ram_total_gb, ram_used_gb = _query_host_ram_gb()

    target_path = Path(workspace_dir)
    if not target_path.exists():
        target_path = Path.cwd()
    try:
        usage = shutil.disk_usage(target_path)
        disk_total_gb = round(usage.total / (1024.0**3), 1)
        disk_free_gb = round(usage.free / (1024.0**3), 1)
    except OSError:
        disk_total_gb, disk_free_gb = 0.0, 0.0

    return SystemSnapshot(
        gpus=gpus,
        cpu_cores=cpu_cores,
        ram_total_gb=ram_total_gb,
        ram_used_gb=ram_used_gb,
        disk_path=str(target_path),
        disk_total_gb=disk_total_gb,
        disk_free_gb=disk_free_gb,
    )
