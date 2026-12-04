"""Detached background job supervisor client and chunked log tailer for CyberLLM TUI."""

from __future__ import annotations

import codecs
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any


@dataclass(slots=True)
class JobState:
    """Persisted metadata for a detached background stage/pipeline execution."""

    job_id: str
    stages: list[str]
    current_stage: str
    step_index: int
    total_steps: int
    pid: int
    pgid: int
    log_path: str
    status: str  # "running" | "done" | "error" | "stopped"
    exit_code: int | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    stage_results: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JobState":
        return cls(
            job_id=str(data.get("job_id", "")),
            stages=[str(s) for s in data.get("stages", [])],
            current_stage=str(data.get("current_stage", "")),
            step_index=int(data.get("step_index", 0)),
            total_steps=int(data.get("total_steps", 0)),
            pid=int(data.get("pid", 0)),
            pgid=int(data.get("pgid", 0)),
            log_path=str(data.get("log_path", "")),
            status=str(data.get("status", "idle")),
            exit_code=int(data["exit_code"]) if data.get("exit_code") is not None else None,
            started_at=float(data.get("started_at", 0.0)),
            finished_at=float(data["finished_at"]) if data.get("finished_at") is not None else None,
            stage_results={str(k): str(v) for k, v in (data.get("stage_results") or {}).items()},
        )


def is_pid_alive(pid: int) -> bool:
    """Return True if process with pid is currently alive (reaping exited direct children)."""
    if pid <= 0:
        return False
    try:
        waited, _ = os.waitpid(pid, os.WNOHANG)
        if waited == pid:
            return False
    except ChildProcessError:
        pass
    except OSError:
        pass

    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class LogFileTailer:
    """Chunk-based log tailer immune to readline buffer limits on \\r progress output."""

    def __init__(self, path: Path | None = None, chunk_size: int = 8192) -> None:
        self.path = path
        self.chunk_size = chunk_size
        self._offset = 0
        self._pending = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def set_path(self, path: Path, from_end: bool = False) -> None:
        self.path = path
        self._pending = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        if from_end and path.exists():
            self._offset = path.stat().st_size
        else:
            self._offset = 0

    def poll_lines(self) -> list[str]:
        if self.path is None or not self.path.exists():
            return []

        size = self.path.stat().st_size
        if size < self._offset:
            self._offset = 0
            self._pending = ""
            self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        if size == self._offset:
            return []

        chunks: list[str] = []
        with self.path.open("rb") as fh:
            fh.seek(self._offset)
            while True:
                data = fh.read(self.chunk_size)
                if not data:
                    break
                chunks.append(self._decoder.decode(data, final=False))
                if len(chunks) >= 32:
                    break
            self._offset = fh.tell()

        if not chunks:
            return []

        buf = self._pending + "".join(chunks)
        normalized = buf.replace("\r\n", "\n").replace("\r", "\n")
        parts = normalized.split("\n")
        self._pending = parts.pop()
        return [line for line in parts if line.strip() != ""]


class JobManager:
    """Launches, tracks, reconnects to, and terminates detached pipeline jobs."""

    def __init__(self, logs_dir: Path) -> None:
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.logs_dir / "active_job.json"

    def get_active_job(self) -> JobState | None:
        if not self.state_path.exists():
            return None
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            state = JobState.from_dict(raw)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None

        if state.status == "running" and not is_pid_alive(state.pid):
            state.status = "error"
            state.finished_at = state.finished_at or time.time()
            self._write_state(state)
        return state

    def is_running(self) -> bool:
        job = self.get_active_job()
        return job is not None and job.status == "running" and is_pid_alive(job.pid)

    def _write_state(self, state: JobState) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def launch(
        self,
        steps: list[dict[str, Any]],
        repo_dir: Path,
        python_exe: str,
        env_overrides: dict[str, str] | None = None,
    ) -> JobState:
        """Spawn a double-forked detached job supervisor that survives TUI exits cleanly."""
        if not steps:
            raise ValueError("Cannot launch job with empty step list.")
        if self.is_running():
            raise RuntimeError("A job is already running. Stop it before starting a new one.")

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        job_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = self.logs_dir / f"job_{job_id}.log"
        spec_path = self.logs_dir / f"job_{job_id}_spec.json"

        stages = [str(s.get("stage", "job")) for s in steps]
        initial_state = JobState(
            job_id=job_id,
            stages=stages,
            current_stage=stages[0],
            step_index=0,
            total_steps=len(steps),
            pid=0,
            pgid=0,
            log_path=str(log_path),
            status="running",
            started_at=time.time(),
            stage_results={s: "running" if i == 0 else "idle" for i, s in enumerate(dict.fromkeys(stages))},
        )
        self._write_state(initial_state)

        spec_payload = {
            "job_id": job_id,
            "repo_dir": str(repo_dir),
            "steps": steps,
        }
        spec_path.write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")

        env = os.environ.copy()
        src_str = str(repo_dir / "src")
        env["PYTHONPATH"] = f"{src_str}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_str
        env["PYTHONUNBUFFERED"] = "1"
        env["TQDM_DISABLE"] = "1"
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        env["DATASETS_DISABLE_PROGRESS_BARS"] = "1"
        if env_overrides:
            env.update(env_overrides)

        supervisor = repo_dir / "scripts" / "run_job.py"
        with log_path.open("ab") as log_fh:
            launcher = subprocess.run(
                [
                    python_exe,
                    str(supervisor),
                    "--spec",
                    str(spec_path),
                    "--state",
                    str(self.state_path),
                    "--daemonize",
                ],
                cwd=str(repo_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=10.0,
            )
        if launcher.returncode != 0:
            raise RuntimeError(f"Failed to daemonize detached job supervisor (rc={launcher.returncode}).")

        job = self.get_active_job()
        return job if job is not None else initial_state

    def stop_active(self, grace_s: float = 2.0) -> bool:
        """Terminate the active detached job process group cleanly (SIGTERM -> SIGKILL)."""
        job = self.get_active_job()
        if job is None or job.status != "running":
            return False

        target_pgid = job.pgid or job.pid
        try:
            os.killpg(target_pgid, signal.SIGTERM)
        except OSError:
            try:
                os.kill(job.pid, signal.SIGTERM)
            except OSError:
                pass

        deadline = time.time() + grace_s
        while time.time() < deadline:
            if not is_pid_alive(job.pid):
                break
            time.sleep(0.05)

        if is_pid_alive(job.pid):
            try:
                os.killpg(target_pgid, signal.SIGKILL)
            except OSError:
                try:
                    os.kill(job.pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.05)

        latest = self.get_active_job()
        if latest is not None and latest.status == "running":
            latest.status = "stopped"
            latest.exit_code = 143
            latest.finished_at = time.time()
            self._write_state(latest)
        return True
