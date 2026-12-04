#!/usr/bin/env python3
"""Detached stdlib job supervisor that runs CyberLLM stage commands resiliently."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any


def _write_state_atomic(state_path: Path, data: dict[str, Any]) -> None:
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(state_path)


def _daemonize_and_sync(state_path: Path, state: dict[str, Any], on_ready: Any) -> bool:
    """Fork a detached session leader; parent waits until child registers signals + state."""
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid > 0:
        os.close(w_fd)
        ready = os.read(r_fd, 1)
        os.close(r_fd)
        if ready != b"1":
            raise RuntimeError("Detached job child exited before readiness handshake.")
        return False

    os.close(r_fd)
    os.setsid()
    on_ready()
    state["pid"] = os.getpid()
    state["pgid"] = os.getpgrp()
    state["status"] = "running"
    _write_state_atomic(state_path, state)
    os.write(w_fd, b"1")
    os.close(w_fd)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detached CyberLLM job supervisor.")
    parser.add_argument("--spec", required=True, type=str)
    parser.add_argument("--state", required=True, type=str)
    parser.add_argument("--daemonize", action="store_true")
    args = parser.parse_args(argv)

    spec_path = Path(args.spec)
    state_path = Path(args.state)

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    steps: list[dict[str, Any]] = spec["steps"]
    repo_dir = Path(spec["repo_dir"])

    state: dict[str, Any] = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.exists()
        else {
            "job_id": spec.get("job_id", ""),
            "stages": [s.get("stage", "job") for s in steps],
            "current_stage": steps[0].get("stage", "job") if steps else "",
            "step_index": 0,
            "total_steps": len(steps),
            "pid": os.getpid(),
            "pgid": os.getpgrp(),
            "log_path": "",
            "status": "running",
            "exit_code": None,
            "started_at": time.time(),
            "finished_at": None,
            "stage_results": {},
        }
    )

    child_proc: subprocess.Popen[bytes] | None = None
    stopped = False

    def _handle_sigterm(signum: int, frame: Any) -> None:
        nonlocal stopped
        stopped = True
        if child_proc is not None and child_proc.poll() is None:
            try:
                child_proc.terminate()
            except OSError:
                pass

    def _register_signals() -> None:
        signal.signal(signal.SIGTERM, _handle_sigterm)
        signal.signal(signal.SIGINT, _handle_sigterm)

    if args.daemonize:
        is_child = _daemonize_and_sync(state_path, state, _register_signals)
        if not is_child:
            return 0
    else:
        _register_signals()
        state["pid"] = os.getpid()
        state["pgid"] = os.getpgrp()
        state["status"] = "running"
        _write_state_atomic(state_path, state)

    try:
        for idx, step in enumerate(steps):
            if stopped:
                break

            stage = str(step.get("stage", "job"))
            label = str(step.get("label", stage))
            cmd = [str(c) for c in step["command"]]
            env_over = {str(k): str(v) for k, v in (step.get("env_overrides") or {}).items()}

            state["current_stage"] = stage
            state["step_index"] = idx + 1
            stage_results = dict(state.get("stage_results") or {})
            stage_results[stage] = "running"
            state["stage_results"] = stage_results
            _write_state_atomic(state_path, state)

            print(f"\n[job {idx + 1}/{len(steps)}] {label}", flush=True)
            print(f"$ {' '.join(cmd)}", flush=True)

            env = os.environ.copy()
            env.update(env_over)
            env.setdefault("PYTHONUNBUFFERED", "1")
            env.setdefault("TQDM_DISABLE", "1")
            env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            env.setdefault("DATASETS_DISABLE_PROGRESS_BARS", "1")

            # Keep child in supervisor's own process group so killpg(job.pgid)
            # terminates both supervisor and any nested PyTorch/DataLoader workers cleanly.
            child_proc = subprocess.Popen(
                cmd,
                cwd=str(repo_dir),
                env=env,
                stdin=subprocess.DEVNULL,
            )
            rc = child_proc.wait()
            child_proc = None

            if stopped:
                stage_results[stage] = "error"
                state["stage_results"] = stage_results
                state["status"] = "stopped"
                state["exit_code"] = 143
                state["finished_at"] = time.time()
                _write_state_atomic(state_path, state)
                print("[job] Stopped via SIGTERM.", flush=True)
                return 143

            if rc != 0:
                stage_results[stage] = "error"
                state["stage_results"] = stage_results
                state["status"] = "error"
                state["exit_code"] = rc
                state["finished_at"] = time.time()
                _write_state_atomic(state_path, state)
                print(f"[job] Step '{label}' failed with exit code {rc}.", flush=True)
                return rc

            remaining_stages = [str(s.get("stage", "")) for s in steps[idx + 1 :]]
            if stage not in remaining_stages:
                stage_results[stage] = "done"
                state["stage_results"] = stage_results
                _write_state_atomic(state_path, state)

        if stopped:
            state["status"] = "stopped"
            state["exit_code"] = 143
        else:
            state["status"] = "done"
            state["exit_code"] = 0
        state["finished_at"] = time.time()
        _write_state_atomic(state_path, state)
        print("\n[job] All steps completed cleanly.", flush=True)
        return int(state["exit_code"])
    except Exception as exc:
        state["status"] = "error"
        state["exit_code"] = 1
        state["finished_at"] = time.time()
        _write_state_atomic(state_path, state)
        print(f"[job] Supervisor error: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
