"""Per-iteration JSONL telemetry writer and incremental non-blocking log tailer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class IterationRecord:
    """Single training/evaluation iteration telemetry row."""

    timestamp: float
    run_id: str
    stage: str
    step: int
    max_steps: int
    epoch: float
    loss: float | None = None
    eval_loss: float | None = None
    learning_rate: float | None = None
    grad_norm: float | None = None
    tokens_per_sec: float | None = None
    step_time_s: float | None = None
    gpu_vram_used_mb: int | None = None
    gpu_vram_total_mb: int | None = None
    gpu_util_pct: float | None = None
    gpu_temp_c: float | None = None
    eta_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IterationRecord":
        return cls(
            timestamp=float(data.get("timestamp", 0.0)),
            run_id=str(data.get("run_id", "")),
            stage=str(data.get("stage", "train")),
            step=int(data.get("step", 0)),
            max_steps=int(data.get("max_steps", 0)),
            epoch=float(data.get("epoch", 0.0)),
            loss=float(data["loss"]) if data.get("loss") is not None else None,
            eval_loss=float(data["eval_loss"]) if data.get("eval_loss") is not None else None,
            learning_rate=(
                float(data["learning_rate"]) if data.get("learning_rate") is not None else None
            ),
            grad_norm=float(data["grad_norm"]) if data.get("grad_norm") is not None else None,
            tokens_per_sec=(
                float(data["tokens_per_sec"]) if data.get("tokens_per_sec") is not None else None
            ),
            step_time_s=(
                float(data["step_time_s"]) if data.get("step_time_s") is not None else None
            ),
            gpu_vram_used_mb=(
                int(data["gpu_vram_used_mb"]) if data.get("gpu_vram_used_mb") is not None else None
            ),
            gpu_vram_total_mb=(
                int(data["gpu_vram_total_mb"])
                if data.get("gpu_vram_total_mb") is not None
                else None
            ),
            gpu_util_pct=(
                float(data["gpu_util_pct"]) if data.get("gpu_util_pct") is not None else None
            ),
            gpu_temp_c=float(data["gpu_temp_c"]) if data.get("gpu_temp_c") is not None else None,
            eta_seconds=(
                float(data["eta_seconds"]) if data.get("eta_seconds") is not None else None
            ),
        )


class MetricsLogWriter:
    """Append-only JSONL telemetry writer with immediate flush per iteration."""

    def __init__(self, path: str | Path, run_id: str) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def append(self, record: IterationRecord) -> None:
        if not record.run_id:
            record.run_id = self.run_id
        self._fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()

    def __enter__(self) -> "MetricsLogWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class MetricsLogReader:
    """Incremental JSONL reader resilient to file creation and rotation/truncation."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._offset = 0

    def reset(self) -> None:
        self._offset = 0

    def read_all(self) -> list[IterationRecord]:
        self._offset = 0
        return self.poll_new()

    def poll_new(self) -> list[IterationRecord]:
        if not self.path.exists():
            return []

        size = self.path.stat().st_size
        if size < self._offset:
            self._offset = 0
        if size == self._offset:
            return []

        records: list[IterationRecord] = []
        with self.path.open("r", encoding="utf-8") as fh:
            fh.seek(self._offset)
            while True:
                line = fh.readline()
                if not line:
                    break
                if not line.endswith("\n"):
                    # Incomplete line mid-write; rewind so next poll catches complete JSON
                    fh.seek(self._offset)
                    break
                self._offset = fh.tell()
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                    records.append(IterationRecord.from_dict(payload))
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
        return records
