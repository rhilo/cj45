"""Reusable mouse-clickable widgets and btop telemetry components for CyberLLM TUI."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Button, Static

from cyberllm.hardware.gpu import SystemSnapshot
from cyberllm.hardware.scaling import UpscalePreset
from cyberllm.tui.braille_graph import render_colored_braille_rich, render_meter_bar
from cyberllm.tui.state import STAGE_LABELS, STAGE_ORDER


class StageClicked(Message):
    """Posted when the user clicks a pipeline stepper card."""

    def __init__(self, stage_id: str) -> None:
        super().__init__()
        self.stage_id = stage_id


class ChartClicked(Message):
    """Posted when the user clicks a Braille chart panel."""

    def __init__(self, chart_id: str) -> None:
        super().__init__()
        self.chart_id = chart_id


class PresetApplyRequested(Message):
    """Posted when the user clicks Apply on a hardware upscale preset card."""

    def __init__(self, preset: UpscalePreset) -> None:
        super().__init__()
        self.preset = preset


class GpuTelemetryBar(Static):
    """Persistent btop-inspired top bar for NVIDIA driver, VRAM, utilization, and host stats."""

    def update_telemetry(
        self,
        sys_snap: SystemSnapshot,
        active_stage: str | None,
        model_name: str,
        ascii_mode: bool = False,
    ) -> None:
        gpu = sys_snap.primary_gpu
        sep = "|" if ascii_mode else "│"
        deg = "C" if ascii_mode else "°C"
        line = Text()
        line.append(" CYBERLLM ", style="bold bright_white on blue")
        line.append(f" {model_name} ", style="bold bright_magenta")

        if gpu is not None and gpu.available:
            bf16_badge = (
                ("BF16 OK" if ascii_mode else "BF16 ✓")
                if gpu.bf16_supported
                else "NO-BF16"
            )
            bf16_style = "bold bright_green" if gpu.bf16_supported else "bold bright_red"
            line.append(f"{sep} {gpu.name} ", style="bold bright_white")
            line.append(f"(drv {gpu.driver_version}, sm_{gpu.compute_cap.replace('.', '')} ", style="white")
            line.append(bf16_badge, style=bf16_style)
            line.append(") ", style="white")

            vram_bar = render_meter_bar(gpu.vram_pct, width=12, ascii_mode=ascii_mode)
            vram_color = "bright_red" if gpu.vram_pct > 90 else ("bright_yellow" if gpu.vram_pct > 75 else "bright_green")
            line.append(f"{sep} VRAM ", style="white")
            line.append(vram_bar, style=f"bold {vram_color}")
            line.append(f" {gpu.vram_used_gb:.1f}/{gpu.vram_total_gb:.0f}GB ({gpu.vram_pct:.0f}%) ", style="bold bright_white")

            util_color = "bright_green" if gpu.gpu_util_pct >= 50 else "bright_cyan"
            line.append(f"{sep} GPU ", style="white")
            line.append(f"{gpu.gpu_util_pct:.0f}% ", style=f"bold {util_color}")
            line.append(f"{gpu.power_w:.0f}W {gpu.temp_c:.0f}{deg} ", style="bright_white")
        else:
            line.append(f"{sep} GPU: None / CPU Preview ", style="bold bright_yellow")

        line.append(
            f"{sep} RAM {sys_snap.ram_used_gb:.0f}/{sys_snap.ram_total_gb:.0f}GB "
            f"{sep} DiskFree {sys_snap.disk_free_gb:.0f}GB ",
            style="white",
        )
        if active_stage:
            dot = "*" if ascii_mode else "●"
            line.append(f"{sep} {dot} {STAGE_LABELS.get(active_stage, active_stage).upper()} ", style="bold bright_cyan")
        else:
            dot = "-" if ascii_mode else "○"
            line.append(f"{sep} {dot} IDLE ", style="white")

        self.update(line)


class StageCard(Static):
    """Single clickable stage card inside PipelineStepper."""

    def __init__(self, stage_id: str, index: int) -> None:
        super().__init__(id=f"stage-card-{stage_id}", classes="stage-card")
        self.stage_id = stage_id
        self.index = index
        self.set_status("idle")

    def set_status(self, status: str, ascii_mode: bool = False) -> None:
        icon_map = (
            {"idle": "-", "running": "*", "done": "OK", "error": "ERR"}
            if ascii_mode
            else {"idle": "○", "running": "●", "done": "✓", "error": "✗"}
        )
        icon = icon_map.get(status, "-" if ascii_mode else "○")
        label = STAGE_LABELS.get(self.stage_id, self.stage_id)
        self.remove_class("stage-done", "stage-running", "stage-error")
        if status == "done":
            self.add_class("stage-done")
        elif status == "running":
            self.add_class("stage-running")
        elif status == "error":
            self.add_class("stage-error")
        self.update(f"{self.index}. {label}\n[{icon}] {status.upper()}" if ascii_mode else f"{self.index}. {label}\n{icon} {status.upper()}")

    def on_click(self) -> None:
        self.post_message(StageClicked(self.stage_id))


class PipelineStepper(Horizontal):
    """Clickable 5-stage pipeline progress bar."""

    def compose(self) -> ComposeResult:
        for idx, stage_id in enumerate(STAGE_ORDER, start=1):
            yield StageCard(stage_id, idx)

    def refresh_statuses(self, status_map: dict[str, str], ascii_mode: bool = False) -> None:
        for stage_id in STAGE_ORDER:
            card = self.query_one(f"#stage-card-{stage_id}", StageCard)
            card.set_status(status_map.get(stage_id, "idle"), ascii_mode=ascii_mode)


class BrailleChartWidget(Static):
    """Clickable btop-style Braille time-series panel."""

    def __init__(
        self,
        chart_id: str,
        title: str,
        unit: str = "",
        palette: tuple[str, ...] = ("#fb7185", "#fbbf24", "#34d399", "#38bdf8"),
        y_min: float | None = None,
        y_max: float | None = None,
        fill: bool = True,
        second_label: str = "",
        show_ema: bool = False,
        clip_outliers: bool = False,
    ) -> None:
        super().__init__(id=chart_id, classes="chart-card")
        self.chart_id = chart_id
        self.title = title
        self.unit = unit
        self.palette = palette
        self.y_min = y_min
        self.y_max = y_max
        self.fill = fill
        self.second_label = second_label
        self.show_ema = show_ema
        self.clip_outliers = clip_outliers
        self._series: list[float] = []
        self._second_series: list[float | None] | None = None
        self._footer_meta = ""
        self.ascii_mode = False

    def set_data(
        self,
        series: list[float],
        second_series: list[float | None] | None = None,
        footer_meta: str = "",
        title: str | None = None,
        unit: str | None = None,
        y_min: float | None = None,
        y_max: float | None = None,
        ascii_mode: bool | None = None,
        show_ema: bool | None = None,
        clip_outliers: bool | None = None,
    ) -> None:
        self._series = list(series)
        self._second_series = list(second_series) if second_series is not None else None
        self._footer_meta = footer_meta
        if title is not None:
            self.title = title
        if unit is not None:
            self.unit = unit
        if y_min is not None or y_max is not None:
            self.y_min = y_min
            self.y_max = y_max
        if ascii_mode is not None:
            self.ascii_mode = ascii_mode
        if show_ema is not None:
            self.show_ema = show_ema
        if clip_outliers is not None:
            self.clip_outliers = clip_outliers
        self.redraw()

    def redraw(self) -> None:
        w = max(30, self.size.width - 2) if self.size.width else 48
        h = max(6, self.size.height - 2) if self.size.height else 10
        rendered = render_colored_braille_rich(
            title=self.title,
            series=self._series,
            width=w,
            height=h,
            unit=self.unit,
            palette=self.palette,
            y_min=self.y_min,
            y_max=self.y_max,
            fill=self.fill,
            second_series=self._second_series,
            second_label=self.second_label,
            footer_meta=self._footer_meta,
            ascii_mode=self.ascii_mode,
            show_ema=self.show_ema,
            clip_outliers=self.clip_outliers,
        )
        self.update(rendered)

    def on_resize(self) -> None:
        self.redraw()

    def on_click(self) -> None:
        self.post_message(ChartClicked(self.chart_id))


class PresetCard(Vertical):
    """Clickable GPU auto-upscale preset card."""

    def __init__(self, preset: UpscalePreset) -> None:
        fit_cls = {
            "FITS": "preset-fits",
            "TIGHT": "preset-tight",
            "OOM": "preset-oom",
        }.get(preset.fit_status, "")
        super().__init__(
            id=f"preset-card-{preset.preset_id}",
            classes=f"preset-card {fit_cls}".strip(),
        )
        self.preset = preset

    def compose(self) -> ComposeResult:
        p = self.preset
        badge_color = {
            "FITS": "#00ff87",
            "TIGHT": "#ffd700",
            "OOM": "#ff5f87",
            "CPU": "#00d7ff",
        }.get(p.fit_status, "#c6c6c6")

        header = Text()
        header.append(f"{p.label}\n", style="bold #ffffff")
        header.append(f"{p.model_name}", style="bold #af87ff")
        header.append(f"  [{p.fit_status} ~{p.estimated_vram_gb:.1f} GB]", style=f"bold {badge_color}")
        yield Static(header)
        yield Static(
            f"Data: {p.target_per_domain:,}/domain ({p.target_per_domain * 2:,} total) | "
            f"Ctx: {p.max_seq_length} | LoRA r={p.lora_r}\n"
            f"Batch: {p.per_device_train_batch_size} x {p.gradient_accumulation_steps} "
            f"(eff={p.per_device_train_batch_size * p.gradient_accumulation_steps}) | "
            f"LR: {p.learning_rate:.1e} | Warmup: {p.warmup_steps}\n"
            f"{p.rationale}",
        )
        yield Button(
            f"Apply {p.model_name.split('/')[-1]}",
            id=f"apply-preset-{p.preset_id}",
            classes="accent" if p.fit_status == "FITS" else "",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == f"apply-preset-{self.preset.preset_id}":
            event.stop()
            self.post_message(PresetApplyRequested(self.preset))
