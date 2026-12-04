"""Unicode 8-dot Braille sub-pixel chart renderer and segmented meter bars."""

from __future__ import annotations

import locale
import os
import sys
from typing import Any

# Standard Unicode Braille dot layout per 2x4 cell:
#   col 0    col 1
# row 0: 0x01   0x08
# row 1: 0x02   0x10
# row 2: 0x04   0x20
# row 3: 0x40   0x80
_BRAILLE_BITS: tuple[tuple[int, int], ...] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)

_DEFAULT_PALETTE: tuple[str, ...] = (
    "#ff5f87",
    "#ffd700",
    "#00ff87",
    "#00d7ff",
    "#5fafd7",
)


def detect_ascii_mode() -> bool:
    """Return True when terminal/SSH/tmux is likely to mangle Unicode Braille into '_'."""
    forced = os.environ.get("CYBERLLM_ASCII", "").strip().lower()
    if forced in ("1", "true", "yes", "on"):
        return True
    if forced in ("0", "false", "no", "off"):
        return False
    # RunPod ssh.runpod.io proxy + container tmux routinely turns non-ASCII UTF-8 into '_'
    if os.environ.get("RUNPOD_POD_ID"):
        return True
    enc = (getattr(sys.stdout, "encoding", None) or locale.getpreferredencoding(False) or "").lower()
    if "utf" not in enc:
        return True
    return False


def _resample(series: list[float], target_len: int) -> list[float]:
    if not series:
        return []
    if len(series) == 1:
        return [series[0]] * target_len
    out: list[float] = []
    n = len(series)
    for i in range(target_len):
        pos = (i / max(1, target_len - 1)) * (n - 1)
        lo = int(pos)
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        out.append(series[lo] * (1.0 - frac) + series[hi] * frac)
    return out


def _resample_optional(series: list[float | None], target_len: int) -> list[float | None]:
    if not series:
        return []
    n = len(series)
    out: list[float | None] = [None] * target_len
    for idx, val in enumerate(series):
        if val is None:
            continue
        x = int(round((idx / max(1, n - 1)) * (target_len - 1))) if n > 1 else target_len // 2
        out[max(0, min(target_len - 1, x))] = val
    return out


def _compute_bounds(
    series: list[float],
    second_series: list[float | None] | None,
    y_min: float | None,
    y_max: float | None,
) -> tuple[float, float]:
    vals = list(series)
    if second_series:
        vals.extend(v for v in second_series if v is not None)
    if not vals:
        return (0.0 if y_min is None else y_min), (1.0 if y_max is None else y_max)

    lo = min(vals) if y_min is None else y_min
    hi = max(vals) if y_max is None else y_max
    if abs(hi - lo) < 1e-12:
        pad = max(0.5, abs(lo) * 0.1)
        if y_min is None:
            lo -= pad
        if y_max is None:
            hi += pad
        if abs(hi - lo) < 1e-12:
            hi = lo + 1.0
    elif y_min is None and y_max is None:
        span = hi - lo
        lo -= span * 0.04
        hi += span * 0.04
    return lo, hi


def _value_to_py(val: float, lo: float, hi: float, px_h: int) -> int:
    norm = (val - lo) / max(1e-12, hi - lo)
    norm = max(0.0, min(1.0, norm))
    return max(0, min(px_h - 1, int(round((1.0 - norm) * (px_h - 1)))))


def render_braille_series(
    series: list[float],
    width: int,
    height: int,
    y_min: float | None = None,
    y_max: float | None = None,
    fill: bool = True,
    second_series: list[float | None] | None = None,
) -> tuple[list[str], float, float]:
    """Render a numeric series onto a Unicode Braille grid of (width x height) characters."""
    w = max(4, int(width))
    h = max(2, int(height))
    if not series:
        lo = 0.0 if y_min is None else y_min
        hi = 1.0 if y_max is None else y_max
        return [chr(0x2800) * w for _ in range(h)], lo, hi

    px_w = w * 2
    px_h = h * 4
    lo, hi = _compute_bounds(series, second_series, y_min, y_max)

    grid = [[0] * w for _ in range(h)]

    def _plot(px: int, py: int) -> None:
        if 0 <= px < px_w and 0 <= py < px_h:
            cx = px // 2
            cy = py // 4
            grid[cy][cx] |= _BRAILLE_BITS[py % 4][px % 2]

    sampled = _resample(series, px_w)
    prev_py: int | None = None
    for px, val in enumerate(sampled):
        py = _value_to_py(val, lo, hi, px_h)
        if prev_py is not None:
            step = 1 if py >= prev_py else -1
            for y_mid in range(prev_py, py + step, step):
                _plot(px, y_mid)
        else:
            _plot(px, py)
        if fill:
            for y_fill in range(py, px_h):
                _plot(px, y_fill)
        prev_py = py

    if second_series:
        sec_pts = _resample_optional(second_series, px_w)
        last_sec: tuple[int, int] | None = None
        for px, sval in enumerate(sec_pts):
            if sval is None:
                continue
            py = _value_to_py(sval, lo, hi, px_h)
            if last_sec is not None:
                lx, ly = last_sec
                dx = max(1, px - lx)
                for ix in range(lx, px + 1):
                    t = (ix - lx) / dx
                    iy = int(round(ly + (py - ly) * t))
                    _plot(ix, iy)
            else:
                _plot(px, py)
            last_sec = (px, py)

    rows = ["".join(chr(0x2800 + mask) for mask in row_masks) for row_masks in grid]
    return rows, lo, hi


def _format_num(val: float, unit: str = "") -> str:
    abs_v = abs(val)
    if abs_v == 0:
        s = "0"
    elif abs_v < 1e-3:
        s = f"{val:.1e}"
    elif abs_v < 10:
        s = f"{val:.3f}".rstrip("0").rstrip(".")
    elif abs_v < 1000:
        s = f"{val:.1f}".rstrip("0").rstrip(".")
    else:
        s = f"{val:.0f}"
    return f"{s}{unit}"


def render_ascii_series(
    series: list[float],
    width: int,
    height: int,
    y_min: float | None = None,
    y_max: float | None = None,
    fill: bool = True,
    second_series: list[float | None] | None = None,
) -> tuple[list[str], float, float]:
    """Render a crisp 100% pure-ASCII time-series plot (zero '_' corruption on SSH/tmux)."""
    w = max(4, int(width))
    h = max(2, int(height))
    if not series:
        lo = 0.0 if y_min is None else y_min
        hi = 1.0 if y_max is None else y_max
        return [" " * w for _ in range(h)], lo, hi

    lo, hi = _compute_bounds(series, second_series, y_min, y_max)
    grid = [[" "] * w for _ in range(h)]
    sampled = _resample(series, w)

    for x, val in enumerate(sampled):
        y = _value_to_py(val, lo, hi, h)
        grid[y][x] = "#" if fill else "*"
        if fill:
            for yf in range(y + 1, h):
                grid[yf][x] = ":"

    if second_series:
        sec_pts = _resample_optional(second_series, w)
        for x, sval in enumerate(sec_pts):
            if sval is None:
                continue
            y = _value_to_py(sval, lo, hi, h)
            grid[y][x] = "+"

    return ["".join(r) for r in grid], lo, hi


def render_meter_bar(pct: float, width: int = 16, ascii_mode: bool = False) -> str:
    """Render a horizontal percentage meter bar (Unicode or clean pure-ASCII)."""
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    empty = max(0, width - filled)
    if ascii_mode:
        return "[" + ("#" * filled) + ("-" * empty) + "]"
    return ("━" * filled) + ("░" * empty)


def render_colored_braille_rich(
    title: str,
    series: list[float],
    width: int,
    height: int,
    unit: str = "",
    palette: tuple[str, ...] = _DEFAULT_PALETTE,
    y_min: float | None = None,
    y_max: float | None = None,
    fill: bool = True,
    second_series: list[float | None] | None = None,
    second_label: str = "",
    footer_meta: str = "",
    ascii_mode: bool = False,
) -> Any:
    """Render a high-contrast btop-style Braille or pure-ASCII graph as a Rich Text renderable."""
    from rich.text import Text  # type: ignore

    axis_w = 8
    plot_w = max(8, width - axis_w - 2)
    plot_h = max(3, height - (2 if footer_meta else 1))

    if ascii_mode:
        rows, lo, hi = render_ascii_series(
            series=series,
            width=plot_w,
            height=plot_h,
            y_min=y_min,
            y_max=y_max,
            fill=fill,
            second_series=second_series,
        )
    else:
        rows, lo, hi = render_braille_series(
            series=series,
            width=plot_w,
            height=plot_h,
            y_min=y_min,
            y_max=y_max,
            fill=fill,
            second_series=second_series,
        )

    sep = "|" if ascii_mode else "│"
    out = Text()
    out.append(f" {title}", style="bold #00d7ff")
    if series:
        cur = _format_num(series[-1], unit)
        s_min = _format_num(min(series), unit)
        s_max = _format_num(max(series), unit)
        out.append(f"  cur:{cur}", style="bold #ffffff")
        out.append(f"  min:{s_min} max:{s_max}", style="#c6c6c6")
    else:
        out.append("  waiting for data...", style="italic #9e9e9e")

    if second_series and second_label:
        sec_vals = [v for v in second_series if v is not None]
        if sec_vals:
            out.append(
                f"  {sep} {second_label}:{_format_num(sec_vals[-1], unit)}",
                style="bold #ffd700",
            )
    out.append("\n")

    mid = (lo + hi) * 0.5
    mid_row = plot_h // 2
    pal_len = max(1, len(palette))

    for r_idx, row_str in enumerate(rows):
        if r_idx == 0:
            tick = _format_num(hi, unit)
        elif r_idx == mid_row:
            tick = _format_num(mid, unit)
        elif r_idx == plot_h - 1:
            tick = _format_num(lo, unit)
        else:
            tick = ""

        color_idx = min(pal_len - 1, int((r_idx / max(1, plot_h - 1)) * (pal_len - 1)))
        color = palette[color_idx]

        out.append(f"{tick:>{axis_w}} {sep}", style="#9e9e9e")
        out.append(row_str, style=f"bold {color}")
        if r_idx < plot_h - 1 or footer_meta:
            out.append("\n")

    if footer_meta:
        out.append(f" {footer_meta}", style="#c6c6c6")

    return out
