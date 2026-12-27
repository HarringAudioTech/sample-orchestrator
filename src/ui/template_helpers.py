"""Shared Jinja2 helpers for static cache-busting and server-rendered SVGs."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any

STATIC_ROOT = Path("src/static")


def asset_version(rel_path: str) -> str:
    """Return integer mtime for a static asset so browser caches never serve stale JS/CSS."""
    path = STATIC_ROOT / rel_path
    try:
        return str(int(path.stat().st_mtime))
    except OSError:
        return "0"


def _fmt_clock(sec: float) -> str:
    minutes = int(sec // 60)
    seconds = sec % 60
    return f"{minutes}:{seconds:04.1f}"


def build_passage_timeline_svg(
    result: dict[str, Any] | None, ready_indices: set[int]
) -> tuple[str, str]:
    """Build server-rendered SVG inner markup for the passage map and dBFS profile."""
    if not result:
        return "", ""
    peaks = result.get("timeline_peaks") or []
    duration = float(result.get("duration") or 0.0)
    if not peaks or duration <= 0.0:
        return "", ""

    def x(t: float) -> float:
        return max(0.0, min(1200.0, (t / duration) * 1200.0))

    # 1) Main waveform + kept/pending/silence ribbon & shaded spans
    parts: list[str] = []
    for gap in result.get("silence_gaps") or []:
        if len(gap) != 2:
            continue
        s, e = float(gap[0]), float(gap[1])
        x0 = x(s)
        w = max(1.0, x(e) - x0)
        tip = html.escape(
            f"Discarded silence: {_fmt_clock(s)}–{_fmt_clock(e)} ({e - s:.1f} s)"
        )
        # High-contrast top ribbon marker (visible even on 30+ min timelines)
        parts.append(
            f'<rect x="{x0:.1f}" y="2" width="{w:.1f}" height="6" fill="#e11d48" />'
        )
        parts.append(
            f'<rect x="{x0:.1f}" y="10" width="{w:.1f}" height="122" '
            f'fill="#64748b" fill-opacity="0.24" data-silence-gap="true">'
            f"<title>{tip}</title></rect>"
        )

    for p in result.get("planned_passages") or []:
        idx = int(p.get("index") or 0)
        a0 = float(p.get("active_start") or 0.0)
        a1 = float(p.get("active_end") or 0.0)
        rms_db = float(p.get("rms_db") or 0.0)
        is_ready = idx in ready_indices
        x0 = x(a0)
        w = max(2.0, x(a1) - x0)
        status = "ready" if is_ready else "pending"
        color = "#047857" if is_ready else "#d97706"
        ribbon_color = "#059669" if is_ready else "#d97706"
        dash = "" if is_ready else ' stroke-dasharray="4 2"'
        cursor = "cursor: pointer" if is_ready else "cursor: default"
        tip = html.escape(
            f"Passage #{idx} ({'ready' if is_ready else 'extracting'}): "
            f"{_fmt_clock(a0)}–{_fmt_clock(a1)} ({a1 - a0:.1f} s, {rms_db:.1f} dBFS)"
        )
        parts.append(
            f'<rect x="{x0:.1f}" y="2" width="{w:.1f}" height="6" fill="{ribbon_color}" />'
        )
        parts.append(
            f'<rect x="{x0:.1f}" y="10" width="{w:.1f}" height="122" '
            f'fill="{color}" fill-opacity="0.18" stroke="{color}" stroke-width="1.5"{dash} '
            f'data-passage-status="{status}" data-passage-index="{idx}" style="{cursor}">'
            f"<title>{tip}</title></rect>"
        )
        if w >= 26.0:
            lbl_color = "#065f46" if is_ready else "#92400e"
            parts.append(
                f'<text x="{x0 + 4:.1f}" y="24" fill="{lbl_color}" '
                f'font-size="11" font-weight="600" pointer-events="none">#{idx}</text>'
            )

    max_peak = max((float(v) for v in peaks), default=0.0)
    scale = max(max_peak, 1e-4)
    mid_y = 72.0
    amp = 52.0
    n_peaks = len(peaks)
    path_cmds = []
    for i, raw_v in enumerate(peaks):
        v = float(raw_v)
        px = ((i + 0.5) / n_peaks) * 1200.0
        dy = (v / scale) * amp
        path_cmds.append(f"M{px:.1f},{mid_y - dy:.1f}V{mid_y + dy:.1f}")
    parts.append(
        f'<line x1="0" x2="1200" y1="{mid_y}" y2="{mid_y}" '
        f'stroke="#cbd5e1" stroke-width="1" pointer-events="none" />'
    )
    parts.append(
        f'<path d="{" ".join(path_cmds)}" stroke="#0369a1" stroke-width="1.0" '
        f'fill="none" pointer-events="none" />'
    )
    for i in range(5):
        t = duration * i / 4.0
        tx = 1192.0 if i == 4 else max(6.0, i * 300.0)
        anchor = "end" if i == 4 else ("start" if i == 0 else "middle")
        parts.append(
            f'<text x="{tx:.1f}" y="152" text-anchor="{anchor}" '
            f'fill="currentColor" opacity="0.75" font-size="12" pointer-events="none">'
            f"{html.escape(_fmt_clock(t))}</text>"
        )

    # 2) Loudness profile (dBFS) with floor and hysteresis threshold lines
    level_parts: list[str] = []

    def db_to_y(db: float) -> float:
        clamped = max(-96.0, min(0.0, float(db)))
        return 8.0 + ((0.0 - clamped) / 96.0) * 70.0

    for ref_db in (-24.0, -48.0, -72.0):
        ry = db_to_y(ref_db)
        level_parts.append(
            f'<line x1="0" x2="1200" y1="{ry:.1f}" y2="{ry:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1" />'
        )

    levels = result.get("timeline_rms_db") or []
    if levels:
        denom = max(len(levels) - 1, 1)
        pts = " ".join(
            f"{(i / denom) * 1200.0:.1f},{db_to_y(float(db)):.1f}"
            for i, db in enumerate(levels)
        )
        level_parts.append(
            f'<polyline points="{pts}" stroke="#0369a1" stroke-width="1.25" '
            f'fill="none" pointer-events="none" />'
        )

    def add_threshold(
        db_val: Any, color: str, label: str, attr: str, offset_y: float
    ) -> None:
        if db_val is None:
            return
        db_f = float(db_val)
        if not math.isfinite(db_f):
            return
        ty = db_to_y(db_f)
        ly = max(12.0, min(82.0, ty + offset_y))
        level_parts.append(
            f'<line x1="0" x2="1200" y1="{ty:.1f}" y2="{ty:.1f}" '
            f'stroke="{color}" stroke-width="1.5" stroke-dasharray="5 3" '
            f'{attr}="{db_f}" />'
        )
        level_parts.append(
            f'<text x="1194" y="{ly:.1f}" text-anchor="end" fill="{color}" '
            f'font-size="10" font-weight="600" pointer-events="none">'
            f"{html.escape(label)}</text>"
        )

    floor_db = result.get("noise_floor_db")
    enter_db = result.get("threshold_enter_db")
    exit_db = result.get("threshold_exit_db")
    if floor_db is not None:
        add_threshold(
            floor_db,
            "#64748b",
            f"Floor {float(floor_db):.1f} dB",
            "data-floor-db",
            11.0,
        )
    if enter_db is not None:
        add_threshold(
            enter_db,
            "#d97706",
            f"Enter {float(enter_db):.1f} dB",
            "data-enter-db",
            -3.0,
        )
    if exit_db is not None:
        add_threshold(
            exit_db, "#047857", f"Exit {float(exit_db):.1f} dB", "data-exit-db", -3.0
        )

    return "".join(parts), "".join(level_parts)
