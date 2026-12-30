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
    """Build SSR fallback passage markers (WaveSurfer replaces on mount) and dBFS profile SVG."""
    if not result:
        return "", ""
    peaks = result.get("timeline_peaks") or []
    duration = float(result.get("duration") or 0.0)
    if not peaks or duration <= 0.0:
        return "", ""

    # 1) Non-SVG semantic SSR fallback markers (replaced by WaveSurfer on mount)
    marker_parts: list[str] = [
        '<div data-ssr-passage-markers="true" class="flex flex-wrap gap-1 text-xs text-base-content/70">'
    ]
    for gap in result.get("silence_gaps") or []:
        if len(gap) != 2:
            continue
        s, e = float(gap[0]), float(gap[1])
        tip = html.escape(
            f"Discarded silence: {_fmt_clock(s)}–{_fmt_clock(e)} ({e - s:.1f} s)"
        )
        marker_parts.append(
            f'<span class="badge badge-xs badge-ghost" data-silence-gap="true" title="{tip}">'
            f"Silence {_fmt_clock(s)}–{_fmt_clock(e)}</span>"
        )
    for p in result.get("planned_passages") or []:
        idx = int(p.get("index") or 0)
        a0 = float(p.get("active_start") or 0.0)
        a1 = float(p.get("active_end") or 0.0)
        is_ready = idx in ready_indices
        status = "ready" if is_ready else "pending"
        badge_cls = "badge-success" if is_ready else "badge-warning"
        tip = html.escape(
            f"Passage #{idx} ({'ready' if is_ready else 'extracting'}): "
            f"{_fmt_clock(a0)}–{_fmt_clock(a1)} ({a1 - a0:.1f} s)"
        )
        marker_parts.append(
            f'<span class="badge badge-xs {badge_cls}" data-passage-status="{status}" '
            f'data-passage-index="{idx}" title="{tip}">#{idx} {_fmt_clock(a0)}–{_fmt_clock(a1)}</span>'
        )
    marker_parts.append("</div>")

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

    return "".join(marker_parts), "".join(level_parts)
