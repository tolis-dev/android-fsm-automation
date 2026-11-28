#!/usr/bin/env python3
"""
scripts/clicking.py
-------------------
Strict "find then click" touch-interaction module for 960x540 Rise of Kingdoms bots.

Key features:
1. Uses `interval_sec` (default 0.08s) *between* repeated taps in a burst (e.g. 5x '-'),
   and applies `post_click_wait_sec` (e.g. 2.0s in real mode) ONCE after the burst
   finishes, instead of sleeping 2s between every single tap.
2. Verifies each ADB tap result (`ADBCommandOutput.ok`) so a disconnected emulator
   mid-tap never falsely reports `clicked=True`.
3. Returns a typed `ClickResult` dataclass (with `.to_dict()`) that also preserves
   `vision_status` so callers can distinguish capture/template failures from absent icons.
4. Optional `frame` parameter allows reusing a freshly captured screenshot when
   checking and clicking an icon in the same step.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from scripts.adb_client import ADBClient
from scripts.vision import VisionCheckResult, VisionScript, VisionStatus


@dataclass
class ClickResult:
    """Structured outcome of a strict find-then-click operation."""

    icon_key: str
    icon_name: str
    is_placeholder: bool
    vision_status: VisionStatus
    vision_found: bool
    clicked: bool
    clicked_coords: Optional[Tuple[int, int]]
    times_clicked: int
    confidence: float
    message: str

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the click result into a plain dictionary."""
        data = asdict(self)
        data["vision_status"] = self.vision_status.value
        return data


class ClickingScript:
    """
    Executes single and repeated ADB taps strictly after locating the target icon
    via `VisionScript`. Never uses static fallback coordinates.
    """

    def __init__(
        self,
        adb: ADBClient,
        vision: VisionScript,
        jitter_px: int = 2,
        post_click_wait_sec: float = 0.0,
    ) -> None:
        self.adb = adb
        self.vision = vision
        self.jitter_px = max(0, int(jitter_px))
        self.post_click_wait_sec = max(0.0, float(post_click_wait_sec))

    def _jitter(self, x: int, y: int) -> Tuple[int, int]:
        """Applies small random humanization jitter clamped to 960x540 bounds."""
        if self.jitter_px <= 0:
            return int(x), int(y)
        dx = random.randint(-self.jitter_px, self.jitter_px)
        dy = random.randint(-self.jitter_px, self.jitter_px)
        return max(0, min(959, int(x) + dx)), max(0, min(539, int(y) + dy))

    def _tap_matched_coordinates(
        self,
        x: int,
        y: int,
        times: int = 1,
        interval_sec: float = 0.08,
    ) -> Tuple[Tuple[int, int], int, bool, str]:
        """
        Dispatches `times` ADB taps at verified coordinates with `interval_sec` between taps.
        Returns `(last_xy, successful_taps, all_ok, error_detail)`.
        """
        last_xy = (int(x), int(y))
        tap_count = max(1, int(times))
        sent = 0
        for i in range(tap_count):
            tx, ty = self._jitter(x, y)
            out = self.adb.run_adb(["shell", "input", "tap", str(tx), str(ty)])
            if out is not None and hasattr(out, "ok") and not out.ok:
                stderr_txt = (
                    out.stderr.decode("utf-8", errors="replace").strip()
                    if isinstance(getattr(out, "stderr", None), (bytes, bytearray))
                    else str(getattr(out, "stderr", ""))
                )
                return last_xy, sent, False, stderr_txt or f"ADB exited with code {out.returncode}"
            sent += 1
            last_xy = (tx, ty)
            if i + 1 < tap_count and interval_sec > 0:
                time.sleep(interval_sec)
        return last_xy, sent, True, ""

    def click_verified_match(
        self,
        check: VisionCheckResult,
        times: int = 1,
        interval_sec: float = 0.08,
    ) -> ClickResult:
        """
        Taps the coordinates from an already-completed `VisionCheckResult` if and only if
        `check.found` is True. Applies `interval_sec` between repeated taps and
        `post_click_wait_sec` once after the tap burst completes.
        """
        if check.found and check.coords is not None:
            clicked_xy, times_clicked, tap_ok, err_detail = self._tap_matched_coordinates(
                check.coords[0],
                check.coords[1],
                times=times,
                interval_sec=interval_sec,
            )
            if not tap_ok:
                msg = (
                    f"ADB tap failed for '{check.icon_key}' ('{check.icon_name}') "
                    f"after {times_clicked}/{max(1, int(times))} taps: {err_detail}"
                )
                return ClickResult(
                    icon_key=check.icon_key,
                    icon_name=check.icon_name,
                    is_placeholder=check.is_placeholder,
                    vision_status=VisionStatus.CAPTURE_ERROR,
                    vision_found=True,
                    clicked=False,
                    clicked_coords=clicked_xy if times_clicked > 0 else None,
                    times_clicked=times_clicked,
                    confidence=check.confidence,
                    message=msg,
                )

            if self.post_click_wait_sec > 0:
                time.sleep(self.post_click_wait_sec)
            # Notify mock vision runtimes (if attached) without coupling production code
            notify_hook = getattr(self.vision, "on_icon_clicked", None)
            if callable(notify_hook):
                notify_hook(check.icon_key, times_clicked)

            msg = (
                f"Found and clicked '{check.icon_key}' ('{check.icon_name}') "
                f"{times_clicked}x at {clicked_xy} (conf={check.confidence:.2f}, "
                f"vision_found=True, placeholder={check.is_placeholder})"
            )
            return ClickResult(
                icon_key=check.icon_key,
                icon_name=check.icon_name,
                is_placeholder=check.is_placeholder,
                vision_status=check.status,
                vision_found=True,
                clicked=True,
                clicked_coords=clicked_xy,
                times_clicked=times_clicked,
                confidence=check.confidence,
                message=msg,
            )

        msg = (
            f"Did not click '{check.icon_key}' ('{check.icon_name}'): {check.message} "
            f"(vision_found=False, status={check.status.value}, placeholder={check.is_placeholder})"
        )
        return ClickResult(
            icon_key=check.icon_key,
            icon_name=check.icon_name,
            is_placeholder=check.is_placeholder,
            vision_status=check.status,
            vision_found=False,
            clicked=False,
            clicked_coords=None,
            times_clicked=0,
            confidence=check.confidence,
            message=msg,
        )

    def find_and_click_icon(
        self,
        icon_key_or_name: str,
        times: int = 1,
        interval_sec: float = 0.08,
        threshold: Optional[float] = None,
        frame: Optional[np.ndarray] = None,
    ) -> ClickResult:
        """
        Strict "Find Then Click":
        1. Locates `icon_key_or_name` via `VisionScript.look_for_icon()`.
        2. Taps the matched coordinates ONLY if `check.found` is True.
        """
        check = self.vision.look_for_icon(
            self.adb,
            icon_key_or_name=icon_key_or_name,
            threshold=threshold,
            frame=frame,
        )
        return self.click_verified_match(check, times=times, interval_sec=interval_sec)
