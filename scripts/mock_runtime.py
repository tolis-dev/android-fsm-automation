#!/usr/bin/env python3
"""
scripts/mock_runtime.py
-----------------------
Isolated offline simulation implementations of `ADBClient` and `VisionScript`.

Keeping all mock screen synthesis, scenario presets, and simulated UI transitions
here keeps production `ADBClient`, `VisionScript`, and `FarmActionModule` free of
`if mock_mode:` branches and hidden test flags.
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import icon_registry
from scripts.adb_client import ADBClient, ADBCommandOutput
from scripts.vision import VisionCheckResult, VisionScript, VisionStatus

# Deterministic offline simulation scenarios for tests, CLI --mock, and dashboard.
# Convention for `max_march<N>`:
#   - 0 -> max-march icon NOT on screen -> free march slot available
#   - 1 -> max-march icon FOUND on screen -> all marches busy -> wait cooldown
SCENARIO_PRESETS: Dict[str, Dict[str, int]] = {
    "happy_path": {
        "max_march3": 0,
        "city_button": 1,
        "map_button": 1,
        "find_button": 1,
        "minus_button": 1,
        "search_button": 1,
        "gather_button": 1,
        "new_troop_button": 1,
        "march_button": 1,
    },
    "city_and_minus_level_recovery": {
        "max_march3": 0,
        "city_button": 0,
        "map_button": 1,
        "find_button": 1,
        "minus_button": 1,
        "search_button": 1,
        "gather_button": 0,
        "_recover_gather_after_minus": 1,
        "new_troop_button": 1,
        "march_button": 1,
    },
    "no_free_march_wait": {
        "max_march3": 1,
        "city_button": 1,
        "map_button": 1,
        "find_button": 1,
        "minus_button": 1,
        "search_button": 1,
        "gather_button": 1,
        "new_troop_button": 1,
        "march_button": 1,
    },
    "error_stop": {
        "max_march3": 0,
        "city_button": 0,
        "map_button": 0,
    },
}


def build_scenario_outcomes(profile: Dict[str, Any], scenario: str) -> Dict[str, int]:
    """
    Adapts a scenario preset to the profile's `max_marches` and `target_resource`
    so mock mode dynamically embeds and matches those templates via OpenCV.
    """
    base = dict(SCENARIO_PRESETS.get(scenario, SCENARIO_PRESETS["happy_path"]))
    max_m_key = icon_registry.get_max_march_key(profile.get("max_marches", "3/3"))
    if "max_march3" in base:
        base[max_m_key] = base["max_march3"]

    rss_key = icon_registry.get_rss_key(profile.get("target_resource", "food"))
    if scenario != "error_stop":
        base.setdefault(rss_key, 1)
    return base


class MockADBClient(ADBClient):
    """Offline drop-in subclass of `ADBClient` for deterministic tests and `--mock` mode."""

    def __init__(
        self,
        adb_port: str | int,
        host: str = "127.0.0.1",
        mock_screen_path: Optional[str] = None,
        online: bool = True,
    ) -> None:
        super().__init__(adb_port=adb_port, host=host)
        self.mock_screen_path = mock_screen_path
        self.online = online
        self.recorded_commands: List[List[str]] = []

    def run_adb(self, args: list[str], timeout: float = 8.0) -> ADBCommandOutput:
        """Records the command and returns a simulated successful/offline response."""
        t0 = time.perf_counter()
        self.recorded_commands.append(list(args))
        time.sleep(0.002)
        elapsed = (time.perf_counter() - t0) * 1000.0
        if not self.online:
            return ADBCommandOutput(
                -1, b"", f"[MOCK ADB {self.serial}] offline".encode("utf-8"), elapsed
            )
        msg = f"[MOCK ADB {self.serial}] {' '.join(args)}".encode("utf-8")
        return ADBCommandOutput(0, msg, b"", elapsed)

    def check_adb_port(self) -> Tuple[bool, str]:
        """Simulates ADB port visibility based on `self.online`."""
        self.port_visible = bool(self.online)
        if self.online:
            return True, f"ADB port {self.serial} is visible (mock online)"
        return False, f"ADB port {self.serial} not visible (mock offline)"

    def capture_screen_bgr(self) -> Optional[np.ndarray]:
        """Returns a 960x540 mock BGR canvas, or None when simulated offline."""
        if not self.online:
            return None
        if self.mock_screen_path and os.path.isfile(self.mock_screen_path):
            img = cv2.imread(self.mock_screen_path, cv2.IMREAD_COLOR)
            if img is not None:
                return img
        canvas = np.zeros((540, 960, 3), dtype=np.uint8)
        canvas[:] = (32, 42, 28)
        return canvas


class MockVisionScript(VisionScript):
    """
    Offline subclass of `VisionScript` that composites templates onto the mock
    960x540 frame so OpenCV `cv2.matchTemplate` genuinely locates icons in memory,
    and models interactive UI state transitions (map switch, minus-level recovery)
    without polluting production modules.
    """

    def __init__(
        self,
        icons_dir: Optional[str] = None,
        screenshots_dir: str = "screenshots",
        threshold: float = 0.85,
        simulated_outcomes: Optional[Dict[str, int]] = None,
        allow_synthetic_missing: bool = True,
    ) -> None:
        super().__init__(
            icons_dir=icons_dir,
            screenshots_dir=screenshots_dir,
            threshold=threshold,
        )
        self.simulated_outcomes: Dict[str, int] = dict(simulated_outcomes or {})
        self.allow_synthetic_missing = bool(allow_synthetic_missing)

    @staticmethod
    def _build_synthetic_bgr_template(seed_name: str) -> np.ndarray:
        """Builds a deterministic 24x24 BGR patch when a placeholder PNG is absent on disk."""
        digest = hashlib.sha256(seed_name.encode("utf-8")).digest()
        gray = np.frombuffer(digest * 18, dtype=np.uint8)[: 24 * 24].reshape((24, 24)).copy()
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _embed_template_on_screen(
        screen: np.ndarray,
        bgr_tpl: np.ndarray,
        alpha_mask: Optional[np.ndarray],
        seed_name: str,
    ) -> np.ndarray:
        """Composites `bgr_tpl` (respecting `alpha_mask`) onto a copy of `screen`."""
        canvas = screen.copy()
        sh, sw = canvas.shape[:2]
        th, tw = bgr_tpl.shape[:2]
        if th >= sh or tw >= sw:
            return canvas

        digest = hashlib.sha256(seed_name.encode("utf-8")).digest()
        max_x = max(1, sw - tw - 20)
        max_y = max(1, sh - th - 20)
        top_left_x = 10 + (int.from_bytes(digest[0:2], "big") % max_x)
        top_left_y = 10 + (int.from_bytes(digest[2:4], "big") % max_y)

        roi = canvas[top_left_y : top_left_y + th, top_left_x : top_left_x + tw]
        if canvas.ndim == 3:
            if alpha_mask is not None:
                fg = alpha_mask > 0
                roi[fg] = bgr_tpl[fg]
            else:
                roi[:] = bgr_tpl
        else:
            gray_tpl = cv2.cvtColor(bgr_tpl, cv2.COLOR_BGR2GRAY)
            if alpha_mask is not None:
                fg = alpha_mask > 0
                roi[fg] = gray_tpl[fg]
            else:
                roi[:] = gray_tpl
        return canvas

    def on_icon_clicked(self, icon_key: str, times: int = 1) -> None:
        """Simulates in-game UI state changes after a successful click in mock mode."""
        _ = times
        if icon_key == "map_button" and "city_button" in self.simulated_outcomes:
            self.simulated_outcomes["city_button"] = 1
        elif (
            icon_key == "minus_button"
            and self.simulated_outcomes.get("_recover_gather_after_minus", 0) == 1
        ):
            self.simulated_outcomes["gather_button"] = 1

    def look_for_icon(
        self,
        adb: ADBClient,
        icon_key_or_name: str,
        threshold: Optional[float] = None,
        frame: Optional[np.ndarray] = None,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> VisionCheckResult:
        """
        Resolves mock presence/absence for `icon_key_or_name`, still executing real
        OpenCV template matching when the simulated icon is present (`sim_bit == 1`).
        """
        t0 = time.perf_counter()
        thresh = self.threshold if threshold is None else float(threshold)
        resolved_filename = icon_registry.get_icon_filename(icon_key_or_name)
        icon_path = icon_registry.get_icon_path(icon_key_or_name, icons_dir=self.icons_dir)
        is_placeholder = icon_registry.is_placeholder_icon(icon_key_or_name)

        screen = (
            self.normalize_frame(frame)
            if frame is not None
            else self.take_ready_screenshot(adb, save_filename=f"latest_{adb.adb_port}.png")
        )
        if screen is None:
            return VisionCheckResult(
                status=VisionStatus.CAPTURE_ERROR,
                icon_key=icon_key_or_name,
                icon_name=resolved_filename,
                is_placeholder=is_placeholder,
                confidence=0.0,
                coords=None,
                screen_size=(0, 0),
                message=f"Failed to capture 960x540 screen for '{resolved_filename}'",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        sh, sw = screen.shape[:2]

        sim_bit: Optional[int] = None
        if icon_key_or_name in self.simulated_outcomes:
            sim_bit = int(self.simulated_outcomes[icon_key_or_name])
        elif resolved_filename in self.simulated_outcomes:
            sim_bit = int(self.simulated_outcomes[resolved_filename])

        if sim_bit == 0:
            return VisionCheckResult(
                status=VisionStatus.NOT_FOUND,
                icon_key=icon_key_or_name,
                icon_name=resolved_filename,
                is_placeholder=is_placeholder,
                confidence=0.18,
                coords=None,
                screen_size=(sw, sh),
                message=f"Icon '{icon_key_or_name}' ('{resolved_filename}') not found on mock screen (conf=0.18)",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        loaded = self._load_template(icon_path)
        if loaded is None:
            if sim_bit == 1 and self.allow_synthetic_missing:
                bgr_tpl = self._build_synthetic_bgr_template(resolved_filename)
                alpha_mask = None
            else:
                return VisionCheckResult(
                    status=VisionStatus.TEMPLATE_MISSING,
                    icon_key=icon_key_or_name,
                    icon_name=resolved_filename,
                    is_placeholder=is_placeholder,
                    confidence=0.0,
                    coords=None,
                    screen_size=(sw, sh),
                    message=f"Icon file '{resolved_filename}' missing in {self.icons_dir}",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
        else:
            bgr_tpl, alpha_mask = loaded

        if sim_bit == 1:
            screen = self._embed_template_on_screen(
                screen, bgr_tpl, alpha_mask, resolved_filename
            )

        return self._match_template(
            screen=screen,
            bgr_tpl=bgr_tpl,
            alpha_mask=alpha_mask,
            icon_key_or_name=icon_key_or_name,
            resolved_filename=resolved_filename,
            is_placeholder=is_placeholder,
            thresh=thresh,
            t0=t0,
            roi=roi,
        )
