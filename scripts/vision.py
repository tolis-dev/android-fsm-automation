#!/usr/bin/env python3
"""
scripts/vision.py
-----------------
Production computer-vision module for 960x540 Rise of Kingdoms instances.

Key features:
1. Explicit `VisionStatus` enum distinguishes `FOUND`, `NOT_FOUND`,
   `CAPTURE_ERROR`, `TEMPLATE_MISSING`, and `TEMPLATE_OVERSIZED` so callers
   never confuse a failed screenshot or missing PNG with "icon not on screen".
2. Color (BGR) + alpha-aware template caching (keyed by path + file mtime):
   - Opaque templates match in BGR color via `TM_CCOEFF_NORMED` (avoiding
     grayscale false positives on small UI icons).
   - RGBA templates with transparency (e.g. `max_march3.png`, `find_button.png`)
     use their alpha channel (`alpha > 127`) as an OpenCV mask so transparent
     background pixels never degrade match confidence.
3. Optional `frame` reuse and optional `roi=(x, y, w, h)` cropping.
4. Mock simulation logic is isolated in `scripts/mock_runtime.py`.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

from scripts.env_setup import configure_runtime_threads

configure_runtime_threads()

import cv2
import numpy as np

import icon_registry
from scripts.adb_client import ADBClient


class VisionStatus(str, Enum):
    """Explicit outcome category for an OpenCV icon lookup."""

    FOUND = "found"
    NOT_FOUND = "not_found"
    CAPTURE_ERROR = "capture_error"
    TEMPLATE_MISSING = "template_missing"
    TEMPLATE_OVERSIZED = "template_oversized"


@dataclass
class VisionCheckResult:
    """
    Structured output of an OpenCV template match against `assets/icons/<icon>`.
    `status == VisionStatus.FOUND` guarantees `coords` is a valid `(x, y)` tuple.
    """

    status: VisionStatus
    icon_key: str
    icon_name: str
    is_placeholder: bool
    confidence: float
    coords: Optional[Tuple[int, int]]
    screen_size: Tuple[int, int]
    message: str
    elapsed_ms: float

    @property
    def found(self) -> bool:
        """Returns True iff the icon template matched above threshold."""
        return self.status == VisionStatus.FOUND and self.coords is not None

    @property
    def is_error(self) -> bool:
        """Returns True when the check failed due to capture or template error rather than absence."""
        return self.status in (
            VisionStatus.CAPTURE_ERROR,
            VisionStatus.TEMPLATE_MISSING,
            VisionStatus.TEMPLATE_OVERSIZED,
        )

    @property
    def result_bit(self) -> int:
        """Backwards-compatible binary indicator: 1 if found, 0 otherwise."""
        return 1 if self.found else 0

    def to_dict(self) -> dict:
        """Converts the vision check result into a JSON-serializable dictionary."""
        data = asdict(self)
        data["status"] = self.status.value
        data["result_bit"] = self.result_bit
        data["found"] = self.found
        return data


class VisionScript:
    """
    Captures 960x540 screenshots and performs OpenCV template matching using
    icon filenames resolved from `icon_registry.py`. Never uses static fallback
    coordinates.
    """

    EXPECTED_WIDTH = 960
    EXPECTED_HEIGHT = 540

    def __init__(
        self,
        icons_dir: Optional[str] = None,
        screenshots_dir: str = "screenshots",
        threshold: float = 0.85,
    ) -> None:
        self.icons_dir = os.path.abspath(icons_dir or icon_registry.ICONS_DIR)
        self.screenshots_dir = os.path.abspath(screenshots_dir)
        self.threshold = float(threshold)
        # Cache of path -> (mtime, bgr_template, optional_1ch_alpha_mask)
        self._template_cache: Dict[str, Tuple[float, np.ndarray, Optional[np.ndarray]]] = {}
        os.makedirs(self.icons_dir, exist_ok=True)
        os.makedirs(self.screenshots_dir, exist_ok=True)

    def normalize_frame(self, frame: np.ndarray) -> np.ndarray:
        """Resizes a BGR image to the canonical 960x540 working resolution if needed."""
        h, w = frame.shape[:2]
        if (w, h) != (self.EXPECTED_WIDTH, self.EXPECTED_HEIGHT):
            return cv2.resize(
                frame,
                (self.EXPECTED_WIDTH, self.EXPECTED_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
        return frame

    def take_ready_screenshot(
        self,
        adb: ADBClient,
        save_filename: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Captures the target bot's screen via `adb`, normalizes it to 960x540,
        and optionally saves it under `screenshots/`.
        """
        frame = adb.capture_screen_bgr()
        if frame is None:
            return None

        frame = self.normalize_frame(frame)
        if save_filename:
            out_path = (
                save_filename
                if os.path.isabs(save_filename)
                else os.path.join(self.screenshots_dir, save_filename)
            )
            cv2.imwrite(out_path, frame)
        return frame

    def _load_template(
        self, icon_path: str
    ) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
        """
        Loads and caches a template from disk as `(bgr_template, alpha_mask)`,
        invalidating automatically when the file's mtime changes.
        `alpha_mask` is a 1-channel uint8 binary mask (0/255) iff the PNG has
        transparent pixels (`alpha < 255`); otherwise None.
        """
        if not os.path.isfile(icon_path):
            self._template_cache.pop(icon_path, None)
            return None
        try:
            mtime = os.path.getmtime(icon_path)
        except OSError:
            return None

        cached = self._template_cache.get(icon_path)
        if cached is not None and cached[0] == mtime:
            return cached[1], cached[2]

        raw = cv2.imread(icon_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None

        mask: Optional[np.ndarray] = None
        if raw.ndim == 2:
            bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        elif raw.shape[2] == 4:
            bgr = raw[:, :, :3].copy()
            alpha = raw[:, :, 3]
            if (alpha < 255).any() and (alpha > 127).any():
                mask = (alpha > 127).astype(np.uint8) * 255
        else:
            bgr = raw[:, :, :3].copy()

        self._template_cache[icon_path] = (mtime, bgr, mask)
        return bgr, mask

    @staticmethod
    def _sanitize_score(val: float) -> float:
        """Clamps OpenCV correlation output to `[0.0, 1.0]`, replacing NaN/Inf with 0.0."""
        if not np.isfinite(val):
            return 0.0
        return max(0.0, min(1.0, float(val)))

    def _match_template(
        self,
        screen: np.ndarray,
        bgr_tpl: np.ndarray,
        alpha_mask: Optional[np.ndarray],
        icon_key_or_name: str,
        resolved_filename: str,
        is_placeholder: bool,
        thresh: float,
        t0: float,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> VisionCheckResult:
        """
        Runs BGR (or grayscale if `screen` is 2D) OpenCV template matching, using
        the alpha mask when the template has transparent background pixels.
        """
        full_h, full_w = screen.shape[:2]
        offset_x, offset_y = 0, 0
        search_img = screen

        if roi is not None:
            rx, ry, rw, rh = roi
            x0 = max(0, min(full_w, int(rx)))
            y0 = max(0, min(full_h, int(ry)))
            x1 = max(x0, min(full_w, x0 + max(0, int(rw))))
            y1 = max(y0, min(full_h, y0 + max(0, int(rh))))
            search_img = screen[y0:y1, x0:x1]
            offset_x, offset_y = x0, y0

        sh, sw = search_img.shape[:2]
        th, tw = bgr_tpl.shape[:2]
        if th > sh or tw > sw:
            return VisionCheckResult(
                status=VisionStatus.TEMPLATE_OVERSIZED,
                icon_key=icon_key_or_name,
                icon_name=resolved_filename,
                is_placeholder=is_placeholder,
                confidence=0.0,
                coords=None,
                screen_size=(full_w, full_h),
                message=f"Template '{resolved_filename}' ({tw}x{th}) exceeds search area ({sw}x{sh})",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        is_gray_screen = search_img.ndim == 2
        if is_gray_screen:
            tpl_use = cv2.cvtColor(bgr_tpl, cv2.COLOR_BGR2GRAY)
            mask_use = alpha_mask
        else:
            tpl_use = bgr_tpl
            mask_use = (
                cv2.merge([alpha_mask, alpha_mask, alpha_mask])
                if alpha_mask is not None
                else None
            )

        if mask_use is not None:
            # 1. Masked normalized cross-correlation (ignores transparent pixels cleanly)
            res_cc = cv2.matchTemplate(search_img, tpl_use, cv2.TM_CCOEFF_NORMED, mask=mask_use)
            res_cc = np.nan_to_num(res_cc, nan=0.0, posinf=0.0, neginf=0.0)
            _, cc_val, _, cc_loc = cv2.minMaxLoc(res_cc)
            cc_score = self._sanitize_score(cc_val)

            # 2. Unmasked BGR correlation fallback
            res_un = cv2.matchTemplate(search_img, tpl_use, cv2.TM_CCOEFF_NORMED)
            res_un = np.nan_to_num(res_un, nan=0.0, posinf=0.0, neginf=0.0)
            _, un_val, _, un_loc = cv2.minMaxLoc(res_un)
            un_score = self._sanitize_score(un_val)

            best_score, best_loc = (
                (cc_score, cc_loc) if cc_score >= un_score else (un_score, un_loc)
            )

            # 3. For semi-uniform transparent cutouts (e.g. find_button.png), masked
            #    SQDIFF_NORMED catches exact color agreement when CCOEFF agrees on location.
            if best_score < thresh and cc_score >= 0.60:
                res_sq = cv2.matchTemplate(
                    search_img, tpl_use, cv2.TM_SQDIFF_NORMED, mask=mask_use
                )
                res_sq = np.nan_to_num(res_sq, nan=1.0, posinf=1.0, neginf=1.0)
                sq_min, _, sq_loc, _ = cv2.minMaxLoc(res_sq)
                sq_score = self._sanitize_score(1.0 - float(sq_min))
                if (
                    abs(sq_loc[0] - cc_loc[0]) <= 2
                    and abs(sq_loc[1] - cc_loc[1]) <= 2
                    and sq_score > best_score
                ):
                    best_score, best_loc = sq_score, sq_loc
        else:
            res = cv2.matchTemplate(search_img, tpl_use, cv2.TM_CCOEFF_NORMED)
            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
            _, max_val, _, best_loc = cv2.minMaxLoc(res)
            best_score = self._sanitize_score(max_val)

        conf = round(best_score, 4)

        if conf >= thresh:
            coords = (
                int(offset_x + best_loc[0] + tw // 2),
                int(offset_y + best_loc[1] + th // 2),
            )
            return VisionCheckResult(
                status=VisionStatus.FOUND,
                icon_key=icon_key_or_name,
                icon_name=resolved_filename,
                is_placeholder=is_placeholder,
                confidence=conf,
                coords=coords,
                screen_size=(full_w, full_h),
                message=f"Matched '{icon_key_or_name}' ('{resolved_filename}') at {coords} (conf={conf:.2f})",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        return VisionCheckResult(
            status=VisionStatus.NOT_FOUND,
            icon_key=icon_key_or_name,
            icon_name=resolved_filename,
            is_placeholder=is_placeholder,
            confidence=conf,
            coords=None,
            screen_size=(full_w, full_h),
            message=f"Icon '{icon_key_or_name}' ('{resolved_filename}') not found ({conf:.2f} < {thresh:.2f})",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def look_for_icon(
        self,
        adb: ADBClient,
        icon_key_or_name: str,
        threshold: Optional[float] = None,
        frame: Optional[np.ndarray] = None,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> VisionCheckResult:
        """
        Resolves `icon_key_or_name` via `icon_registry.py`, uses `frame` (or captures
        a fresh 960x540 screenshot when `frame` is None), and runs OpenCV template matching.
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
        loaded = self._load_template(icon_path)
        if loaded is None:
            reason = (
                f"Icon file '{resolved_filename}' missing in {self.icons_dir}"
                if not os.path.isfile(icon_path)
                else f"Could not decode '{resolved_filename}'"
            )
            return VisionCheckResult(
                status=VisionStatus.TEMPLATE_MISSING,
                icon_key=icon_key_or_name,
                icon_name=resolved_filename,
                is_placeholder=is_placeholder,
                confidence=0.0,
                coords=None,
                screen_size=(sw, sh),
                message=reason,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        bgr_tpl, alpha_mask = loaded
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
