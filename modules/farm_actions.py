#!/usr/bin/env python3
"""
modules/farm_actions.py
-----------------------
Domain-level action handlers for Rise of Kingdoms resource farming.

Key rules:
1. Every handler returns a typed `StepOutcome` instead of mutating hidden flags.
2. Enforces strict "find then click" on every screen interaction via `ClickingScript`.
3. Distinguishes `VisionStatus.CAPTURE_ERROR` / `TEMPLATE_MISSING` from
   `VisionStatus.NOT_FOUND` so an offline emulator or missing PNG never
   masquerades as "free march available".
4. `handle_search_node()` targets the lowest resource tier by clicking
   `minus_button` 5 times (never clicking `plus_button`) and ignores node
   ownership (`no_owner` is removed from the loop).
5. Enforces bounded retry budgets (`max_map_switch_retries`, `max_recovery_attempts`).
"""

from __future__ import annotations

import random
import time
from typing import Any, Callable, Dict, List, Optional

import icon_registry
from scripts.adb_client import ADBClient
from scripts.clicking import ClickResult, ClickingScript
from scripts.profile_ipc import ProfileStore
from scripts.vision import VisionCheckResult, VisionScript, VisionStatus
from state_machines.farm_state_machine import StepOutcome


class FarmActionModule:
    """Implements the domain-state handlers for `FarmStateMachine`."""

    def __init__(
        self,
        profile: Dict[str, Any],
        adb: ADBClient,
        vision: VisionScript,
        clicking: ClickingScript,
        profile_path: Optional[str] = None,
        fast_wait_mode: bool = False,
        halt_check: Optional[Callable[[], bool]] = None,
        on_port_changed: Optional[Callable[[str], None]] = None,
        max_map_switch_retries: int = 3,
        max_recovery_attempts: int = 1,
    ) -> None:
        self.profile: Dict[str, Any] = dict(profile)
        self.profile_path = profile_path
        self.adb = adb
        self.vision = vision
        self.clicking = clicking
        self.fast_wait_mode = fast_wait_mode
        self.halt_check = halt_check
        self.on_port_changed = on_port_changed

        # Bounded retry budgets
        self.max_map_switch_retries = max(1, int(max_map_switch_retries))
        self.max_recovery_attempts = max(0, int(max_recovery_attempts))

        # Runtime state
        self.dispatched_marches: int = 0
        self.current_search_level: int = 1
        self._map_switch_attempts: int = 0
        self._consecutive_errors: int = 0
        self._pending_gather_match: Optional[VisionCheckResult] = None

    def _configured_minus_clicks(self) -> int:
        """Reads optional `minus_clicks` from profile (defaults to 5 for lowest tier)."""
        try:
            return max(1, int(self.profile.get("minus_clicks", 5)))
        except (TypeError, ValueError):
            return 5

    def reload_profile_safely(self) -> Dict[str, Any]:
        """Reloads profile JSON from disk and propagates any `adb_port` update."""
        if self.profile_path:
            self.profile = ProfileStore.load_profile_file(self.profile_path)

        new_port = str(self.profile.get("adb_port", self.adb.adb_port)).strip()
        if new_port and new_port != self.adb.adb_port:
            self.adb.update_port(new_port)
            if callable(self.on_port_changed):
                self.on_port_changed(new_port)

        return self.profile

    def _click_icon(
        self,
        icon_key: str,
        clicks_log: List[Dict[str, Any]],
        times: int = 1,
        verified_match: Optional[VisionCheckResult] = None,
    ) -> ClickResult:
        """Performs strict find-then-click and records the result in `clicks_log`."""
        res = (
            self.clicking.click_verified_match(verified_match, times=times)
            if verified_match is not None
            else self.clicking.find_and_click_icon(icon_key, times=times)
        )
        clicks_log.append(res.to_dict())
        return res

    # =========================================================================
    # DOMAIN STATE HANDLERS
    # =========================================================================

    def handle_check_profile(self) -> StepOutcome:
        """
        Domain State: `check_profile`
        Reloads profile settings (`adb_port`, `target_resource`, `max_marches`)
        and verifies that ADB can communicate with the emulator.
        """
        self.reload_profile_safely()
        port = str(self.profile.get("adb_port", "5555"))
        rss = str(self.profile.get("target_resource", "food"))
        raw_max_m = self.profile.get("max_marches", "3/3")
        max_m_count = icon_registry.parse_max_marches_count(raw_max_m, default=3)
        max_m_key = icon_registry.get_max_march_key(raw_max_m)
        max_m_file = icon_registry.get_icon_filename(max_m_key)

        adb_ok, adb_msg = self.adb.check_adb_port()
        if not adb_ok:
            return StepOutcome(
                trigger="error",
                ok=False,
                recoverable=False,
                error_reason=f"ADB connection failed: {adb_msg}",
                message=f"Profile loaded (adb_port={port}, rss='{rss}'), but ADB check failed: {adb_msg}",
                details={"adb_port": port, "adb_online": False},
            )

        return StepOutcome(
            trigger="ready",
            ok=True,
            message=(
                f"Profile verified: adb_port={port} ({adb_msg}), target_resource='{rss}', "
                f"max_marches='{raw_max_m}' (capacity={max_m_count}, icon='{max_m_key}' -> '{max_m_file}')"
            ),
            details={
                "adb_port": port,
                "adb_online": True,
                "target_resource": rss,
                "max_marches": raw_max_m,
                "max_march_key": max_m_key,
            },
        )

    def handle_check_march_capacity(self) -> StepOutcome:
        """
        Domain State: `check_march_capacity`
        Reloads profile settings so mid-loop edits take effect between marches,
        then checks whether the profile's max-march icon (e.g. `max_march3`) is visible.
        - Capture/template error -> `error` (never misread as a free march).
        - Icon FOUND -> `marches_full` -> `wait_cooldown`.
        - Icon NOT_FOUND -> `march_free` -> `ensure_world_map`.
        """
        self.reload_profile_safely()
        raw_max_m = self.profile.get("max_marches", "3/3")
        max_march_key = icon_registry.get_max_march_key(raw_max_m)
        check = self.vision.look_for_icon(self.adb, max_march_key)

        if check.is_error:
            return StepOutcome(
                trigger="error",
                ok=False,
                recoverable=False,
                error_reason=f"March capacity check failed ({check.status.value}): {check.message}",
                message=f"March capacity check error for '{max_march_key}': {check.message}",
                details={"vision_status": check.status.value, "icon_key": max_march_key},
            )

        if check.found:
            return StepOutcome(
                trigger="marches_full",
                ok=True,
                message=(
                    f"Max march icon '{max_march_key}' FOUND ({check.message}) -> "
                    "all march slots full, entering cooldown."
                ),
                details={"icon_key": max_march_key, "marches_full": True},
            )

        return StepOutcome(
            trigger="march_free",
            ok=True,
            message=(
                f"Max march icon '{max_march_key}' not found ({check.message}) -> "
                "free march slot available."
            ),
            details={"icon_key": max_march_key, "marches_full": False},
        )

    def handle_ensure_world_map(self) -> StepOutcome:
        """
        Domain State: `ensure_world_map`
        Captures a single 960x540 frame and checks `city_button` (on World Map)
        and `map_button` (inside City). Clicks `map_button` with a bounded retry
        cap if inside City.
        """
        clicks: List[Dict[str, Any]] = []
        frame = self.vision.take_ready_screenshot(
            self.adb, save_filename=f"latest_{self.adb.adb_port}.png"
        )
        if frame is None:
            return StepOutcome(
                trigger="error",
                ok=False,
                recoverable=False,
                error_reason="Failed to capture 960x540 screenshot in ensure_world_map.",
                message="Screenshot capture failed while verifying World Map view.",
            )

        city_check = self.vision.look_for_icon(self.adb, "city_button", frame=frame)
        if city_check.is_error:
            return StepOutcome(
                trigger="error",
                ok=False,
                recoverable=False,
                error_reason=f"city_button check error ({city_check.status.value}): {city_check.message}",
                message=city_check.message,
            )

        if city_check.found:
            self._map_switch_attempts = 0
            return StepOutcome(
                trigger="on_world_map",
                ok=True,
                message=f"On World Map: {city_check.message}",
                details={"view": "world_map"},
            )

        # Reuse the exact same frame to check `map_button`
        map_check = self.vision.look_for_icon(self.adb, "map_button", frame=frame)
        if map_check.is_error:
            return StepOutcome(
                trigger="error",
                ok=False,
                recoverable=False,
                error_reason=f"map_button check error ({map_check.status.value}): {map_check.message}",
                message=map_check.message,
            )

        if map_check.found:
            if self._map_switch_attempts >= self.max_map_switch_retries:
                return StepOutcome(
                    trigger="error",
                    ok=False,
                    recoverable=True,
                    error_reason=(
                        f"Exceeded max map switch attempts ({self.max_map_switch_retries}) "
                        "without seeing city_button."
                    ),
                    message="Failed to reach World Map after repeated map_button taps.",
                )

            self._map_switch_attempts += 1
            click_res = self._click_icon("map_button", clicks, verified_match=map_check)
            if not click_res.clicked:
                return StepOutcome(
                    trigger="error",
                    ok=False,
                    recoverable=True,
                    error_reason=f"Failed to click map_button: {click_res.message}",
                    message=click_res.message,
                    clicks=clicks,
                )

            return StepOutcome(
                trigger="retry_map_check",
                ok=True,
                message=(
                    f"Inside City view -> clicked map_button "
                    f"(attempt {self._map_switch_attempts}/{self.max_map_switch_retries}); "
                    "re-verifying World Map."
                ),
                clicks=clicks,
                details={"map_switch_attempt": self._map_switch_attempts},
            )

        city_f = icon_registry.get_icon_filename("city_button")
        map_f = icon_registry.get_icon_filename("map_button")
        return StepOutcome(
            trigger="error",
            ok=False,
            recoverable=False,
            error_reason=f"Neither '{city_f}' nor '{map_f}' was detected on the 960x540 screen.",
            message=f"Unknown screen state: neither '{city_f}' nor '{map_f}' found.",
        )

    def handle_search_node(self) -> StepOutcome:
        """
        Domain State: `search_node`
        1. Finds and clicks `find_button`.
        2. Finds and clicks the profile's target resource icon (e.g. `rss_food`).
        3. Finds and clicks `minus_button` 5 times (`minus_clicks`) to select the
           lowest resource tier (never clicks `plus_button`).
        4. Finds and clicks `search_button`.
        5. Verifies `gather_button` appeared (node ownership is ignored) and
           passes the matched coordinates to `dispatch_march`.
        """
        clicks: List[Dict[str, Any]] = []
        self._pending_gather_match = None

        rss = str(self.profile.get("target_resource", "food"))
        rss_key = icon_registry.get_rss_key(rss)
        minus_clicks = self._configured_minus_clicks()

        # Step 1: Open Find panel
        res = self._click_icon("find_button", clicks, times=1)
        if not res.clicked:
            return StepOutcome(
                trigger="error",
                ok=False,
                recoverable=res.vision_status == VisionStatus.NOT_FOUND,
                error_reason=f"Could not click 'find_button': {res.message}",
                message=res.message,
                clicks=clicks,
            )

        # Step 2: Select target resource (e.g. rss_food)
        res = self._click_icon(rss_key, clicks, times=1)
        if not res.clicked:
            return StepOutcome(
                trigger="error",
                ok=False,
                recoverable=res.vision_status == VisionStatus.NOT_FOUND,
                error_reason=f"Could not click resource '{rss_key}': {res.message}",
                message=res.message,
                clicks=clicks,
            )

        # Step 3: Select lowest resource tier by clicking '-' 5 times
        self.current_search_level = 1
        res = self._click_icon("minus_button", clicks, times=minus_clicks)
        if not res.clicked:
            return StepOutcome(
                trigger="error",
                ok=False,
                recoverable=res.vision_status == VisionStatus.NOT_FOUND,
                error_reason=f"Could not click 'minus_button': {res.message}",
                message=res.message,
                clicks=clicks,
            )

        # Step 4: Execute search at lowest tier
        search_res = self._click_icon("search_button", clicks, times=1)
        if not search_res.clicked:
            return StepOutcome(
                trigger="error",
                ok=False,
                recoverable=search_res.vision_status == VisionStatus.NOT_FOUND,
                error_reason=f"Could not click 'search_button': {search_res.message}",
                message=search_res.message,
                clicks=clicks,
            )

        # Step 5: Verify gather_button appeared (owner check intentionally omitted)
        gather_check = self.vision.look_for_icon(self.adb, "gather_button")
        if gather_check.is_error:
            return StepOutcome(
                trigger="error",
                ok=False,
                recoverable=False,
                error_reason=f"gather_button check error ({gather_check.status.value}): {gather_check.message}",
                message=gather_check.message,
                clicks=clicks,
            )

        if gather_check.found:
            self._pending_gather_match = gather_check
            return StepOutcome(
                trigger="node_found",
                ok=True,
                message=(
                    f"Found lowest-tier '{rss}' node (level {self.current_search_level}, "
                    f"{gather_check.message})."
                ),
                clicks=clicks,
                details={
                    "target_resource": rss,
                    "rss_key": rss_key,
                    "search_level": self.current_search_level,
                },
            )

        return StepOutcome(
            trigger="error",
            ok=False,
            recoverable=True,
            error_reason=f"No gatherable '{rss}' node found at lowest tier (level {self.current_search_level}).",
            message=f"gather_button not found after searching lowest tier (level {self.current_search_level}) for '{rss}'.",
            clicks=clicks,
        )

    def handle_dispatch_march(self) -> StepOutcome:
        """
        Domain State: `dispatch_march`
        Executes `gather_button` -> `new_troop_button` -> `march_button` using
        strict find-then-click, reusing the verified `gather_button` match from
        `search_node` when available.
        """
        clicks: List[Dict[str, Any]] = []
        pending_gather = self._pending_gather_match
        self._pending_gather_match = None

        steps = [
            ("gather_button", pending_gather),
            ("new_troop_button", None),
            ("march_button", None),
        ]
        for icon_key, pre_match in steps:
            res = self._click_icon(icon_key, clicks, times=1, verified_match=pre_match)
            if not res.clicked:
                return StepOutcome(
                    trigger="error",
                    ok=False,
                    recoverable=res.vision_status == VisionStatus.NOT_FOUND,
                    error_reason=f"Dispatch failed at '{icon_key}': {res.message}",
                    message=res.message,
                    clicks=clicks,
                )

        self.dispatched_marches += 1
        self._consecutive_errors = 0
        max_m_count = icon_registry.parse_max_marches_count(
            self.profile.get("max_marches", "3/3")
        )
        rss = str(self.profile.get("target_resource", "food"))
        return StepOutcome(
            trigger="dispatched",
            ok=True,
            message=(
                f"Dispatched '{rss}' gathering march {self.dispatched_marches}/{max_m_count} "
                f"(level {self.current_search_level})."
            ),
            clicks=clicks,
            details={
                "dispatched_marches": self.dispatched_marches,
                "max_marches_count": max_m_count,
                "target_resource": rss,
            },
        )

    def handle_wait_cooldown(self) -> StepOutcome:
        """
        Domain State: `wait_cooldown`
        Sleeps for `15 + uniform(-10, +10)` minutes (5 to 25 minutes) in
        interruptible 0.5-second increments so IPC `halt` stops immediately.
        """
        offset_min = round(random.uniform(-10.0, 10.0), 2)
        total_min = round(15.0 + offset_min, 2)

        if self.fast_wait_mode:
            time.sleep(0.01)
            self.dispatched_marches = 0
            return StepOutcome(
                trigger="wait_done",
                ok=True,
                message=(
                    f"Cooldown 15min + random({offset_min:+.2f}min) = {total_min:.2f} min "
                    "(simulated in fast_wait_mode)."
                ),
                details={"wait_minutes": total_min, "simulated": True},
            )

        target_seconds = max(60.0, total_min * 60.0)
        elapsed = 0.0
        while elapsed < target_seconds:
            if callable(self.halt_check) and self.halt_check():
                return StepOutcome(
                    trigger="halted",
                    ok=True,
                    message=f"Cooldown interrupted after {elapsed:.1f}s due to halt signal.",
                    details={"elapsed_sec": round(elapsed, 1)},
                )
            step_sleep = min(0.5, target_seconds - elapsed)
            time.sleep(step_sleep)
            elapsed += step_sleep

        self.dispatched_marches = 0
        return StepOutcome(
            trigger="wait_done",
            ok=True,
            message=f"Cooldown complete after {total_min:.2f} minutes; re-checking profile.",
            details={"wait_minutes": total_min, "simulated": False},
        )

    def handle_error_recovery(
        self,
        error_reason: Optional[str],
        recoverable: bool = True,
    ) -> StepOutcome:
        """
        Domain State: `error_recovery`
        Logs the failure reason. Retries via `check_profile` up to
        `max_recovery_attempts` for recoverable transient UI errors; halts in
        `stop` on fatal errors or once retries are exhausted.
        """
        reason = error_reason or "Unknown unrecoverable error."
        self._consecutive_errors += 1

        if recoverable and self._consecutive_errors <= self.max_recovery_attempts:
            if not self.fast_wait_mode:
                time.sleep(1.5)
            return StepOutcome(
                trigger="recover",
                ok=False,
                error_reason=reason,
                message=(
                    f"Transient error logged: {reason} "
                    f"(recovery attempt {self._consecutive_errors}/{self.max_recovery_attempts} -> check_profile)."
                ),
                details={"recovery_attempt": self._consecutive_errors},
            )

        return StepOutcome(
            trigger="fatal",
            ok=False,
            recoverable=False,
            error_reason=reason,
            message=f"ERROR LOGGED: {reason} Stopping bot worker.",
            details={"consecutive_errors": self._consecutive_errors},
        )
