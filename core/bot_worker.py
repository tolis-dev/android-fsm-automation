#!/usr/bin/env python3
"""
core/bot_worker.py
------------------
Composes a single Rise of Kingdoms LDPlayer bot worker from a profile JSON file
(`profiles/bot_5557.json`) and executes `FarmStateMachine`.

Key improvements:
1. Uses centralized `ProfileStore` and atomic `IPCStore` (no duplicate JSON
   loading or redundant triple-reads per cycle).
2. Injects `MockADBClient` / `MockVisionScript` only when `mock_mode=True`,
   keeping production `ADBClient` and `VisionScript` free of mock branches.
3. Synchronizes `adb_port` hot-reloads across `BotWorker`, `ADBClient`, and
   `CmdProcessLogger` so `halt` always targets the active port.
4. Persists live worker state snapshots atomically to `ipc/state/<profile>.json`
   for the dashboard and CLI, and closes `CmdProcessLogger` cleanly on exit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, Optional

# Ensure direct execution (`python core/bot_worker.py`) resolves root packages
if __name__ == "__main__" and __package__ is None:
    _root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _root not in sys.path:
        sys.path.insert(0, _root)

from modules.farm_actions import FarmActionModule
from scripts.adb_client import ADBClient
from scripts.clicking import ClickingScript
from scripts.cmd_logger import CmdProcessLogger
from scripts.mock_runtime import (
    MockADBClient,
    MockVisionScript,
    SCENARIO_PRESETS,
    build_scenario_outcomes,
)
from scripts.profile_ipc import IPCStore, ProfileStore
from scripts.vision import VisionScript
from state_machines.farm_state_machine import FarmStateMachine


class BotWorker:
    """Runs `FarmStateMachine` for one LDPlayer instance defined by a profile JSON file."""

    def __init__(
        self,
        profile_path: str,
        base_dir: str = ".",
        mock_mode: bool = False,
        spawn_new_cmd: bool = True,
        scenario: str = "happy_path",
        max_recovery_attempts: int = 1,
    ) -> None:
        self.base_dir = os.path.abspath(base_dir)
        self.profile_path = (
            profile_path
            if os.path.isabs(profile_path)
            else os.path.join(self.base_dir, profile_path)
        )
        self.profile_name = os.path.splitext(os.path.basename(self.profile_path))[0]
        self.mock_mode = mock_mode
        self.scenario = scenario

        # Shared profile & atomic IPC stores
        self.ipc = IPCStore(self.base_dir)
        self.profile: Dict[str, Any] = ProfileStore.load_profile_file(self.profile_path)
        self.ipc.clear_stop_command(self.profile_name)

        self.adb_port: str = str(self.profile.get("adb_port", "5555")).strip()

        # 1. Dedicated per-bot CMD process logger
        self.cmd_logger = CmdProcessLogger(
            bot_name=self.profile_name,
            adb_port=self.adb_port,
            logs_dir=os.path.join(self.base_dir, "logs"),
            spawn_new_cmd=spawn_new_cmd,
        )

        # 2. ADB client & Vision module (production vs isolated mock subclasses)
        icons_dir = os.path.join(self.base_dir, "assets", "icons")
        screenshots_dir = os.path.join(self.base_dir, "screenshots")
        if mock_mode:
            mock_screen = os.path.join(screenshots_dir, "mock_rok_960x540.png")
            self.adb: ADBClient = MockADBClient(
                adb_port=self.adb_port,
                mock_screen_path=mock_screen,
            )
            self.vision: VisionScript = MockVisionScript(
                icons_dir=icons_dir,
                screenshots_dir=screenshots_dir,
                simulated_outcomes=build_scenario_outcomes(self.profile, scenario),
            )
        else:
            self.adb = ADBClient(adb_port=self.adb_port)
            self.vision = VisionScript(
                icons_dir=icons_dir,
                screenshots_dir=screenshots_dir,
            )

        # 3. Strict find-then-click controller (2.0s UI settle after real tap bursts)
        self.clicking = ClickingScript(
            adb=self.adb,
            vision=self.vision,
            post_click_wait_sec=0.0 if mock_mode else 2.0,
        )

        # 4. Domain-level farm action handlers
        self.actions = FarmActionModule(
            profile=self.profile,
            adb=self.adb,
            vision=self.vision,
            clicking=self.clicking,
            profile_path=self.profile_path,
            fast_wait_mode=mock_mode,
            halt_check=self.halt_requested,
            on_port_changed=self._on_port_changed,
            max_recovery_attempts=max_recovery_attempts,
        )

        # 5. Validated domain-level state machine
        sm_json_path = os.path.join(self.base_dir, "state_machines", "farm_state_machine.json")
        self.state_machine = FarmStateMachine(
            json_config_path=sm_json_path,
            actions=self.actions,
            cmd_logger=self.cmd_logger,
        )

    def _on_port_changed(self, new_port: str) -> None:
        """Keeps worker port and logger synchronized when `adb_port` is edited in the profile."""
        self.adb_port = new_port
        self.cmd_logger.update_port(new_port)

    @property
    def halt_command_path(self) -> str:
        """Path to this worker's IPC stop command file."""
        return self.ipc.command_path(self.profile_name)

    def halt_requested(self) -> bool:
        """Returns True if an active IPC stop command targets this worker."""
        return self.ipc.is_halt_requested(self.profile_name, self.adb_port)

    def _publish_state(self, script_running: bool, state: Optional[str] = None) -> None:
        """Atomically writes this worker's current status to `ipc/state/<profile>.json`."""
        self.ipc.write_worker_state(
            profile_name=self.profile_name,
            adb_port=self.adb_port,
            serial=self.adb.serial,
            script_running=script_running,
            state=state or self.state_machine.state,
            extra={
                "dispatched_marches": self.actions.dispatched_marches,
                "target_resource": self.actions.profile.get("target_resource", "food"),
                "max_marches": self.actions.profile.get("max_marches", "3/3"),
                "mock_mode": self.mock_mode,
            },
        )

    def run_farm_state_machine(
        self,
        max_steps: int = 25,
        mark_stopped_on_exit: bool = True,
    ) -> Dict[str, Any]:
        """Runs one complete farm cycle (dispatch a march, complete cooldown, or stop)."""
        self.profile = self.actions.reload_profile_safely()
        if self.mock_mode and isinstance(self.vision, MockVisionScript):
            # Sync mock outcomes only for profile-derived keys without wiping runtime overrides
            profile_outcomes = build_scenario_outcomes(self.profile, self.scenario)
            for k, v in profile_outcomes.items():
                self.vision.simulated_outcomes.setdefault(k, v)

        self._publish_state(script_running=True)
        result = self.state_machine.run_cycle(
            max_steps=max_steps,
            halt_check=self.halt_requested,
        )
        still_running = (
            False
            if mark_stopped_on_exit
            else (result.get("final_state") != "stop" and not self.halt_requested())
        )
        self._publish_state(script_running=still_running, state=result.get("final_state"))

        result["profile_name"] = self.profile_name
        result["profile"] = dict(self.actions.profile)
        result["cmd_log_file"] = self.cmd_logger.cmd_log_path
        return result

    def run_forever(self, max_steps: int = 25, cycle_pause_sec: float = 0.25) -> None:
        """Runs farm cycles continuously until halted, terminal `stop`, or Ctrl+C."""
        pause = max(0.0, float(cycle_pause_sec))
        try:
            self._publish_state(script_running=True)
            while not self.halt_requested():
                result = self.run_farm_state_machine(
                    max_steps=max_steps, mark_stopped_on_exit=False
                )
                print(json.dumps(result, indent=2), flush=True)
                if result.get("final_state") == "stop" or self.halt_requested():
                    break
                if pause > 0:
                    time.sleep(pause)
        except KeyboardInterrupt:
            print(f"Worker '{self.profile_name}' stopped by Ctrl+C.", flush=True)
        finally:
            self._publish_state(script_running=False)
            self.close()

    def close(self) -> None:
        """Releases any spawned CMD tracker console cleanly."""
        self.cmd_logger.close()

    def __enter__(self) -> "BotWorker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Rise of Kingdoms Farm State Machine Worker")
    parser.add_argument(
        "--profile",
        required=True,
        help="Path to profile JSON (e.g. profiles/bot_5557.json)",
    )
    parser.add_argument(
        "--scenario",
        default="happy_path",
        choices=list(SCENARIO_PRESETS.keys()),
        help="Simulation scenario for offline testing with --mock",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=25,
        help="Max state transitions per farm cycle (safety limit)",
    )
    parser.add_argument(
        "--cycle-pause",
        type=float,
        default=0.25,
        help="Pause between farm cycles in seconds",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one farm cycle and exit instead of looping",
    )
    parser.add_argument("--mock", action="store_true", help="Run in offline mock mode")
    parser.add_argument(
        "--no-cmd",
        action="store_true",
        help="Do not spawn an extra Windows CMD tail window",
    )
    args = parser.parse_args()

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    with BotWorker(
        profile_path=args.profile,
        base_dir=base_dir,
        mock_mode=args.mock,
        spawn_new_cmd=not args.no_cmd,
        scenario=args.scenario,
    ) as worker:
        if args.once:
            out = worker.run_farm_state_machine(max_steps=args.max_steps)
            print(json.dumps(out, indent=2))
        else:
            worker.run_forever(max_steps=args.max_steps, cycle_pause_sec=args.cycle_pause)


if __name__ == "__main__":
    main()
