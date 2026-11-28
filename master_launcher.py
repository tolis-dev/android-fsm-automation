#!/usr/bin/env python3
"""
master_launcher.py
------------------
Coordinates multiple Rise of Kingdoms LDPlayer `BotWorker` instances from
`profiles/*.json`.

Key improvements:
1. Runs each worker in its own dedicated thread inside `run_forever()` so one
   bot sleeping in `wait_cooldown` never blocks other bots.
2. Uses centralized `ProfileStore` and `IPCStore` so `get_dashboard_status()`
   reports real worker state from `ipc/state/*.json` instead of hardcoding
   `script_running: True`.
3. Cleans up spawned `CmdProcessLogger` consoles when cycles finish or on Ctrl+C.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

from core.bot_worker import BotWorker
from scripts.adb_client import ADBClient
from scripts.mock_runtime import MockADBClient, SCENARIO_PRESETS
from scripts.profile_ipc import IPCStore, ProfileStore


class MasterLauncher:
    """Coordinates one or more LDPlayer bot workers defined in `profiles/*.json`."""

    def __init__(self, profiles_dir: str = "profiles", mock_mode: bool = False) -> None:
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        resolved_profiles_dir = (
            profiles_dir
            if os.path.isabs(profiles_dir)
            else os.path.join(self.base_dir, profiles_dir)
        )
        self.profiles_dir = resolved_profiles_dir
        self.mock_mode = mock_mode
        self.profile_store = ProfileStore(self.profiles_dir)
        self.ipc = IPCStore(self.base_dir)

    def list_profile_files(self) -> List[str]:
        """Returns sorted absolute paths of all profile JSON files."""
        return self.profile_store.list_profile_files()

    def load_all_profiles(self) -> List[Dict[str, Any]]:
        """Loads all profile JSON configurations from `profiles/`."""
        return self.profile_store.load_all_profiles()

    def get_dashboard_status(self) -> List[Dict[str, Any]]:
        """
        Collects live ADB visibility and real persisted worker state (`ipc/state/*.json`)
        for every profile configured in `profiles/`.
        """
        statuses: List[Dict[str, Any]] = []
        for item in self.load_all_profiles():
            pname = item["profile_name"]
            settings = item["settings"]
            port = str(settings.get("adb_port", "5555")).strip()
            adb: ADBClient = (
                MockADBClient(adb_port=port) if self.mock_mode else ADBClient(adb_port=port)
            )
            port_ok, port_msg = adb.check_adb_port()

            persisted = self.ipc.read_worker_state(pname) or {}
            statuses.append(
                {
                    "profile_name": pname,
                    "profile_file": f"profiles/{item['profile_file']}",
                    "script_running": bool(persisted.get("script_running", False)),
                    "current_state": persisted.get("state", "idle"),
                    "dispatched_marches": int(persisted.get("dispatched_marches", 0)),
                    "updated_at": persisted.get("updated_at"),
                    "adb_port": port,
                    "adb_serial": adb.serial,
                    "adb_port_visible": port_ok,
                    "adb_status_text": port_msg,
                    "profile_settings": settings,
                    "mock_mode": self.mock_mode,
                }
            )
        return statuses

    def run_state_machine(
        self,
        profile_name: Optional[str] = None,
        scenario: str = "happy_path",
        max_steps: int = 25,
        spawn_new_cmd: bool = False,
    ) -> List[Dict[str, Any]]:
        """Runs one cycle of `farm_state_machine` on one or all matching profiles."""
        results: List[Dict[str, Any]] = []
        for item in self.load_all_profiles():
            pname = item["profile_name"]
            if profile_name and pname != profile_name:
                continue
            with BotWorker(
                profile_path=item["profile_path"],
                base_dir=self.base_dir,
                mock_mode=self.mock_mode,
                spawn_new_cmd=spawn_new_cmd,
                scenario=scenario,
            ) as worker:
                results.append(worker.run_farm_state_machine(max_steps=max_steps))
        return results

    def run_forever(
        self,
        profile_name: Optional[str] = None,
        scenario: str = "happy_path",
        max_steps: int = 25,
        cycle_pause_sec: float = 0.25,
        spawn_new_cmd: bool = True,
    ) -> None:
        """
        Runs all selected workers concurrently (one thread per bot) so a cooldown
        wait on one profile never blocks other profiles.
        """
        selected = [
            item
            for item in self.load_all_profiles()
            if not profile_name or item["profile_name"] == profile_name
        ]
        if not selected:
            print("No matching profiles found to launch.", flush=True)
            return

        stop_event = threading.Event()
        pause = max(0.0, float(cycle_pause_sec))

        def _worker_loop(item: Dict[str, Any]) -> None:
            with BotWorker(
                profile_path=item["profile_path"],
                base_dir=self.base_dir,
                mock_mode=self.mock_mode,
                spawn_new_cmd=spawn_new_cmd,
                scenario=scenario,
            ) as worker:
                try:
                    while not stop_event.is_set() and not worker.halt_requested():
                        result = worker.run_farm_state_machine(
                            max_steps=max_steps, mark_stopped_on_exit=False
                        )
                        print(json.dumps(result, indent=2), flush=True)
                        if result.get("final_state") == "stop" or worker.halt_requested():
                            break
                        if pause > 0:
                            stop_event.wait(pause)
                finally:
                    worker._publish_state(script_running=False)

        threads: List[threading.Thread] = []
        for item in selected:
            t = threading.Thread(
                target=_worker_loop,
                args=(item,),
                name=f"worker-{item['profile_name']}",
                daemon=True,
            )
            t.start()
            threads.append(t)

        try:
            while any(t.is_alive() for t in threads):
                time.sleep(0.2)
        except KeyboardInterrupt:
            print("Master launcher stopping all workers (Ctrl+C)...", flush=True)
            stop_event.set()
            for item in selected:
                self.ipc.write_stop_command(
                    item["profile_name"], item["settings"].get("adb_port", "5555")
                )
            for t in threads:
                t.join(timeout=3.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rise of Kingdoms Multi-Instance Master Launcher")
    parser.add_argument("--profile", help="Target profile name (e.g. bot_5557)")
    parser.add_argument(
        "--scenario",
        default="happy_path",
        choices=list(SCENARIO_PRESETS.keys()),
        help="Offline mock simulation scenario",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=25,
        help="Max state transitions per farm cycle",
    )
    parser.add_argument(
        "--cycle-pause",
        type=float,
        default=0.25,
        help="Pause between farm cycles in seconds",
    )
    parser.add_argument("--once", action="store_true", help="Run one farm cycle and exit")
    parser.add_argument("--mock", action="store_true", help="Run in offline mock mode")
    parser.add_argument(
        "--no-cmd",
        action="store_true",
        help="Do not spawn extra Windows CMD tail windows",
    )
    args = parser.parse_args()

    launcher = MasterLauncher(mock_mode=args.mock)
    if args.once:
        res = launcher.run_state_machine(
            profile_name=args.profile,
            scenario=args.scenario,
            max_steps=args.max_steps,
            spawn_new_cmd=not args.no_cmd,
        )
        print(json.dumps(res, indent=2))
    else:
        launcher.run_forever(
            profile_name=args.profile,
            scenario=args.scenario,
            max_steps=args.max_steps,
            cycle_pause_sec=args.cycle_pause,
            spawn_new_cmd=not args.no_cmd,
        )


if __name__ == "__main__":
    main()
