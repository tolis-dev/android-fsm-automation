#!/usr/bin/env python3
"""
scripts/profile_ipc.py
----------------------
Centralized profile loading and atomic file-based IPC storage shared by
`BotWorker`, `MasterLauncher`, `bot_cli.py`, and `dashboard/server.py`.

Eliminates duplicated JSON loading logic and ensures IPC command/state files
are written atomically (`NamedTemporaryFile` + `os.replace`) so concurrent
readers never observe half-written JSON.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

DEFAULT_PROFILE: Dict[str, Any] = {
    "adb_port": "5555",
    "target_resource": "food",
    "max_marches": "3/3",
}


def atomic_write_json(target_path: str, payload: Dict[str, Any]) -> None:
    """
    Writes `payload` as UTF-8 JSON to a temporary file in the same directory
    and atomically replaces `target_path` via `os.replace()`.
    """
    target_abs = os.path.abspath(target_path)
    parent_dir = os.path.dirname(target_abs)
    os.makedirs(parent_dir, exist_ok=True)

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent_dir,
            prefix=".tmp_",
            suffix=".json",
            delete=False,
        ) as tmp_file:
            json.dump(payload, tmp_file, indent=2)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
            tmp_path = tmp_file.name
        os.replace(tmp_path, target_abs)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


class ProfileStore:
    """Loads, lists, and resolves bot profiles from `profiles/*.json`."""

    def __init__(self, profiles_dir: str) -> None:
        self.profiles_dir = os.path.abspath(profiles_dir)

    @staticmethod
    def load_profile_file(profile_path: str) -> Dict[str, Any]:
        """Reads a profile JSON file and merges it onto `DEFAULT_PROFILE` safely."""
        merged = dict(DEFAULT_PROFILE)
        if not profile_path or not os.path.isfile(profile_path):
            return merged
        try:
            with open(profile_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                merged.update(loaded)
        except (OSError, json.JSONDecodeError):
            pass
        return merged

    def list_profile_files(self) -> List[str]:
        """Returns sorted absolute paths to all `.json` profile files."""
        if not os.path.isdir(self.profiles_dir):
            return []
        return sorted(
            os.path.join(self.profiles_dir, fname)
            for fname in os.listdir(self.profiles_dir)
            if fname.endswith(".json") and os.path.isfile(os.path.join(self.profiles_dir, fname))
        )

    def load_all_profiles(self) -> List[Dict[str, Any]]:
        """Loads metadata and settings for every profile in `profiles_dir`."""
        profiles: List[Dict[str, Any]] = []
        for path in self.list_profile_files():
            name = os.path.splitext(os.path.basename(path))[0]
            profiles.append(
                {
                    "profile_name": name,
                    "profile_file": os.path.basename(path),
                    "profile_path": path,
                    "settings": self.load_profile_file(path),
                }
            )
        return profiles

    def resolve_profile_name_by_port(self, adb_port: str | int) -> str:
        """
        Finds the profile name whose `adb_port` matches `adb_port`.
        Falls back to `bot_<adb_port>` when no file matches.
        """
        port_str = str(adb_port).strip()
        for item in self.load_all_profiles():
            if str(item["settings"].get("adb_port", "")).strip() == port_str:
                return item["profile_name"]
        return f"bot_{port_str}"


class IPCStore:
    """Manages atomic IPC stop commands and worker state snapshots under `ipc/`."""

    def __init__(self, base_dir: str) -> None:
        self.base_dir = os.path.abspath(base_dir)
        self.commands_dir = os.path.join(self.base_dir, "ipc", "commands")
        self.state_dir = os.path.join(self.base_dir, "ipc", "state")

    def command_path(self, profile_name: str) -> str:
        """Returns the path to the IPC command file for `profile_name`."""
        return os.path.join(self.commands_dir, f"{profile_name}.json")

    def state_path(self, profile_name: str) -> str:
        """Returns the path to the IPC state snapshot file for `profile_name`."""
        return os.path.join(self.state_dir, f"{profile_name}.json")

    def write_stop_command(self, profile_name: str, adb_port: str | int) -> str:
        """Atomically writes a stop command for `profile_name` and returns its path."""
        path = self.command_path(profile_name)
        payload = {
            "command": "stop",
            "adb_port": str(adb_port).strip(),
            "halted_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(path, payload)
        return path

    def clear_stop_command(self, profile_name: str) -> None:
        """Removes any stale stop command file when starting a fresh worker."""
        try:
            os.remove(self.command_path(profile_name))
        except OSError:
            pass

    def is_halt_requested(self, profile_name: str, adb_port: str | int) -> bool:
        """Returns True if an active stop command targets `profile_name` and `adb_port`."""
        port_str = str(adb_port).strip()
        try:
            with open(self.command_path(profile_name), "r", encoding="utf-8") as f:
                cmd = json.load(f)
            return (
                isinstance(cmd, dict)
                and cmd.get("command") == "stop"
                and str(cmd.get("adb_port", port_str)).strip() == port_str
            )
        except (OSError, json.JSONDecodeError):
            return False

    def write_worker_state(
        self,
        profile_name: str,
        adb_port: str | int,
        serial: str,
        script_running: bool,
        state: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Atomically persists a worker's live state snapshot for the dashboard and CLI."""
        path = self.state_path(profile_name)
        payload: Dict[str, Any] = {
            "profile_name": profile_name,
            "adb_port": str(adb_port).strip(),
            "serial": serial,
            "script_running": bool(script_running),
            "state": state,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            payload.update(extra)
        atomic_write_json(path, payload)
        return path

    def read_worker_state(self, profile_name: str) -> Optional[Dict[str, Any]]:
        """Reads the latest IPC state snapshot for `profile_name`, or None if absent."""
        try:
            with open(self.state_path(profile_name), "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None
