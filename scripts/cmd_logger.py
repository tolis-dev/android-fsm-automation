#!/usr/bin/env python3
"""
scripts/cmd_logger.py
---------------------
Logs every domain-state execution, transition, failure callout, and CLI
operation to a per-bot log file (and an optional Windows CMD tail window).
Supports hot-updating the ADB port and context-manager cleanup.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from typing import Optional


class CmdProcessLogger:
    """
    Appends timestamped bot events to `logs/cmd_<bot_name>_<adb_port>.log`
    and optionally opens a live Windows CMD tail window.
    """

    def __init__(
        self,
        bot_name: str,
        adb_port: str,
        logs_dir: str = "logs",
        spawn_new_cmd: bool = True,
    ) -> None:
        self.bot_name = bot_name
        self.adb_port = str(adb_port).strip()
        self.logs_dir = os.path.abspath(logs_dir)
        os.makedirs(self.logs_dir, exist_ok=True)

        self.cmd_log_path = self._build_log_path(self.adb_port)
        self.cmd_proc: Optional[subprocess.Popen] = None

        file_exists = (
            os.path.isfile(self.cmd_log_path) and os.path.getsize(self.cmd_log_path) > 0
        )
        if not file_exists or spawn_new_cmd:
            self._write_header()

        if spawn_new_cmd and sys.platform.startswith("win"):
            self._open_windows_cmd_console()

    def _build_log_path(self, port: str) -> str:
        """Builds the per-bot log filename for `port`."""
        return os.path.join(self.logs_dir, f"cmd_{self.bot_name}_{port}.log")

    def _write_header(self) -> None:
        """Writes a session banner to the current log file."""
        with open(self.cmd_log_path, "a", encoding="utf-8") as f:
            f.write(
                "====================================================================\n"
                f" RoK Bot Live CMD Tracker | Bot: {self.bot_name} | ADB Port: {self.adb_port}\n"
                "====================================================================\n"
            )

    def update_port(self, new_port: str) -> None:
        """Synchronizes logger port and log path if the profile's `adb_port` changed."""
        cleaned = str(new_port).strip()
        if cleaned and cleaned != self.adb_port:
            self.adb_port = cleaned
            self.cmd_log_path = self._build_log_path(cleaned)
            self._write_header()

    def _open_windows_cmd_console(self) -> None:
        """Spawns a Windows CMD window tailing `self.cmd_log_path`."""
        title = f"RoK Bot Tracker [{self.bot_name} - 127.0.0.1:{self.adb_port}]"
        ps_tail_cmd = (
            f'powershell -NoLogo -NoProfile -Command "'
            f"$Host.UI.RawUI.WindowTitle = '{title}'; "
            f"Get-Content -Path '{self.cmd_log_path}' -Wait\""
        )
        try:
            creation_flag = getattr(subprocess, "CREATE_NEW_CONSOLE", 0x00000010)
            self.cmd_proc = subprocess.Popen(
                f"cmd.exe /k {ps_tail_cmd}",
                creationflags=creation_flag,
                close_fds=False,
            )
        except OSError:
            self.cmd_proc = None

    def log_action(
        self,
        state_name: str,
        category: str,
        action_desc: str,
        outcome: Optional[str] = None,
    ) -> str:
        """
        Formats and appends a structured log entry to the bot's log file and stdout.

        Args:
            state_name: Active domain state or CLI command name.
            category: Short tag such as `'STATE'`, `'CHECK'`, `'CLICK'`, `'CLI'`, or `'ERROR'`.
            action_desc: Human-readable summary of what occurred.
            outcome: Optional transition/result badge (e.g. `'march_free'`, `'ok'`, `'error'`).
        """
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        tag = category.upper().ljust(7)
        if outcome is not None:
            line = (
                f"[{ts}] [PORT {self.adb_port}] [{tag}] [{state_name}] "
                f"{action_desc} --> [{outcome}]"
            )
        else:
            line = f"[{ts}] [PORT {self.adb_port}] [{tag}] [{state_name}] {action_desc}"

        with open(self.cmd_log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

        print(line, flush=True)
        return line

    def log_failure(
        self,
        state_name: str,
        reason: str,
        fatal: bool = False,
    ) -> str:
        """
        Prints a high-visibility callout banner to the CMD log file and stdout so
        the last failure reason is immediately visible when inspecting the CMD window.
        """
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        severity = "FATAL STOP" if fatal else "RECOVERY"
        banner = (
            "\n"
            "====================================================================\n"
            f"!!! LAST FAILURE REASON [{severity}] | {ts} | PORT {self.adb_port} | STATE: {state_name} !!!\n"
            f">>> {reason}\n"
            "====================================================================\n"
        )
        with open(self.cmd_log_path, "a", encoding="utf-8") as f:
            f.write(banner)
            f.flush()

        print(banner, flush=True)
        return banner

    def close(self) -> None:
        """Terminates the auxiliary CMD window if it was spawned and is still running."""
        if self.cmd_proc and self.cmd_proc.poll() is None:
            try:
                self.cmd_proc.terminate()
            except OSError:
                pass
            self.cmd_proc = None

    def __enter__(self) -> "CmdProcessLogger":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
