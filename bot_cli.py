#!/usr/bin/env python3
"""
bot_cli.py
----------
Main-directory command-line utility for controlling and testing any running
Rise of Kingdoms (960x540) LDPlayer bot instance.

Key improvements:
1. Uses centralized `ProfileStore`, atomic `IPCStore`, and isolated
   `MockADBClient`/`MockVisionScript`.
2. In `--mock` mode, `find` and `click` still require the resolved PNG template
   to exist on disk (`allow_synthetic_missing=False`) so missing icons are never
   silently masked.
3. `halt_bot()` waits briefly for graceful IPC shutdown before terminating only
   actual Python `bot_worker.py` / `master_launcher.py` processes matching exact
   port/profile word boundaries (never killing parent shells or unrelated tools).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from typing import Any, Dict, Optional, Tuple

from scripts.env_setup import configure_runtime_threads

configure_runtime_threads()

import icon_registry
from scripts.adb_client import ADBClient
from scripts.clicking import ClickingScript
from scripts.cmd_logger import CmdProcessLogger
from scripts.mock_runtime import MockADBClient, MockVisionScript
from scripts.profile_ipc import IPCStore, ProfileStore
from scripts.vision import VisionScript

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _build_helpers(
    adb_port: str | int,
    threshold: float = 0.85,
    mock_mode: bool = False,
    spawn_new_cmd: bool = False,
    simulated_outcomes: Optional[Dict[str, int]] = None,
    allow_synthetic_missing: bool = False,
) -> Tuple[ADBClient, VisionScript, ClickingScript, CmdProcessLogger, str]:
    """Initializes ADB, Vision, Clicking, and Logger components for `adb_port`."""
    port_str = str(adb_port).strip()
    profile_store = ProfileStore(os.path.join(BASE_DIR, "profiles"))
    profile_name = profile_store.resolve_profile_name_by_port(port_str)

    icons_dir = os.path.join(BASE_DIR, "assets", "icons")
    screenshots_dir = os.path.join(BASE_DIR, "screenshots")

    if mock_mode:
        mock_screen = os.path.join(screenshots_dir, "mock_rok_960x540.png")
        adb: ADBClient = MockADBClient(adb_port=port_str, mock_screen_path=mock_screen)
        vision: VisionScript = MockVisionScript(
            icons_dir=icons_dir,
            screenshots_dir=screenshots_dir,
            threshold=threshold,
            simulated_outcomes=simulated_outcomes,
            allow_synthetic_missing=allow_synthetic_missing,
        )
    else:
        adb = ADBClient(adb_port=port_str)
        vision = VisionScript(
            icons_dir=icons_dir,
            screenshots_dir=screenshots_dir,
            threshold=threshold,
        )

    clicking = ClickingScript(adb=adb, vision=vision)
    cmd_logger = CmdProcessLogger(
        bot_name=profile_name,
        adb_port=port_str,
        logs_dir=os.path.join(BASE_DIR, "logs"),
        spawn_new_cmd=spawn_new_cmd,
    )
    return adb, vision, clicking, cmd_logger, profile_name


# =============================================================================
# FUNCTION 1: Take a 960x540 screenshot
# =============================================================================
def take_screenshot(
    adb_port: str | int,
    output_filename: Optional[str] = None,
    mock_mode: bool = False,
    spawn_new_cmd: bool = False,
) -> Dict[str, Any]:
    """Captures and normalizes a 960x540 screenshot for `adb_port`."""
    port_str = str(adb_port).strip()
    adb, vision, _, cmd_logger, profile_name = _build_helpers(
        adb_port=port_str,
        mock_mode=mock_mode,
        spawn_new_cmd=spawn_new_cmd,
    )
    try:
        port_ok, port_msg = adb.check_adb_port()
        save_name = output_filename or f"screen_{port_str}.png"
        frame = vision.take_ready_screenshot(adb, save_filename=save_name)
        saved_path = (
            save_name
            if os.path.isabs(save_name)
            else os.path.join(BASE_DIR, "screenshots", save_name)
        )

        if frame is None:
            msg = f"Failed to capture screenshot on port {port_str} ({port_msg})"
            cmd_logger.log_action("cli_screenshot", "cli", msg, outcome="error")
            return {
                "action": "screenshot",
                "adb_port": port_str,
                "profile_name": profile_name,
                "success": False,
                "adb_online": port_ok,
                "saved_path": None,
                "resolution": None,
                "message": msg,
            }

        h, w = frame.shape[:2]
        msg = f"Captured ready 960x540 screenshot from port {port_str} -> {saved_path}"
        cmd_logger.log_action("cli_screenshot", "cli", msg, outcome="ok")
        return {
            "action": "screenshot",
            "adb_port": port_str,
            "profile_name": profile_name,
            "success": True,
            "adb_online": port_ok,
            "saved_path": saved_path,
            "resolution": [w, h],
            "message": msg,
        }
    finally:
        cmd_logger.close()


# =============================================================================
# FUNCTION 2: Find an icon on screen
# =============================================================================
def find_image(
    adb_port: str | int,
    icon_name: str,
    threshold: float = 0.85,
    mock_mode: bool = False,
    spawn_new_cmd: bool = False,
) -> Dict[str, Any]:
    """Captures a 960x540 screenshot and searches for `icon_name` via OpenCV."""
    port_str = str(adb_port).strip()
    sim_outcomes = (
        {icon_name: 1, icon_registry.get_icon_filename(icon_name): 1}
        if mock_mode
        else None
    )
    adb, vision, _, cmd_logger, profile_name = _build_helpers(
        adb_port=port_str,
        threshold=threshold,
        mock_mode=mock_mode,
        spawn_new_cmd=spawn_new_cmd,
        simulated_outcomes=sim_outcomes,
        allow_synthetic_missing=False,
    )
    try:
        adb.check_adb_port()
        check = vision.look_for_icon(adb, icon_key_or_name=icon_name, threshold=threshold)
        cmd_logger.log_action(
            "cli_find_image",
            "check",
            f"Compare & find '{icon_name}': {check.message}",
            outcome=check.status.value,
        )
        return {
            "action": "find",
            "adb_port": port_str,
            "profile_name": profile_name,
            "icon": icon_name,
            "status": check.status.value,
            "result_bit": check.result_bit,
            "found": check.found,
            "confidence": check.confidence,
            "coords": list(check.coords) if check.coords else None,
            "is_placeholder": check.is_placeholder,
            "elapsed_ms": check.elapsed_ms,
            "message": check.message,
        }
    finally:
        cmd_logger.close()


# =============================================================================
# FUNCTION 3: Find and click an icon on screen
# =============================================================================
def find_and_click(
    adb_port: str | int,
    icon_name: str,
    times: int = 1,
    threshold: float = 0.85,
    require_match: bool = True,
    mock_mode: bool = False,
    spawn_new_cmd: bool = False,
) -> Dict[str, Any]:
    """Strictly finds `icon_name` via OpenCV and clicks its coordinates only if found."""
    _ = require_match  # Find-then-click is always enforced
    port_str = str(adb_port).strip()
    sim_outcomes = (
        {icon_name: 1, icon_registry.get_icon_filename(icon_name): 1}
        if mock_mode
        else None
    )
    adb, _, clicking, cmd_logger, profile_name = _build_helpers(
        adb_port=port_str,
        threshold=threshold,
        mock_mode=mock_mode,
        spawn_new_cmd=spawn_new_cmd,
        simulated_outcomes=sim_outcomes,
        allow_synthetic_missing=False,
    )
    try:
        adb.check_adb_port()
        click_res = clicking.find_and_click_icon(
            icon_key_or_name=icon_name,
            times=times,
            threshold=threshold,
        )
        cmd_logger.log_action(
            "cli_find_and_click",
            "click",
            click_res.message,
            outcome="clicked" if click_res.clicked else click_res.vision_status.value,
        )
        return {
            "action": "click",
            "adb_port": port_str,
            "profile_name": profile_name,
            "icon": icon_name,
            "status": click_res.vision_status.value,
            "clicked": click_res.clicked,
            "vision_found": click_res.vision_found,
            "is_placeholder": click_res.is_placeholder,
            "times_clicked": click_res.times_clicked,
            "clicked_coords": list(click_res.clicked_coords) if click_res.clicked_coords else None,
            "confidence": float(click_res.confidence),
            "message": click_res.message,
        }
    finally:
        cmd_logger.close()


# =============================================================================
# FUNCTION 4: Halt a running bot worker
# =============================================================================
def _is_target_worker_cmdline(cmdline: str, port_str: str, profile_name: str) -> bool:
    """
    Returns True iff `cmdline` looks like a direct Python invocation of
    `bot_worker.py` or `master_launcher.py` targeting `port_str` or `profile_name`
    (on exact word boundaries). Never matches shell wrappers like `bash -c`.
    """
    if not cmdline:
        return False
    lower = cmdline.lower().strip()
    # First executable token must be python / py
    first_tok = lower.split()[0].strip("\"'") if lower.split() else ""
    exe_name = os.path.basename(first_tok.replace("\\", "/"))
    if not (exe_name.startswith("python") or exe_name in ("py", "py.exe")):
        return False

    if not re.search(r"(?:^|[\s/\\])(?:bot_worker|master_launcher)\.py(?:\s|$)", lower):
        return False

    safe_port = re.escape(port_str)
    safe_profile = re.escape(profile_name)
    return bool(re.search(rf"\b(?:{safe_port}|{safe_profile})\b", cmdline))


def _find_matching_worker_pids(port_str: str, profile_name: str) -> list[int]:
    """Lists PIDs of Python worker processes matching `port_str` or `profile_name`."""
    excluded = {os.getpid(), os.getppid()}
    matched: list[int] = []

    try:
        if sys.platform.startswith("win"):
            ps_cmd = (
                "Get-CimInstance Win32_Process | "
                "Where-Object { $_.CommandLine -match '(bot_worker|master_launcher)\\.py' } | "
                "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5.0,
                check=False,
            )
            for line in proc.stdout.decode("utf-8", errors="ignore").splitlines():
                if "\t" not in line:
                    continue
                pid_s, cmdline = line.split("\t", 1)
                pid_s = pid_s.strip()
                if pid_s.isdigit():
                    pid = int(pid_s)
                    if pid not in excluded and _is_target_worker_cmdline(
                        cmdline, port_str, profile_name
                    ):
                        matched.append(pid)
        else:
            proc = subprocess.run(
                ["ps", "-eo", "pid=,args="],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=3.0,
                check=False,
            )
            for line in proc.stdout.decode("utf-8", errors="ignore").splitlines():
                parts = line.strip().split(None, 1)
                if len(parts) != 2 or not parts[0].isdigit():
                    continue
                pid = int(parts[0])
                if pid not in excluded and _is_target_worker_cmdline(
                    parts[1], port_str, profile_name
                ):
                    matched.append(pid)
    except Exception:
        pass

    return matched


def _terminate_matching_workers(
    port_str: str,
    profile_name: str,
    grace_wait_sec: float = 0.6,
) -> list[int]:
    """
    Waits briefly for workers to exit gracefully via IPC stop, then terminates
    any remaining matching `bot_worker.py` / `master_launcher.py` processes.
    """
    pids = _find_matching_worker_pids(port_str, profile_name)
    if not pids:
        return []

    # Give running workers a short window to notice the IPC stop command cleanly
    deadline = time.monotonic() + max(0.0, float(grace_wait_sec))
    while pids and time.monotonic() < deadline:
        time.sleep(0.1)
        pids = _find_matching_worker_pids(port_str, profile_name)

    terminated_pids: list[int] = []
    for pid in pids:
        try:
            if sys.platform.startswith("win"):
                subprocess.run(
                    ["taskkill", "/F", "/PID", str(pid)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            else:
                os.kill(pid, signal.SIGTERM)
            terminated_pids.append(pid)
        except OSError:
            pass

    return terminated_pids


def halt_bot(
    adb_port: str | int,
    mock_mode: bool = False,
    spawn_new_cmd: bool = False,
) -> Dict[str, Any]:
    """
    Atomically writes an IPC stop signal, updates `ipc/state/<profile>.json`,
    and terminates any remaining active worker process for `adb_port`.
    """
    port_str = str(adb_port).strip()
    adb, _, _, cmd_logger, profile_name = _build_helpers(
        adb_port=port_str,
        mock_mode=mock_mode,
        spawn_new_cmd=spawn_new_cmd,
    )
    try:
        ipc = IPCStore(BASE_DIR)
        cmd_file = ipc.write_stop_command(profile_name, port_str)
        ipc.write_worker_state(
            profile_name=profile_name,
            adb_port=port_str,
            serial=adb.serial,
            script_running=False,
            state="stop",
        )
        terminated_pids = _terminate_matching_workers(port_str, profile_name)
        msg = (
            f"Halted bot '{profile_name}' on ADB port {port_str} "
            f"(IPC stop written to {os.path.relpath(cmd_file, BASE_DIR)}, terminated_pids={terminated_pids})"
        )
        cmd_logger.log_action("cli_halt_bot", "cli", msg, outcome="halted")
        return {
            "action": "halt",
            "adb_port": port_str,
            "profile_name": profile_name,
            "halted": True,
            "ipc_command_file": cmd_file,
            "terminated_pids": terminated_pids,
            "message": msg,
        }
    finally:
        cmd_logger.close()


# =============================================================================
# CLI Argument Parser (Shared parent parsers eliminate duplicated flags)
# =============================================================================
def build_parser() -> argparse.ArgumentParser:
    common_parent = argparse.ArgumentParser(add_help=False)
    common_parent.add_argument("--port", "-p", dest="port_flag", help="ADB port (e.g. 5557)")
    common_parent.add_argument("--new-cmd", action="store_true", help="Open a new CMD tracker window on Windows")
    common_parent.add_argument("--mock", action="store_true", help="Use offline mock mode")

    icon_parent = argparse.ArgumentParser(add_help=False)
    icon_parent.add_argument("--icon", "-i", dest="icon_flag", help="Icon filename or logical key in icon_registry.py")
    icon_parent.add_argument("--threshold", "-t", type=float, default=0.85, help="OpenCV match threshold (default: 0.85)")

    parser = argparse.ArgumentParser(
        prog="bot_cli.py",
        description="CLI utility for Rise of Kingdoms (960x540) LDPlayer bots.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Action to run")

    # 1. screenshot
    p_shot = subparsers.add_parser(
        "screenshot",
        parents=[common_parent],
        help="Take a 960x540 screenshot of the bot on the given ADB port",
    )
    p_shot.add_argument("port_pos", nargs="?", help="ADB port (e.g. 5557)")
    p_shot.add_argument("--out", "-o", default=None, help="Optional output filename in screenshots/")

    # 2. find
    p_find = subparsers.add_parser(
        "find",
        parents=[common_parent, icon_parent],
        help="Find an icon image on the bot's screen via OpenCV",
    )
    p_find.add_argument("port_pos", nargs="?", help="ADB port (e.g. 5557)")
    p_find.add_argument("icon_pos", nargs="?", help="Icon filename or logical key in icon_registry.py")

    # 3. click
    p_click = subparsers.add_parser(
        "click",
        parents=[common_parent, icon_parent],
        help="Find an icon via OpenCV and click its detected coordinates",
    )
    p_click.add_argument("port_pos", nargs="?", help="ADB port (e.g. 5557)")
    p_click.add_argument("icon_pos", nargs="?", help="Icon filename or logical key in icon_registry.py")
    p_click.add_argument("--times", "-n", type=int, default=1, help="Number of taps (e.g. 5 for '-')")
    p_click.add_argument("--strict", action="store_true", help="Backwards-compatible flag (always enforced)")

    # 4. halt
    p_halt = subparsers.add_parser(
        "halt",
        parents=[common_parent],
        help="Halt the bot operating on the given ADB port",
    )
    p_halt.add_argument("port_pos", nargs="?", help="ADB port (e.g. 5557)")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    port = getattr(args, "port_flag", None) or getattr(args, "port_pos", None)
    if not port:
        parser.error("An ADB port is required (pass positional <port> or --port <port>, e.g. 5557).")

    if args.command == "screenshot":
        res = take_screenshot(
            adb_port=port,
            output_filename=args.out,
            mock_mode=args.mock,
            spawn_new_cmd=args.new_cmd,
        )
    elif args.command == "find":
        icon = getattr(args, "icon_flag", None) or getattr(args, "icon_pos", None)
        if not icon:
            parser.error("An icon key or filename is required for 'find'.")
        res = find_image(
            adb_port=port,
            icon_name=icon,
            threshold=args.threshold,
            mock_mode=args.mock,
            spawn_new_cmd=args.new_cmd,
        )
    elif args.command == "click":
        icon = getattr(args, "icon_flag", None) or getattr(args, "icon_pos", None)
        if not icon:
            parser.error("An icon key or filename is required for 'click'.")
        res = find_and_click(
            adb_port=port,
            icon_name=icon,
            times=args.times,
            threshold=args.threshold,
            mock_mode=args.mock,
            spawn_new_cmd=args.new_cmd,
        )
    elif args.command == "halt":
        res = halt_bot(
            adb_port=port,
            mock_mode=args.mock,
            spawn_new_cmd=args.new_cmd,
        )
    else:
        parser.error(f"Unknown command: {args.command}")
        return

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
