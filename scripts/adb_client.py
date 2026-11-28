#!/usr/bin/env python3
"""
scripts/adb_client.py
---------------------
Production ADB communication wrapper for a single running LDPlayer instance
(`127.0.0.1:<adb_port>`). Mock/offline simulation is isolated in
`scripts/mock_runtime.py` so production ADB code stays minimal and clean.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from typing import Optional, Tuple

from scripts.env_setup import configure_runtime_threads

configure_runtime_threads()

import cv2
import numpy as np


@dataclass
class ADBCommandOutput:
    """Stores the exit code, raw stdout/stderr bytes, and latency of an ADB call."""

    returncode: int
    stdout: bytes
    stderr: bytes
    elapsed_ms: float

    @property
    def ok(self) -> bool:
        """Returns True when the ADB subprocess exited with code 0."""
        return self.returncode == 0

    @property
    def text(self) -> str:
        """Decodes stdout bytes into a stripped UTF-8 string."""
        return self.stdout.decode("utf-8", errors="replace").strip()


class ADBClient:
    """Wraps `adb -s <serial>` commands for one already-running LDPlayer instance."""

    def __init__(
        self,
        adb_port: str | int,
        host: str = "127.0.0.1",
        adb_bin: str = "adb",
    ) -> None:
        self.host = host
        self.adb_bin = adb_bin
        self.adb_port = ""
        self.serial = ""
        self.port_visible = False
        self.update_port(adb_port)

    def update_port(self, adb_port: str | int) -> None:
        """Updates `adb_port` and recalculates the TCP `serial` consistently."""
        self.adb_port = str(adb_port).strip()
        self.serial = (
            self.adb_port if ":" in self.adb_port else f"{self.host}:{self.adb_port}"
        )

    def run_adb(self, args: list[str], timeout: float = 8.0) -> ADBCommandOutput:
        """Executes `adb -s <self.serial> <args>` and returns `ADBCommandOutput`."""
        cmd = [self.adb_bin, "-s", self.serial] + args
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ADBCommandOutput(proc.returncode, proc.stdout, proc.stderr, elapsed)
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ADBCommandOutput(-1, b"", str(exc).encode("utf-8"), elapsed)

    def check_adb_port(self) -> Tuple[bool, str]:
        """Connects to and verifies visibility of the LDPlayer instance on `self.serial`."""
        try:
            subprocess.run(
                [self.adb_bin, "connect", self.serial],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5.0,
                check=False,
            )
            res = self.run_adb(["get-state"], timeout=4.0)
            if res.ok and "device" in res.text.lower():
                self.port_visible = True
                return True, f"ADB port {self.serial} is visible ({res.text})"
            self.port_visible = False
            return False, f"ADB port {self.serial} not visible ({res.text or 'offline'})"
        except Exception as exc:
            self.port_visible = False
            return False, f"ADB error on {self.serial}: {exc}"

    def capture_screen_bgr(self) -> Optional[np.ndarray]:
        """
        Streams a raw PNG screenshot via `exec-out screencap -p` and decodes it
        in memory into an OpenCV BGR `numpy.ndarray`. Returns None on failure.
        """
        res = self.run_adb(["exec-out", "screencap", "-p"], timeout=8.0)
        if not res.ok or not res.stdout:
            return None

        # Strip any stray preamble bytes before the standard PNG signature if present
        png_sig = b"\x89PNG\r\n\x1a\n"
        sig_idx = res.stdout.find(png_sig)
        payload = res.stdout[sig_idx:] if sig_idx > 0 else res.stdout
        if not payload:
            return None

        arr = np.frombuffer(payload, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
