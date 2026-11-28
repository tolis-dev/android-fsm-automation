#!/usr/bin/env python3
"""
dashboard/server.py
-------------------
Local HTTP backend (`http://127.0.0.1:8080`) serving the live RoK Bot Dashboard.

Key features:
1. Uses `ThreadingHTTPServer` and supports `--mock` / `--host` / `--port` flags.
2. Exposes endpoints consumed by `dashboard/index.html`:
   - `GET /api/status`        -> live profiles, ADB visibility, and persisted IPC state
   - `GET /api/state-machine` -> authoritative `state_machines/farm_state_machine.json`
   - `GET /api/icons`         -> authoritative `icon_registry.ICONS`
   - `POST /api/run` (or `/`) -> executes `MasterLauncher.run_state_machine()`
                                 (supports `"async": true` for non-blocking background jobs)
   - `GET /api/jobs/<job_id>` -> polls status and results of an async run job
   - `POST /api/halt`         -> halts a bot via `bot_cli.halt_bot()`
   - `POST /api/profile`      -> validates and atomically updates a profile's settings
3. Enforces strict `profile_name` path-traversal checks and field validation on `/api/profile`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

# Ensure direct execution (`python dashboard/server.py`) resolves root packages
if __name__ == "__main__" and __package__ is None:
    _root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _root not in sys.path:
        sys.path.insert(0, _root)

import bot_cli
import icon_registry
from master_launcher import MasterLauncher
from scripts.mock_runtime import SCENARIO_PRESETS
from scripts.profile_ipc import ProfileStore, atomic_write_json

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SM_JSON_PATH = os.path.join(BASE_DIR, "state_machines", "farm_state_machine.json")

_VALID_PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_VALID_RESOURCES = {"food", "wood", "stone", "gold", "gems"}
_VALID_MARCHES_RE = re.compile(r"^\d+(?:/\d+)?$")


def _validate_profile_updates(updates: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validates and normalizes editable profile fields for `POST /api/profile`."""
    cleaned: Dict[str, Any] = {}

    if "target_resource" in updates:
        rss = str(updates["target_resource"]).strip().lower()
        if rss not in _VALID_RESOURCES:
            return None, f"Invalid target_resource '{rss}'. Allowed: {sorted(_VALID_RESOURCES)}"
        cleaned["target_resource"] = rss

    if "max_marches" in updates:
        raw_m = updates["max_marches"]
        m_str = str(raw_m).strip()
        if not _VALID_MARCHES_RE.fullmatch(m_str):
            return None, f"Invalid max_marches '{raw_m}'. Expected format like '3/3' or '3'."
        count = icon_registry.parse_max_marches_count(m_str, default=0)
        if count < 1 or count > 7:
            return None, f"Invalid max_marches '{raw_m}'. Must be between 1 and 7."
        cleaned["max_marches"] = m_str

    if "adb_port" in updates:
        port_str = str(updates["adb_port"]).strip()
        if not port_str or not re.fullmatch(r"[A-Za-z0-9.:_-]+", port_str):
            return None, f"Invalid adb_port '{updates['adb_port']}'."
        cleaned["adb_port"] = port_str

    if "minus_clicks" in updates:
        try:
            mc = int(updates["minus_clicks"])
        except (TypeError, ValueError):
            return None, f"Invalid minus_clicks '{updates['minus_clicks']}'. Must be an integer."
        if mc < 1 or mc > 20:
            return None, "Invalid minus_clicks. Must be between 1 and 20."
        cleaned["minus_clicks"] = mc

    return cleaned, None


def create_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    mock_mode: bool = False,
    base_dir: Optional[str] = None,
) -> ThreadingHTTPServer:
    """Builds a configured `ThreadingHTTPServer` bound to `MasterLauncher`."""
    resolved_base = os.path.abspath(base_dir or BASE_DIR)
    sm_json_path = os.path.join(resolved_base, "state_machines", "farm_state_machine.json")
    launcher = MasterLauncher(
        profiles_dir=os.path.join(resolved_base, "profiles"),
        mock_mode=mock_mode,
    )
    launcher.base_dir = resolved_base

    jobs: Dict[str, Dict[str, Any]] = {}
    jobs_lock = threading.Lock()

    def _start_async_run(profile_name: Optional[str], scenario: str) -> str:
        job_id = uuid.uuid4().hex[:12]
        with jobs_lock:
            jobs[job_id] = {
                "job_id": job_id,
                "status": "running",
                "profile_name": profile_name,
                "scenario": scenario,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
                "results": None,
                "error": None,
            }

        def _worker() -> None:
            try:
                results = launcher.run_state_machine(
                    profile_name=profile_name,
                    scenario=scenario,
                    spawn_new_cmd=False,
                )
                with jobs_lock:
                    jobs[job_id]["status"] = "completed"
                    jobs[job_id]["results"] = results
                    jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                with jobs_lock:
                    jobs[job_id]["status"] = "failed"
                    jobs[job_id]["error"] = str(exc)
                    jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()

        t = threading.Thread(target=_worker, name=f"dash-job-{job_id}", daemon=True)
        t.start()
        return job_id

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep server stdout concise
            return

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Optional[Dict[str, Any]]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                parsed = json.loads(raw or "{}")
                if not isinstance(parsed, dict):
                    self._send_json({"error": "JSON body must be an object"}, status=400)
                    return None
                return parsed
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": f"Invalid JSON body: {exc}"}, status=400)
                return None

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                html_path = os.path.join(os.path.dirname(__file__), "index.html")
                with open(html_path, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

            if parsed.path == "/api/status":
                self._send_json(
                    {
                        "mock_mode": launcher.mock_mode,
                        "scenarios": list(SCENARIO_PRESETS.keys()),
                        "bots": launcher.get_dashboard_status(),
                    }
                )
                return

            if parsed.path == "/api/state-machine":
                with open(sm_json_path, "r", encoding="utf-8") as f:
                    sm_def = json.load(f)
                self._send_json(sm_def)
                return

            if parsed.path == "/api/icons":
                self._send_json({"icons": dict(icon_registry.ICONS)})
                return

            if parsed.path.startswith("/api/jobs/"):
                job_id = parsed.path[len("/api/jobs/") :].strip()
                with jobs_lock:
                    job = dict(jobs[job_id]) if job_id in jobs else None
                if job is None:
                    self._send_json({"error": f"Job '{job_id}' not found"}, status=404)
                    return
                self._send_json(job)
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            body = self._read_json_body()
            if body is None:
                return

            # Run state machine cycle (supports both `/api/run` and legacy `/`)
            if parsed.path in ("/", "/api/run"):
                command = body.get("command", "farm_state_machine")
                if command not in ("farm_state_machine", "exemple_state_machine", "example_state_machine"):
                    self._send_json({"error": f"Unknown command: {command}"}, status=400)
                    return
                profile_name = body.get("profile_name")
                if profile_name is not None:
                    profile_name = str(profile_name).strip()
                    if not _VALID_PROFILE_NAME_RE.fullmatch(profile_name):
                        self._send_json({"error": f"Invalid profile_name '{profile_name}'"}, status=400)
                        return
                scenario = str(body.get("scenario", "happy_path"))
                if bool(body.get("async", False)):
                    job_id = _start_async_run(profile_name=profile_name, scenario=scenario)
                    self._send_json({"status": "accepted", "job_id": job_id}, status=202)
                    return

                results = launcher.run_state_machine(
                    profile_name=profile_name,
                    scenario=scenario,
                    spawn_new_cmd=False,
                )
                self._send_json({"status": "ok", "results": results})
                return

            if parsed.path == "/api/halt":
                adb_port = body.get("adb_port")
                if not adb_port:
                    self._send_json({"error": "Missing required field 'adb_port'"}, status=400)
                    return
                res = bot_cli.halt_bot(adb_port=adb_port, mock_mode=launcher.mock_mode)
                self._send_json({"status": "ok", "result": res})
                return

            if parsed.path == "/api/profile":
                profile_name = str(body.get("profile_name", "")).strip()
                updates = body.get("settings")
                if not profile_name or not isinstance(updates, dict):
                    self._send_json(
                        {"error": "Required fields: 'profile_name' and object 'settings'"},
                        status=400,
                    )
                    return
                if not _VALID_PROFILE_NAME_RE.fullmatch(profile_name):
                    self._send_json(
                        {"error": f"Invalid profile_name '{profile_name}'"},
                        status=400,
                    )
                    return

                profiles_root = os.path.realpath(launcher.profiles_dir)
                profile_path = os.path.realpath(
                    os.path.join(profiles_root, f"{profile_name}.json")
                )
                if os.path.dirname(profile_path) != profiles_root:
                    self._send_json({"error": "Invalid profile path"}, status=400)
                    return
                if not os.path.isfile(profile_path):
                    self._send_json({"error": f"Profile '{profile_name}' not found"}, status=404)
                    return

                cleaned, err = _validate_profile_updates(updates)
                if err is not None or cleaned is None:
                    self._send_json({"error": err or "Invalid settings"}, status=400)
                    return

                current = ProfileStore.load_profile_file(profile_path)
                current.update(cleaned)
                atomic_write_json(profile_path, current)
                self._send_json({"status": "ok", "profile_name": profile_name, "settings": current})
                return

            self._send_json({"error": "Not found"}, status=404)

    return ThreadingHTTPServer((host, port), DashboardHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rise of Kingdoms Local Bot Dashboard Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--mock", action="store_true", help="Run dashboard backend in offline mock mode")
    args = parser.parse_args()

    server = create_dashboard_server(host=args.host, port=args.port, mock_mode=args.mock)
    mode_label = "MOCK" if args.mock else "REAL ADB"
    print(f"RoK Bot Dashboard ({mode_label}) running at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard server stopped.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
