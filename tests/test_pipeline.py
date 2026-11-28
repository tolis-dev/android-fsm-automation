#!/usr/bin/env python3
"""
tests/test_pipeline.py
----------------------
Automated verification suite covering:
1. Centralized `icon_registry.py` (zero global mutation, zero static coordinates,
   plural `max_marches<N>` alias resolution, default `max_marches` = 3).
2. Strict "find then click", ADB tap failure verification, and fixed multi-tap
   timing (`interval_sec` between taps, `post_click_wait_sec` once after burst).
3. Lowest-tier food farming loop (`minus_button` clicked 5x, `max_marches` = 3/3,
   3 marches dispatched before `max_march3` triggers `wait_cooldown`).
4. City->Map recovery, offline ADB detection, missing-icon abort, and prominent
   `LAST FAILURE REASON` callout banner on the CMD log screen.
5. Hot-reloading `adb_port` & mid-loop profile reload, atomic IPC, accurate
   `script_running` status after single-cycle runs, safe `bot_cli` halt matching,
   honest `--mock` missing-template reporting, concurrent `MasterLauncher`,
   alpha-masked BGR `3/3` detection on the real screenshot, and hardened
   `dashboard/server.py` HTTP endpoints (validation + async jobs).
6. Full workspace isolation so running tests never modifies live `logs/`, `ipc/`,
   or `screenshots/` in the repository root.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from typing import Optional, Tuple
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2

import bot_cli
import icon_registry
from core.bot_worker import BotWorker
from dashboard.server import create_dashboard_server
from master_launcher import MasterLauncher
from scripts.adb_client import ADBCommandOutput
from scripts.clicking import ClickingScript
from scripts.mock_runtime import MockADBClient, MockVisionScript, SCENARIO_PRESETS
from scripts.profile_ipc import DEFAULT_PROFILE
from scripts.vision import VisionCheckResult, VisionScript, VisionStatus


class _FakeADB:
    """Records raw ADB taps issued by ClickingScript without an emulator."""

    def __init__(self, fail_on_tap: bool = False) -> None:
        self.adb_port = "mock"
        self.serial = "127.0.0.1:mock"
        self.taps: list[list[str]] = []
        self.fail_on_tap = fail_on_tap

    def run_adb(self, args: list[str]) -> Optional[ADBCommandOutput]:
        self.taps.append(args)
        if self.fail_on_tap:
            return ADBCommandOutput(-1, b"", b"device offline", 1.0)
        return ADBCommandOutput(0, b"", b"", 1.0)


class _FakeVision:
    """Returns a controlled `VisionCheckResult` for find-then-click unit tests."""

    def __init__(
        self,
        status: VisionStatus,
        coords: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.status = status
        self.coords = coords

    def look_for_icon(
        self,
        adb: _FakeADB,
        icon_key_or_name: str,
        threshold: Optional[float] = None,
        frame=None,
    ) -> VisionCheckResult:
        found = self.status == VisionStatus.FOUND
        return VisionCheckResult(
            status=self.status,
            icon_key=icon_key_or_name,
            icon_name=icon_registry.get_icon_filename(icon_key_or_name),
            is_placeholder=False,
            confidence=0.96 if found else 0.12,
            coords=self.coords if found else None,
            screen_size=(960, 540),
            message="controlled test result",
            elapsed_ms=0.0,
        )


class TestRoKBotDomainFSM(unittest.TestCase):
    """End-to-end verification of the updated lowest-tier 3/3 RoK bot."""

    def setUp(self) -> None:
        self.repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self._tmp = tempfile.TemporaryDirectory(prefix="rok_bot_test_")
        self.base_dir = self._tmp.name

        for sub in ("profiles", "assets", "state_machines"):
            shutil.copytree(
                os.path.join(self.repo_root, sub),
                os.path.join(self.base_dir, sub),
            )
        os.makedirs(os.path.join(self.base_dir, "screenshots"), exist_ok=True)
        os.makedirs(os.path.join(self.base_dir, "logs"), exist_ok=True)
        self.profile_path = os.path.join(self.base_dir, "profiles", "bot_5557.json")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_icon_registry_and_defaults(self) -> None:
        """Verifies pure icon reads, plural max_marches aliases, and 3/3 default profile settings."""
        snapshot = dict(icon_registry.ICONS)
        self.assertNotIn("plus_button", icon_registry.ICONS)
        self.assertNotIn("no_owner", icon_registry.ICONS)
        self.assertNotIn("occupied_node_retry", SCENARIO_PRESETS)
        self.assertEqual(DEFAULT_PROFILE["max_marches"], "3/3")
        self.assertEqual(icon_registry.parse_max_marches_count(None), 3)
        self.assertEqual(icon_registry.get_max_march_key("3/3"), "max_march3")
        self.assertEqual(icon_registry.get_max_march_key("9/9"), "max_march9")
        self.assertEqual(icon_registry.get_icon_filename("max_marches3"), "max_march3.png")
        self.assertEqual(icon_registry.get_icon_filename("max_marches3.png"), "max_march3.png")
        self.assertFalse(icon_registry.is_placeholder_icon("max_marches3"))
        self.assertEqual(icon_registry.get_rss_key("food"), "rss_food")
        self.assertEqual(icon_registry.get_rss_key("crystal"), "rss_crystal")
        self.assertEqual(icon_registry.ICONS, snapshot)
        self.assertFalse(hasattr(icon_registry, "DEFAULT_COORDS_960x540"))

        for fname in ("bot_5555.json", "bot_5557.json", "bot_5559.json"):
            with open(os.path.join(self.base_dir, "profiles", fname), "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f)["max_marches"], "3/3")

    def test_02_strict_find_then_click_refuses_tap_when_absent(self) -> None:
        """Confirms zero ADB taps are issued when any icon is not found."""
        for icon_key in list(icon_registry.ICONS.keys()):
            adb = _FakeADB()
            clicking = ClickingScript(adb, _FakeVision(VisionStatus.NOT_FOUND), jitter_px=0)
            res = clicking.find_and_click_icon(icon_key)
            self.assertFalse(res.vision_found)
            self.assertFalse(res.clicked)
            self.assertIsNone(res.clicked_coords)
            self.assertEqual(res.times_clicked, 0)
            self.assertEqual(adb.taps, [])

    def test_03_burst_tap_uses_interval_between_taps_and_single_post_wait(self) -> None:
        """Verifies 5x '-' sleeps `interval_sec` between taps and `post_click_wait_sec` once after."""
        adb = _FakeADB()
        clicking = ClickingScript(
            adb,
            _FakeVision(VisionStatus.FOUND, coords=(123, 234)),
            jitter_px=0,
            post_click_wait_sec=2.0,
        )
        with patch("scripts.clicking.time.sleep") as mock_sleep:
            res = clicking.find_and_click_icon("minus_button", times=5, interval_sec=0.08)

        self.assertTrue(res.clicked)
        self.assertEqual(len(adb.taps), 5)
        sleep_args = [call.args[0] for call in mock_sleep.call_args_list]
        self.assertEqual(sleep_args, [0.08, 0.08, 0.08, 0.08, 2.0])

    def test_04_full_food_farming_lowest_tier_3_of_3_loop(self) -> None:
        """
        Verifies the full 3/3 food farming loop on `profiles/bot_5557.json`:
        - Presses `minus_button` 5 times (never `plus_button`).
        - Dispatches march 1/3, 2/3, 3/3, then enters cooldown when `max_march3` appears.
        """
        with BotWorker(
            profile_path=self.profile_path,
            base_dir=self.base_dir,
            mock_mode=True,
            spawn_new_cmd=False,
            scenario="happy_path",
        ) as worker:
            c1 = worker.run_farm_state_machine()
            self.assertEqual(c1["final_state"], "check_march_capacity")
            self.assertEqual(c1["dispatched_marches"], 1)
            self.assertEqual(
                [s["from_state"] for s in c1["steps"]],
                [
                    "check_profile",
                    "check_march_capacity",
                    "ensure_world_map",
                    "search_node",
                    "dispatch_march",
                ],
            )

            search_step = next(s for s in c1["steps"] if s["from_state"] == "search_node")
            clicked_icons = [c["icon_key"] for c in search_step["clicks"]]
            self.assertEqual(
                clicked_icons,
                ["find_button", "rss_food", "minus_button", "search_button"],
            )
            minus_click = next(c for c in search_step["clicks"] if c["icon_key"] == "minus_button")
            self.assertEqual(minus_click["times_clicked"], 5)
            self.assertEqual(search_step["details"]["search_level"], 1)

            # Cycle 2 & 3: marches 2/3 and 3/3
            c2 = worker.run_farm_state_machine()
            self.assertEqual(c2["dispatched_marches"], 2)
            c3 = worker.run_farm_state_machine()
            self.assertEqual(c3["dispatched_marches"], 3)

            # Cycle 4: marches full (`max_march3` visible) -> wait_cooldown -> check_profile
            assert isinstance(worker.vision, MockVisionScript)
            worker.vision.simulated_outcomes["max_march3"] = 1
            c4 = worker.run_farm_state_machine()
            self.assertEqual(c4["final_state"], "check_profile")
            self.assertEqual(c4["dispatched_marches"], 0)
            self.assertEqual(
                [s["from_state"] for s in c4["steps"]],
                ["check_march_capacity", "wait_cooldown"],
            )

    def test_05_city_switch_recovery(self) -> None:
        """Verifies City->Map recovery dispatches cleanly without any owner check."""
        with BotWorker(
            profile_path=self.profile_path,
            base_dir=self.base_dir,
            mock_mode=True,
            spawn_new_cmd=False,
            scenario="city_and_minus_level_recovery",
        ) as worker:
            res = worker.run_farm_state_machine()
            self.assertEqual(res["final_state"], "check_march_capacity")
            self.assertEqual(res["dispatched_marches"], 1)

            map_steps = [s for s in res["steps"] if s["from_state"] == "ensure_world_map"]
            self.assertEqual(len(map_steps), 2)
            self.assertEqual(map_steps[0]["trigger_fired"], "retry_map_check")
            self.assertEqual(map_steps[1]["trigger_fired"], "on_world_map")

    def test_06_offline_adb_missing_minus_and_visible_failure_banner(self) -> None:
        """Confirms offline ADB / missing minus_button abort cleanly and log the prominent failure banner."""
        with BotWorker(
            profile_path=self.profile_path,
            base_dir=self.base_dir,
            mock_mode=True,
            spawn_new_cmd=False,
            scenario="happy_path",
        ) as worker:
            assert isinstance(worker.adb, MockADBClient)
            worker.adb.online = False
            res = worker.run_farm_state_machine()
            self.assertEqual(res["final_state"], "stop")
            self.assertEqual(res["dispatched_marches"], 0)

            with open(worker.cmd_logger.cmd_log_path, "r", encoding="utf-8") as f:
                log_text = f.read()
            self.assertIn("!!! LAST FAILURE REASON [FATAL STOP]", log_text)
            self.assertIn("ADB connection failed", log_text)

        with BotWorker(
            profile_path=self.profile_path,
            base_dir=self.base_dir,
            mock_mode=True,
            spawn_new_cmd=False,
            scenario="happy_path",
            max_recovery_attempts=0,
        ) as worker:
            assert isinstance(worker.vision, MockVisionScript)
            worker.vision.simulated_outcomes["minus_button"] = 0
            res = worker.run_farm_state_machine()
            self.assertEqual(res["final_state"], "stop")
            self.assertEqual(res["dispatched_marches"], 0)
            search_step = next(s for s in res["steps"] if s["from_state"] == "search_node")
            minus_clicks = [c for c in search_step["clicks"] if c["icon_key"] == "minus_button"]
            self.assertEqual(len(minus_clicks), 1)
            self.assertFalse(minus_clicks[0]["clicked"])

    def test_07_profile_hot_reload_syncs_adb_port_and_halt(self) -> None:
        """Verifies editing `adb_port` in profile JSON updates BotWorker, ADB, logger, and halt check."""
        temp_path = os.path.join(self.base_dir, "profiles", "bot_5561.json")
        with open(temp_path, "w", encoding="utf-8") as tf:
            json.dump({"adb_port": "5561", "target_resource": "food", "max_marches": "3/3"}, tf)

        with BotWorker(
            profile_path=temp_path,
            base_dir=self.base_dir,
            mock_mode=True,
            spawn_new_cmd=False,
            scenario="happy_path",
        ) as worker:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump({"adb_port": "5563", "target_resource": "gold", "max_marches": "4/4"}, f)

            res = worker.run_farm_state_machine()
            self.assertEqual(worker.adb_port, "5563")
            self.assertEqual(worker.adb.adb_port, "5563")
            self.assertEqual(worker.cmd_logger.adb_port, "5563")
            self.assertEqual(res["dispatched_marches"], 1)

            worker.ipc.write_stop_command(worker.profile_name, "5563")
            self.assertTrue(worker.halt_requested())
            worker.ipc.clear_stop_command(worker.profile_name)

    def test_08_cli_commands_and_dashboard_live_api(self) -> None:
        """Verifies `bot_cli` find-then-click and live `dashboard/server.py` HTTP endpoints."""
        with patch.object(bot_cli, "BASE_DIR", self.base_dir):
            found = bot_cli.find_and_click("5557", "gather_button", mock_mode=True)
            self.assertTrue(found["vision_found"])
            self.assertTrue(found["clicked"])

            not_found = bot_cli.find_and_click("5557", "gather_button", threshold=1.05, mock_mode=True)
            self.assertFalse(not_found["vision_found"])
            self.assertFalse(not_found["clicked"])
            self.assertEqual(not_found["times_clicked"], 0)

        server = create_dashboard_server(
            host="127.0.0.1", port=0, mock_mode=True, base_dir=self.base_dir
        )
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/api/status") as resp:
                status_data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(status_data["mock_mode"])
            self.assertGreaterEqual(len(status_data["bots"]), 1)

            with urlopen(f"http://127.0.0.1:{port}/api/state-machine") as resp:
                sm_data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(sm_data["initial_state"], "check_profile")

            req = Request(
                f"http://127.0.0.1:{port}/api/run",
                data=json.dumps(
                    {
                        "command": "farm_state_machine",
                        "profile_name": "bot_5557",
                        "scenario": "happy_path",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req) as resp:
                run_data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(run_data["status"], "ok")
            self.assertEqual(run_data["results"][0]["dispatched_marches"], 1)
        finally:
            server.shutdown()
            server.server_close()
            t.join(timeout=2.0)

    def test_09_master_launcher_runs_all_profiles(self) -> None:
        """Verifies MasterLauncher runs all profiles cleanly without errors."""
        launcher = MasterLauncher(
            profiles_dir=os.path.join(self.base_dir, "profiles"),
            mock_mode=True,
        )
        launcher.base_dir = self.base_dir
        results = launcher.run_state_machine(scenario="happy_path", spawn_new_cmd=False)
        self.assertEqual(len(results), len(launcher.load_all_profiles()))
        for r in results:
            self.assertEqual(r["final_state"], "check_march_capacity")
            self.assertEqual(r["dispatched_marches"], 1)

    def test_10_real_screenshot_alpha_masked_3_of_3_detection(self) -> None:
        """Verifies alpha-masked BGR matching finds `3/3` (`max_march3`) on the real screenshot without false positives."""
        real_shot = os.path.join(self.repo_root, "screenshots", "latest_5557.png")
        frame = cv2.imread(real_shot, cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame, "Expected real 960x540 screenshot in screenshots/latest_5557.png")

        vision = VisionScript(
            icons_dir=os.path.join(self.base_dir, "assets", "icons"),
            screenshots_dir=os.path.join(self.base_dir, "screenshots"),
            threshold=0.85,
        )
        adb = MockADBClient("5557")

        # 3/3 icon must be found via both singular and plural keys
        r3 = vision.look_for_icon(adb, "max_march3", frame=frame)
        self.assertEqual(r3.status, VisionStatus.FOUND)
        self.assertGreaterEqual(r3.confidence, 0.98)

        r3_plural = vision.look_for_icon(adb, "max_marches3", frame=frame)
        self.assertEqual(r3_plural.status, VisionStatus.FOUND)
        self.assertEqual(r3_plural.coords, r3.coords)

        # ROI matching should return identical full-screen coordinates
        r3_roi = vision.look_for_icon(adb, "max_march3", frame=frame, roi=(850, 50, 110, 120))
        self.assertEqual(r3_roi.status, VisionStatus.FOUND)
        self.assertEqual(r3_roi.coords, r3.coords)

        # 2/2 must NOT false-match on a 3/3 screen
        r2 = vision.look_for_icon(adb, "max_march2", frame=frame)
        self.assertEqual(r2.status, VisionStatus.NOT_FOUND)

        # World Map UI icons present on screen
        self.assertEqual(vision.look_for_icon(adb, "city_button", frame=frame).status, VisionStatus.FOUND)
        self.assertEqual(vision.look_for_icon(adb, "find_button", frame=frame).status, VisionStatus.FOUND)

        # minus_button is NOT on the World Map (must not grayscale false-match)
        self.assertEqual(vision.look_for_icon(adb, "minus_button", frame=frame).status, VisionStatus.NOT_FOUND)

    def test_11_clicking_verifies_adb_tap_failure(self) -> None:
        """Confirms ClickingScript reports clicked=False when ADB returns a non-zero exit code."""
        adb = _FakeADB(fail_on_tap=True)
        clicking = ClickingScript(adb, _FakeVision(VisionStatus.FOUND, coords=(100, 100)), jitter_px=0)
        res = clicking.find_and_click_icon("gather_button", times=2)
        self.assertTrue(res.vision_found)
        self.assertFalse(res.clicked)
        self.assertEqual(res.times_clicked, 0)
        self.assertEqual(res.vision_status, VisionStatus.CAPTURE_ERROR)

    def test_12_single_cycle_clears_script_running_and_midloop_reload(self) -> None:
        """Verifies single-cycle runs clear `script_running` and `check_march_capacity` reloads profile edits."""
        with BotWorker(
            profile_path=self.profile_path,
            base_dir=self.base_dir,
            mock_mode=True,
            spawn_new_cmd=False,
            scenario="happy_path",
        ) as worker:
            worker.run_farm_state_machine()
            persisted = worker.ipc.read_worker_state(worker.profile_name)
            self.assertIsNotNone(persisted)
            assert persisted is not None
            self.assertFalse(persisted["script_running"])

            # Edit profile between marches (worker is now in check_march_capacity)
            with open(self.profile_path, "w", encoding="utf-8") as f:
                json.dump({"adb_port": "5557", "target_resource": "food", "max_marches": "2/2"}, f)
            outcome = worker.actions.handle_check_march_capacity()
            self.assertEqual(outcome.details.get("icon_key"), "max_march2")

    def test_13_cli_mock_missing_template_and_safe_halt_matching(self) -> None:
        """Verifies `--mock` CLI reports missing templates honestly and halt matcher avoids unrelated shells."""
        with patch.object(bot_cli, "BASE_DIR", self.base_dir):
            res = bot_cli.find_image("5557", "max_march4", mock_mode=True)
            self.assertEqual(res["status"], "template_missing")
            self.assertFalse(res["found"])

        self.assertTrue(
            bot_cli._is_target_worker_cmdline(
                "python3 core/bot_worker.py --profile profiles/bot_5557.json", "5557", "bot_5557"
            )
        )
        self.assertTrue(
            bot_cli._is_target_worker_cmdline(
                "python master_launcher.py --profile bot_5557", "5557", "bot_5557"
            )
        )
        self.assertFalse(
            bot_cli._is_target_worker_cmdline(
                "bash -c 'python3 core/bot_worker.py --profile profiles/bot_5557.json'", "5557", "bot_5557"
            )
        )
        self.assertFalse(
            bot_cli._is_target_worker_cmdline(
                "python3 core/bot_worker.py --profile profiles/bot_5557.json", "555", "bot_555"
            )
        )

    def test_14_dashboard_security_validation_and_async_jobs(self) -> None:
        """Verifies `/api/profile` rejects path traversal & invalid fields and `/api/run` supports async jobs."""
        server = create_dashboard_server(
            host="127.0.0.1", port=0, mock_mode=True, base_dir=self.base_dir
        )
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            # Path traversal must be rejected with HTTP 400
            bad_req = Request(
                f"http://127.0.0.1:{port}/api/profile",
                data=json.dumps(
                    {
                        "profile_name": "../state_machines/farm_state_machine",
                        "settings": {"target_resource": "food"},
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(bad_req)
            self.assertEqual(ctx.exception.code, 400)

            # Invalid field value must be rejected with HTTP 400
            bad_val = Request(
                f"http://127.0.0.1:{port}/api/profile",
                data=json.dumps(
                    {
                        "profile_name": "bot_5557",
                        "settings": {"target_resource": "invalid_rss"},
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx2:
                urlopen(bad_val)
            self.assertEqual(ctx2.exception.code, 400)

            # Valid update including minus_clicks
            ok_req = Request(
                f"http://127.0.0.1:{port}/api/profile",
                data=json.dumps(
                    {
                        "profile_name": "bot_5557",
                        "settings": {"minus_clicks": 6, "max_marches": "3/3"},
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(ok_req) as resp:
                updated = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(updated["settings"]["minus_clicks"], 6)

            # Non-blocking async run + job polling
            async_req = Request(
                f"http://127.0.0.1:{port}/api/run",
                data=json.dumps(
                    {
                        "command": "farm_state_machine",
                        "profile_name": "bot_5557",
                        "scenario": "happy_path",
                        "async": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(async_req) as resp:
                self.assertEqual(resp.status, 202)
                accepted = json.loads(resp.read().decode("utf-8"))
            job_id = accepted["job_id"]

            job_data = {}
            for _ in range(50):
                with urlopen(f"http://127.0.0.1:{port}/api/jobs/{job_id}") as resp:
                    job_data = json.loads(resp.read().decode("utf-8"))
                if job_data["status"] != "running":
                    break
                time.sleep(0.05)
            self.assertEqual(job_data["status"], "completed")
            self.assertEqual(job_data["results"][0]["dispatched_marches"], 1)
        finally:
            server.shutdown()
            server.server_close()
            t.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
