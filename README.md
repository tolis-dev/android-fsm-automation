# Rise of Kingdoms (960x540) - Domain-Level `farm_state_machine` Bot Framework

This project automates lowest-tier resource farming in Rise of Kingdoms running
in LDPlayer instances. It supports real ADB execution and isolated offline mock
scenarios for development and automated testing.

## Requirements

- Python 3.10 or newer
- An LDPlayer instance reachable through ADB for real execution
- A 960x540 emulator display; screenshots are resized to this working size
- Dependencies from `requirements.txt` (`opencv-python`, `numpy`)

Install dependencies with:

```text
python -m pip install -r requirements.txt
```

## Folder Architecture

```text
pyproject.toml                 Package metadata and clean import configuration
SETUP_AND_COMMANDS.txt         Quick-reference setup guide and CMD command list
master_launcher.py             Concurrent multi-bot launcher (one thread per profile)
core/bot_worker.py             Compose one bot worker and run its domain state machine
modules/farm_actions.py        Domain-level state handlers (strict find-then-click + retries)
state_machines/                Validated domain-level FSM runner and JSON state graph
scripts/
  adb_client.py                Production ADB communication wrapper
  vision.py                    OpenCV matching with VisionStatus enum, template cache, frame reuse
  clicking.py                  Strict find-then-click with burst interval + settle wait
  cmd_logger.py                Per-bot CMD log stream, failure banners, and optional Windows tail window
  profile_ipc.py               Centralized ProfileStore and atomic IPCStore
  env_setup.py                 Centralized OpenMP/BLAS/OpenCV thread configuration
  mock_runtime.py              Isolated offline MockADBClient, MockVisionScript, and scenarios
icon_registry.py               Single runtime source of truth for icon filenames and paths
profiles/                      Per-bot ADB, resource, and march settings (default max_marches: 3/3)
assets/icons/                  Cropped 960x540 icon templates used by OpenCV matching
screenshots/                   Latest normalized 960x540 emulator screenshots per ADB port
logs/                          Per-bot live CMD tracker logs
ipc/                           Atomic file-based IPC stop commands and worker state snapshots
bot_cli.py                     Screenshot, find, find-and-click, and halt CLI commands
dashboard/                     Local ThreadingHTTPServer backend and live API-connected UI
docs/                          Draw.io state-machine diagram and PNG reference
tests/                         Automated pipeline, food-farming loop, and API verification tests
```

## Domain-Level State Machine (`farm_state_machine`)

The bot uses a validated 8-state domain FSM defined in `state_machines/farm_state_machine.json`:

1. `check_profile`: Reloads the bot profile JSON, syncs `adb_port` updates, and verifies ADB connectivity.
2. `check_march_capacity`: Checks the profile's max-march icon (e.g., `max_march3` for `"3/3"`). Capture/template errors route directly to `error_recovery` rather than being misread as a free march.
3. `ensure_world_map`: Checks `city_button` and `map_button` on a single captured frame and switches to World Map with a bounded retry limit.
4. `search_node`: Opens Find, selects the profile's `target_resource` (e.g., `food` -> `rss_food`), clicks `minus_button` 5 times to select the lowest tier, clicks `search_button`, and verifies `gather_button` (node ownership is ignored).
5. `dispatch_march`: Executes `gather_button` -> `new_troop_button` -> `march_button` via strict find-then-click and loops back to `check_march_capacity`.
6. `wait_cooldown`: Sleeps 15 +/- 10 minutes (5–25 min) in interruptible 0.5-second increments before returning to `check_profile`.
7. `error_recovery`: Prints a prominent `LAST FAILURE REASON` callout banner on the CMD screen and either retries transient UI misses or halts cleanly in `stop`.
8. `stop`: Terminal halted state.

## Icon And Strict "Find Then Click" Policy

`icon_registry.py` is the single runtime source for logical icon names and PNG
filenames in `assets/icons/`. No static fallback coordinates exist anywhere in
the codebase.

Every click strictly follows **find then click**:
1. Capture (or reuse within the same step) a normalized `960x540` frame.
2. Match the cached grayscale template via OpenCV (`cv2.matchTemplate`).
3. Tap the matched center coordinates only when `status == VisionStatus.FOUND`.
4. For multi-tap bursts (e.g., 5x `-`), tap at `0.08s` intervals and apply the
   2.0-second UI settle wait once after the burst completes.

## Profiles

Profiles are JSON files in `profiles/`:

- `adb_port`: emulator ADB port or serial
- `target_resource`: `food`, `wood`, `stone`, or `gold`
- `max_marches`: capacity such as `"3/3"` (default)
- `minus_clicks` (optional, default `5`): number of `-` taps to select the lowest tier

## Running & Testing

See `SETUP_AND_COMMANDS.txt` for the full setup and CMD command reference, or run:

```text
python -m unittest discover -s tests -v
python core/bot_worker.py --profile profiles/bot_5557.json --mock --scenario happy_path --once
python core/bot_worker.py --profile profiles/bot_5557.json --once
python dashboard/server.py --mock
```
