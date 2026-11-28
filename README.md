# Android FSM Automation

![Status](https://img.shields.io/badge/status-active%20development-yellow)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/vision-OpenCV-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A multi-instance Android emulator automation framework built with Python, **Finite State Machines (FSM)**, **OpenCV template matching**, **ADB**, and a **local web monitoring dashboard**. Designed to orchestrate parallel emulator instances (LDPlayer) with isolated per-instance profiles, file-based IPC state tracking, and a mock runtime for headless pipeline testing.

> **Project Status:** Active Development (v2.2). Core orchestration, state transitions, vision matching, IPC, and the monitoring dashboard are implemented; additional action modules, template assets, and edge-case bug fixes are actively in progress.

---

## Architecture

Each emulator instance runs as an isolated worker managed by a central launcher and driven by a JSON-configured Finite State Machine:

![State Machine Architecture](docs/farm_state_machine.drawio.png)

### Core Components

| Component | Path | Responsibility |
| :--- | :--- | :--- |
| **Orchestrator & CLI** | `master_launcher.py`, `bot_cli.py` | Launches, coordinates, and controls one or multiple bot instances via CLI. |
| **Worker Loop** | `core/bot_worker.py` | Manages per-instance lifecycle, execution loops, and error recovery. |
| **State Machine** | `state_machines/farm_state_machine.py`, `.json` | Defines deterministic states, transitions, and workflow logic. |
| **Vision & Input** | `scripts/vision.py`, `icon_registry.py`, `scripts/clicking.py` | OpenCV template matching, centralized icon lookup, and randomized/structured ADB input dispatch. |
| **ADB & IPC** | `scripts/adb_client.py`, `scripts/profile_ipc.py` | Emulator communication over ADB (`ppadb`) and inter-process state synchronization per instance. |
| **Monitoring Dashboard** | `dashboard/server.py`, `dashboard/index.html` | Local HTTP dashboard (`http://127.0.0.1:8080`) for real-time status, logs, and live frame inspection. |
| **Mock Runtime & Tests** | `scripts/mock_runtime.py`, `tests/test_pipeline.py` | Simulates emulator frames and ADB interactions to validate state transitions without running an emulator. |

---

## Key Features

### Implemented
* **Multi-Instance Execution:** Runs independent workers mapped to individual emulator ADB ports (`profiles/bot_5555.json`, `bot_5557.json`, `bot_5559.json`).
* **Deterministic State Management:** Decouples workflow rules (`farm_state_machine.json`) from action execution (`modules/farm_actions.py`).
* **Computer Vision Pipeline:** Lightweight OpenCV template matching backed by a centralized `icon_registry.py` rather than heavy OCR overhead.
* **Real-Time Web Dashboard:** Local web UI served by `dashboard/server.py` to monitor active workers, command logs, and runtime state.
* **Headless Testing Pipeline:** Automated tests in `tests/test_pipeline.py` using `scripts/mock_runtime.py` to verify state transitions and actions offline.

### Roadmap & Known Limitations
* Replace placeholder resource icon templates (`rss_wood`, `rss_stone`, `rss_gold`) with verified production assets.
* Expand modular action coverage beyond the primary gathering state machine.
* Harden state-recovery logic for unexpected UI popups, disconnects, and stalled ADB sessions.
* Resolve minor edge-case bugs in multi-instance synchronization and icon detection thresholds.

---

## Project Structure

```text
android-fsm-automation/
├── assets/icons/           # UI template images used by OpenCV matching
├── core/                   # Core bot worker lifecycle logic
├── dashboard/              # Local HTTP monitoring server and frontend UI
├── docs/                   # Architecture diagrams (.drawio / .png) and setup guides
├── modules/                # High-level automated action routines
├── profiles/               # Per-instance ADB port and runtime configuration files
├── scripts/                # ADB client, OpenCV vision, IPC, logging, and mock runtime
├── state_machines/         # FSM definitions and transition handlers
├── tests/                  # Automated pipeline and mock runtime tests
├── bot_cli.py              # Single-instance command-line interface
├── icon_registry.py        # Centralized registry mapping template keys to asset paths
├── master_launcher.py      # Multi-instance process launcher
├── pyproject.toml          # Project metadata and build configuration
└── requirements.txt        # Python dependencies
```

---

## Getting Started

### Prerequisites
* **Python 3.10+**
* **LDPlayer** (or a compatible Android emulator with ADB debugging enabled)
* **ADB** available in your system `PATH`

### Installation

```bash
git clone [https://github.com/tolis-dev/android-fsm-automation.git](https://github.com/tolis-dev/android-fsm-automation.git)
cd android-fsm-automation
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell / CMD)
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Usage

> See [`docs/setup.md`](docs/setup.md) for full environment setup instructions, profile configuration, and detailed