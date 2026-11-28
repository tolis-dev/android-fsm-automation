#!/usr/bin/env python3
"""
state_machines/farm_state_machine.py
------------------------------------
Self-contained, strongly typed domain-level state machine runner loaded from
`state_machines/farm_state_machine.json`.

Key guarantees:
1. All transitions are validated against the JSON graph at startup and on every step.
2. Handlers return a typed `StepOutcome` instead of mutating hidden flags.
3. Failures emit a high-visibility `LAST FAILURE REASON` callout banner on the
   CMD log screen via `CmdProcessLogger.log_failure()`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from scripts.cmd_logger import CmdProcessLogger


@dataclass
class StepOutcome:
    """Typed result returned by every domain-state handler."""

    trigger: str
    message: str
    ok: bool = True
    error_reason: Optional[str] = None
    recoverable: bool = True
    clicks: List[Dict[str, Any]] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


class FarmStateMachine:
    """
    Domain-level Finite State Machine for Rise of Kingdoms resource farming.
    Validates the declarative graph from `farm_state_machine.json` at init time
    and executes registered domain handlers step-by-step.
    """

    def __init__(
        self,
        json_config_path: str,
        actions: Any,
        cmd_logger: CmdProcessLogger,
    ) -> None:
        self.json_config_path = os.path.abspath(json_config_path)
        with open(self.json_config_path, "r", encoding="utf-8") as f:
            self.sm_config: Dict[str, Any] = json.load(f)

        self.actions = actions
        self.cmd_logger = cmd_logger

        self.state_meta: Dict[str, Dict[str, Any]] = {
            s["name"]: s for s in self.sm_config["states"]
        }
        self.terminal_states: Set[str] = set(self.sm_config.get("terminal_states", ["stop"]))
        self.initial_state: str = self.sm_config["initial_state"]
        self.state: str = self.initial_state
        self.execution_trace: List[Dict[str, Any]] = []
        self.last_error_reason: Optional[str] = None
        self.last_error_recoverable: bool = True

        # Build validated transition lookup: (source, trigger) -> dest
        self._transitions: Dict[Tuple[str, str], str] = {}
        self._wildcard_transitions: Dict[str, str] = {}
        for t in self.sm_config["transitions"]:
            src = t["source"]
            trig = t["trigger"]
            dst = t["dest"]
            if dst not in self.state_meta:
                raise ValueError(f"Transition '{trig}' targets unknown state '{dst}'")
            if src == "*":
                self._wildcard_transitions[trig] = dst
            else:
                if src not in self.state_meta:
                    raise ValueError(f"Transition '{trig}' originates from unknown state '{src}'")
                self._transitions[(src, trig)] = dst

        if self.initial_state not in self.state_meta:
            raise ValueError(f"Unknown initial_state '{self.initial_state}'")

        # Register domain state handlers
        self.handlers: Dict[str, Callable[[], StepOutcome]] = {
            "check_profile": self.actions.handle_check_profile,
            "check_march_capacity": self.actions.handle_check_march_capacity,
            "ensure_world_map": self.actions.handle_ensure_world_map,
            "search_node": self.actions.handle_search_node,
            "dispatch_march": self.actions.handle_dispatch_march,
            "wait_cooldown": self.actions.handle_wait_cooldown,
            "error_recovery": self._handle_error_recovery,
        }

        # Fail fast if any non-terminal state in JSON lacks a Python handler
        missing_handlers = [
            name
            for name in self.state_meta
            if name not in self.terminal_states and name not in self.handlers
        ]
        if missing_handlers:
            raise ValueError(
                f"Missing handlers for states defined in {self.json_config_path}: {missing_handlers}"
            )

    def _handle_error_recovery(self) -> StepOutcome:
        """Delegates error recovery to `actions.handle_error_recovery` with the exact error context."""
        return self.actions.handle_error_recovery(
            error_reason=self.last_error_reason,
            recoverable=self.last_error_recoverable,
        )

    def _apply_transition(self, trigger: str) -> str:
        """Validates and applies `trigger` from `self.state`, returning the new state."""
        dest = self._transitions.get((self.state, trigger))
        if dest is None:
            dest = self._wildcard_transitions.get(trigger)
        if dest is None:
            raise RuntimeError(
                f"Invalid transition: trigger '{trigger}' is not allowed from state '{self.state}'"
            )
        self.state = dest
        return dest

    def _record_step(
        self,
        from_state: str,
        category: str,
        trigger: Optional[str],
        to_state: str,
        outcome: StepOutcome,
    ) -> Dict[str, Any]:
        """Logs the step, emits a prominent failure banner on error, and appends to `execution_trace`."""
        badge = f"{trigger} -> {to_state}" if trigger else "terminal"
        cmd_line = self.cmd_logger.log_action(
            state_name=from_state,
            category=category,
            action_desc=outcome.message,
            outcome=badge,
        )

        # Print a high-visibility callout on the CMD screen whenever error_recovery handles a failure
        if from_state == "error_recovery" and (outcome.error_reason or self.last_error_reason):
            self.cmd_logger.log_failure(
                state_name=from_state,
                reason=outcome.error_reason or self.last_error_reason or outcome.message,
                fatal=(to_state in self.terminal_states),
            )

        record: Dict[str, Any] = {
            "step_index": len(self.execution_trace) + 1,
            "from_state": from_state,
            "category": category,
            "ok": outcome.ok,
            "trigger_fired": trigger,
            "to_state": to_state,
            "clicks": outcome.clicks,
            "details": outcome.details,
            "error_reason": outcome.error_reason,
            "output": outcome.message,
            "cmd_line": cmd_line,
        }
        self.execution_trace.append(record)
        return record

    def halt(self, reason: str = "Halt signal received.") -> Dict[str, Any]:
        """Transitions cleanly into `stop` via the validated wildcard `halt` trigger."""
        from_state = self.state
        if from_state not in self.terminal_states:
            self._apply_transition("halt")
        outcome = StepOutcome(trigger="halt", message=reason, ok=True)
        return self._record_step(
            from_state=from_state,
            category="terminal",
            trigger="halt",
            to_state=self.state,
            outcome=outcome,
        )

    def step(self) -> Dict[str, Any]:
        """Executes the current domain state handler and advances along the validated transition."""
        current = self.state
        category = self.state_meta.get(current, {}).get("category", "state")

        if current in self.terminal_states:
            outcome = StepOutcome(
                trigger="",
                message=f"State machine is in terminal '{current}' state.",
                ok=True,
            )
            return self._record_step(
                from_state=current,
                category=category,
                trigger=None,
                to_state=current,
                outcome=outcome,
            )

        handler = self.handlers[current]
        outcome = handler()

        # Track failure context explicitly so `error_recovery` never sees stale errors
        if outcome.trigger == "error":
            self.last_error_reason = outcome.error_reason or outcome.message
            self.last_error_recoverable = outcome.recoverable
        elif current != "error_recovery" and outcome.ok:
            self.last_error_reason = None
            self.last_error_recoverable = True

        next_state = self._apply_transition(outcome.trigger)
        return self._record_step(
            from_state=current,
            category=category,
            trigger=outcome.trigger,
            to_state=next_state,
            outcome=outcome,
        )

    def run_cycle(
        self,
        max_steps: int = 25,
        halt_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """
        Executes domain states step-by-step until one full cycle boundary occurs:
        - A march is dispatched (`dispatch_march` -> `check_march_capacity`),
        - A cooldown wait completes (`wait_cooldown` -> `check_profile`),
        - Terminal `stop` state is reached,
        - `halt_check()` returns True, or
        - `max_steps` is reached.
        """
        steps_run: List[Dict[str, Any]] = []

        if self.state in self.terminal_states:
            return {
                "state_machine": "farm_state_machine",
                "final_state": self.state,
                "total_steps_executed": 0,
                "dispatched_marches": self.actions.dispatched_marches,
                "steps": steps_run,
            }

        for _ in range(max_steps):
            if callable(halt_check) and halt_check():
                steps_run.append(self.halt("Halt requested via IPC command."))
                break

            rec = self.step()
            steps_run.append(rec)

            if self.state in self.terminal_states:
                break

            if (
                rec["from_state"] == "dispatch_march"
                and rec["trigger_fired"] == "dispatched"
            ) or (
                rec["from_state"] == "wait_cooldown"
                and rec["trigger_fired"] == "wait_done"
            ):
                break

        return {
            "state_machine": "farm_state_machine",
            "final_state": self.state,
            "total_steps_executed": len(steps_run),
            "dispatched_marches": self.actions.dispatched_marches,
            "steps": steps_run,
        }

    # Alias preserved for backwards compatibility with callers expecting the legacy name
    run_until_march_or_stop = run_cycle
