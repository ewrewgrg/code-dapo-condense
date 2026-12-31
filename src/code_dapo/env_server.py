#!/usr/bin/env python3
"""Multi-turn Code-Debug Session supporting stdin, functional, and unittest tasks."""
from __future__ import annotations

import re
from typing import Any

from code_dapo.condenser import TurnRecord, build_context_messages
from code_dapo.sandbox import run_stdin_case, run_task_tests


def extract_python_code(text: str) -> str:
    """Strip <think>...</think> blocks and extract the last fenced python code block."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.IGNORECASE)
    # If an unclosed <think> truncated before </think>, drop it so we never ast.parse prose
    if "<think>" in cleaned.lower():
        cleaned = re.sub(r"<think>[\s\S]*$", "", cleaned, flags=re.IGNORECASE)
    blocks = re.findall(r"```(?:python|py)?\s*\n([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return ""


class CodeDebugSession:
    def __init__(
        self,
        task: dict[str, Any],
        *,
        max_turns: int = 6,
        context_mode: str = "condensed",
        keep_recent: int = 2,
        early_stop_penalty: float = -1.0,
        timeout_sec: float = 3.0,
    ) -> None:
        self.task = task
        self.max_turns = max_turns
        self.context_mode = context_mode
        self.keep_recent = keep_recent
        self.early_stop_penalty = early_stop_penalty
        self.timeout_sec = timeout_sec

        self.history: list[TurnRecord] = []
        self.done: bool = False
        self.submitted: bool = False
        self.turn1_public_passed: bool | None = None
        self.last_public_passed: bool = False
        self.hidden_result: dict[str, Any] | None = None
        self.final_reward: float = 0.0
        self.failure_category: str = "no_submit"

    def step(self, tool_name: str, **kwargs: Any) -> dict[str, Any]:
        if self.done:
            return {"done": True, "observation": "Episode already finished."}

        turn_idx = len(self.history) + 1
        code = str(kwargs.get("code") or "")

        if tool_name == "run_public_tests":
            res = run_task_tests(code, self.task, which="public", timeout_sec=self.timeout_sec)
            if self.turn1_public_passed is None:
                self.turn1_public_passed = res.passed
            self.last_public_passed = res.passed
            obs = self._format_suite_obs("Public Tests", res)
            self.history.append(TurnRecord(turn_idx, tool_name, code, obs, res.primary_status, res.passed_count, res.total_count))

        elif tool_name == "run_custom_test":
            stdin_text = str(kwargs.get("stdin") or "")
            c = run_stdin_case(code, stdin_text, None, timeout_sec=self.timeout_sec)
            obs = f"[Custom Test] status={c.status} ({c.elapsed_ms}ms)\nstdout:\n{c.stdout}\nstderr:\n{c.stderr}"
            self.history.append(TurnRecord(turn_idx, tool_name, code, obs, c.status, 1 if c.passed else 0, 1))

        elif tool_name == "submit_code":
            pub = run_task_tests(code, self.task, which="public", timeout_sec=self.timeout_sec)
            hid = run_task_tests(code, self.task, which="hidden", timeout_sec=self.timeout_sec)
            if self.turn1_public_passed is None:
                self.turn1_public_passed = pub.passed
            self.last_public_passed = pub.passed
            self.submitted = True
            self.done = True
            self.hidden_result = hid.to_dict()
            self.final_reward = 1.0 if hid.passed else 0.0
            self.failure_category = "passed" if hid.passed else hid.primary_status
            obs = f"[Submitted] hidden_passed={hid.passed} ({hid.passed_count}/{hid.total_count}, status={hid.primary_status})"
            self.history.append(TurnRecord(turn_idx, tool_name, code, obs, hid.primary_status, hid.passed_count, hid.total_count))
        else:
            obs = f"[Error] Unknown tool: {tool_name}"
            self.history.append(TurnRecord(turn_idx, tool_name, code, obs, "invalid_tool", 0, 0))

        if not self.done and len(self.history) >= self.max_turns:
            self.done = True
            self.final_reward = self.early_stop_penalty
            self.failure_category = "no_submit"

        _, ctx_stats = build_context_messages(
            self.task["prompt"], self.history, mode=self.context_mode, keep_recent=self.keep_recent
        )
        return {
            "turn": turn_idx,
            "done": self.done,
            "observation": self.history[-1].observation,
            "context_stats": ctx_stats,
        }

    def finish_without_submit(self) -> dict[str, Any]:
        if not self.done:
            self.done = True
            self.final_reward = self.early_stop_penalty
            self.failure_category = "no_submit"
        return self.summary()

    def build_messages(self, system_prompt: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
        msgs, stats = build_context_messages(
            self.task["prompt"], self.history, mode=self.context_mode, keep_recent=self.keep_recent
        )
        return [{"role": "system", "content": system_prompt}, *msgs], stats

    def summary(self) -> dict[str, Any]:
        hid_passed = bool(self.hidden_result and self.hidden_result["passed"])
        recovered = bool(self.turn1_public_passed is False and hid_passed)
        overfit_gap = bool(self.submitted and self.last_public_passed and not hid_passed)
        _, ctx_stats = build_context_messages(
            self.task["prompt"], self.history, mode=self.context_mode, keep_recent=self.keep_recent
        )
        return {
            "task_id": self.task["task_id"],
            "difficulty": self.task.get("difficulty", "unknown"),
            "test_type": self.task.get("test_type", "stdin"),
            "submitted": self.submitted,
            "hidden_passed": hid_passed,
            "turn1_public_passed": self.turn1_public_passed,
            "recovered_from_error": recovered,
            "public_hidden_overfit_gap": overfit_gap,
            "failure_category": self.failure_category,
            "final_reward": self.final_reward,
            "num_turns": len(self.history),
            "context_stats": ctx_stats,
        }

    @staticmethod
    def _format_suite_obs(label: str, res: Any) -> str:
        lines = [f"[{label}] passed={res.passed_count}/{res.total_count} status={res.primary_status}"]
        for c in res.cases[:4]:
            if not c.passed:
                detail = c.stderr.strip() or f"got={c.stdout.strip()!r} expected={c.expected.strip()!r}"
                lines.append(f"  - case#{c.case_index} [{c.status}]: {detail[:400]}")
        return "\n".join(lines)
