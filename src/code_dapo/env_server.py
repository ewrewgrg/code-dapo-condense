#!/usr/bin/env python3
"""Multi-turn Code-Debug Session supporting stdin, functional, and unittest tasks."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from code_dapo.condenser import TurnRecord, build_context_messages
from code_dapo.sandbox import run_stdin_case, run_task_tests


def _normalize_code_lines(code: str) -> list[str]:
    """Strip comments and blank lines for semantic no-op edit detection."""
    lines: list[str] = []
    for raw in (code or "").splitlines():
        s = re.sub(r"#.*$", "", raw).strip()
        if s:
            lines.append(re.sub(r"\s+", " ", s))
    return lines


def _code_fingerprint(code: str) -> tuple[str, set[str]]:
    lines = _normalize_code_lines(code)
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]
    return digest, set(lines)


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
        anti_loop: bool = False,
        reward_mode: str = "outcome",
    ) -> None:
        self.task = task
        self.max_turns = max_turns
        self.context_mode = context_mode
        self.keep_recent = keep_recent
        self.early_stop_penalty = early_stop_penalty
        self.timeout_sec = timeout_sec
        self.anti_loop = anti_loop
        self.reward_mode = reward_mode

        self.history: list[TurnRecord] = []
        self.done: bool = False
        self.submitted: bool = False
        self.turn1_public_passed: bool | None = None
        self.turn1_public_pass_rate: float | None = None
        self.max_public_pass_rate: float = 0.0
        self.last_public_passed: bool = False
        self.hidden_result: dict[str, Any] | None = None
        self.final_reward: float = 0.0
        self.failure_category: str = "no_submit"

        self._seen_codes: list[tuple[int, str, str, set[str]]] = []
        self.noop_edit_count: int = 0
        self.exact_dup_count: int = 0

    def _check_duplicate_edit(self, code: str) -> tuple[bool, bool, int, str]:
        """Return (is_noop, is_exact, prev_turn, prev_status)."""
        digest, line_set = _code_fingerprint(code)
        for prev_t, prev_status, prev_digest, prev_lines in self._seen_codes:
            if digest == prev_digest:
                return True, True, prev_t, prev_status
            if line_set and prev_lines:
                union = len(line_set | prev_lines)
                if union > 0 and (len(line_set & prev_lines) / union) >= 0.95:
                    return True, False, prev_t, prev_status
        return False, False, 0, ""

    def _record_code(self, turn_idx: int, status: str, code: str) -> None:
        digest, line_set = _code_fingerprint(code)
        self._seen_codes.append((turn_idx, status, digest, line_set))

    def _compute_submit_reward(self, pub: Any, hid: Any) -> float:
        if self.reward_mode != "anti_loop_progress":
            return 1.0 if hid.passed else 0.0

        noop_pen = min(0.45, 0.15 * self.noop_edit_count)
        if hid.passed:
            return round(1.0 - 0.10 * min(self.noop_edit_count, 3), 4)

        t1_rate = self.turn1_public_pass_rate if self.turn1_public_pass_rate is not None else 0.0
        delta_pub = max(0.0, self.max_public_pass_rate - t1_rate)
        if pub.passed:
            # Public passed but hidden failed: penalize brute-force TLE harder than WA
            base = -0.10 if hid.primary_status == "timeout_or_mle" else 0.05
        else:
            base = -0.35 + 0.30 * self.max_public_pass_rate + 0.15 * delta_pub
        return round(max(-1.0, base - noop_pen), 4)

    def step(self, tool_name: str, **kwargs: Any) -> dict[str, Any]:
        if self.done:
            return {"done": True, "observation": "Episode already finished."}

        turn_idx = len(self.history) + 1
        code = str(kwargs.get("code") or "")

        if tool_name == "run_public_tests":
            is_noop, is_exact, prev_t, prev_st = self._check_duplicate_edit(code)
            if is_noop:
                self.noop_edit_count += 1
                if is_exact:
                    self.exact_dup_count += 1

            res = run_task_tests(code, self.task, which="public", timeout_sec=self.timeout_sec)
            if self.turn1_public_passed is None:
                self.turn1_public_passed = res.passed
                self.turn1_public_pass_rate = res.pass_rate
            self.max_public_pass_rate = max(self.max_public_pass_rate, res.pass_rate)
            self.last_public_passed = res.passed
            if not is_noop:
                self._record_code(turn_idx, res.primary_status, code)

            obs = self._format_suite_obs("Public Tests", res)
            if self.anti_loop and is_noop and not res.passed:
                obs = (
                    f"[NO-OP EDIT REJECTED] Your submitted code is identical/near-identical to Turn {prev_t} "
                    f"(which already failed with {prev_st}). Do NOT paste unchanged code or claim you fixed it "
                    f"without modifying the algorithm/logic. Re-read the failure below and write a genuinely different fix.\n"
                    + obs
                )
            self.history.append(TurnRecord(turn_idx, tool_name, code, obs, res.primary_status, res.passed_count, res.total_count))

        elif tool_name == "run_custom_test":
            stdin_text = str(kwargs.get("stdin") or "")
            c = run_stdin_case(code, stdin_text, None, timeout_sec=self.timeout_sec)
            obs = f"[Custom Test] status={c.status} ({c.elapsed_ms}ms)\nstdout:\n{c.stdout}\nstderr:\n{c.stderr}"
            self.history.append(TurnRecord(turn_idx, tool_name, code, obs, c.status, 1 if c.passed else 0, 1))

        elif tool_name == "submit_code":
            # Count duplicate only if submit_code is a standalone turn (not auto-submit after public pass)
            if not self.last_public_passed:
                is_noop, is_exact, _, _ = self._check_duplicate_edit(code)
                if is_noop:
                    self.noop_edit_count += 1
                    if is_exact:
                        self.exact_dup_count += 1

            pub = run_task_tests(code, self.task, which="public", timeout_sec=self.timeout_sec)
            hid = run_task_tests(code, self.task, which="hidden", timeout_sec=self.timeout_sec)
            if self.turn1_public_passed is None:
                self.turn1_public_passed = pub.passed
                self.turn1_public_pass_rate = pub.pass_rate
            self.max_public_pass_rate = max(self.max_public_pass_rate, pub.pass_rate)
            self.last_public_passed = pub.passed
            self.submitted = True
            self.done = True
            self.hidden_result = hid.to_dict()
            self.final_reward = self._compute_submit_reward(pub, hid)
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
            "noop_edit_count": self.noop_edit_count,
            "exact_dup_count": self.exact_dup_count,
            "max_public_pass_rate": round(self.max_public_pass_rate, 4),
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
