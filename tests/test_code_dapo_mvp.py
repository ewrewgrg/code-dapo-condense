#!/usr/bin/env python3
"""Local MVP self-test covering 5 core scenarios of Code-DAPO-Condense (0 Docker)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from code_dapo.env_server import CodeDebugSession
from code_dapo.condenser import build_context_messages


SAMPLE_TASK = {
    "task_id": "lcb_demo_001",
    "prompt": "Read an integer N from stdin and print N * 2 (handle negative and zero).",
    "public_tests": [
        {"input": "3\n", "output": "6\n"},
        {"input": "5\n", "output": "10\n"},
    ],
    "hidden_tests": [
        {"input": "3\n", "output": "6\n"},
        {"input": "0\n", "output": "0\n"},
        {"input": "-7\n", "output": "-14\n"},
        {"input": "1000000\n", "output": "2000000\n"},
    ],
}


class TestCodeDAPOMVP(unittest.TestCase):
    def test_1_first_turn_pass(self) -> None:
        s = CodeDebugSession(SAMPLE_TASK)
        s.step("submit_code", code="n = int(input())\nprint(n * 2)\n")
        sm = s.summary()
        self.assertTrue(sm["hidden_passed"])
        self.assertFalse(sm["recovered_from_error"])
        self.assertFalse(sm["public_hidden_overfit_gap"])
        self.assertEqual(sm["final_reward"], 1.0)

    def test_2_multi_turn_error_recovery(self) -> None:
        s = CodeDebugSession(SAMPLE_TASK)
        r1 = s.step("run_public_tests", code="n = input()\nprint(n * 2)\n")  # string repeat bug
        self.assertIn("wrong_answer", r1["observation"])
        r2 = s.step("run_public_tests", code="n = int(input())\nprint(n * 2)\n")
        self.assertIn("passed=2/2", r2["observation"])
        s.step("submit_code", code="n = int(input())\nprint(n * 2)\n")
        sm = s.summary()
        self.assertTrue(sm["hidden_passed"])
        self.assertTrue(sm["recovered_from_error"])

    def test_3_public_hidden_overfit_hacking_detected(self) -> None:
        s = CodeDebugSession(SAMPLE_TASK)
        hack_code = "n = int(input())\nprint(6 if n == 3 else 10)\n"
        s.step("run_public_tests", code=hack_code)
        s.step("submit_code", code=hack_code)
        sm = s.summary()
        self.assertFalse(sm["hidden_passed"])
        self.assertTrue(sm["public_hidden_overfit_gap"])
        self.assertEqual(sm["failure_category"], "wrong_answer")

    def test_4_infinite_loop_timeout_killed_cleanly(self) -> None:
        s = CodeDebugSession(SAMPLE_TASK, timeout_sec=1.0)
        r = s.step("run_public_tests", code="while True:\n    pass\n")
        self.assertIn("timeout_or_mle", r["observation"])
        sm = s.finish_without_submit()
        self.assertEqual(sm["final_reward"], -1.0)
        self.assertEqual(sm["failure_category"], "no_submit")

    def test_5_observation_condensation_saves_context_on_long_debug(self) -> None:
        s = CodeDebugSession(SAMPLE_TASK, context_mode="condensed", keep_recent=2)
        pad = "# " + ("long comment line for traceback / draft simulation\n# " * 15)
        for i in range(5):
            s.step("run_public_tests", code=f"{pad}\nn = int(input())\nprint(n + {i})\n")
        _, raw_stats = build_context_messages(SAMPLE_TASK["prompt"], s.history, mode="raw")
        _, cond_stats = build_context_messages(SAMPLE_TASK["prompt"], s.history, mode="condensed", keep_recent=2)
        self.assertEqual(cond_stats["folded_turns"], 3)
        self.assertGreater(cond_stats["chars_saved_pct"], 40.0)
        self.assertLess(cond_stats["visible_chars"], raw_stats["visible_chars"])


if __name__ == "__main__":
    unittest.main()
