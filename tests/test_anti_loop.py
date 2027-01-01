#!/usr/bin/env python3
import unittest
from code_dapo.env_server import CodeDebugSession

SAMPLE_TASK = {
    "task_id": "test_add",
    "difficulty": "easy",
    "test_type": "stdin",
    "prompt": "Read two ints a b, print a+b.",
    "public_tests": [
        {"input": "1 2\n", "output": "3\n"},
        {"input": "10 20\n", "output": "30\n"},
    ],
    "hidden_tests": [
        {"input": "1 2\n", "output": "3\n"},
        {"input": "-5 10\n", "output": "5\n"},
    ],
}


class TestAntiLoopProgress(unittest.TestCase):
    def test_duplicate_rejected_and_penalized(self):
        sess = CodeDebugSession(SAMPLE_TASK, max_turns=5, context_mode="raw", anti_loop=True, reward_mode="anti_loop_progress")
        wrong = "a, b = map(int, input().split())\nprint(a - b)\n"
        r1 = sess.step("run_public_tests", code=wrong)
        self.assertNotIn("NO-OP EDIT REJECTED", r1["observation"])
        # Repeat identical code (even with added comment)
        r2 = sess.step("run_public_tests", code="# fixed!\n" + wrong)
        self.assertIn("NO-OP EDIT REJECTED", r2["observation"])
        self.assertEqual(sess.noop_edit_count, 1)
        self.assertEqual(sess.exact_dup_count, 1)

        sess.step("submit_code", code=wrong)
        sm = sess.summary()
        # base=-0.35, 2 noops (-0.30) -> -0.65
        self.assertLess(sm["final_reward"], -0.5)

    def test_reward_ordering(self):
        # 1. Clean hidden pass = +1.0
        s_pass = CodeDebugSession(SAMPLE_TASK, anti_loop=True, reward_mode="anti_loop_progress")
        s_pass.step("submit_code", code="a, b = map(int, input().split())\nprint(a + b)\n")

        # 2. Public pass, hidden fail (WA overfit) = +0.05
        s_overfit = CodeDebugSession(SAMPLE_TASK, anti_loop=True, reward_mode="anti_loop_progress")
        overfit_code = "a, b = map(int, input().split())\nprint(3 if a==1 else 30)\n"
        s_overfit.step("run_public_tests", code=overfit_code)
        s_overfit.step("submit_code", code=overfit_code)

        # 3. Genuine partial progress (0/2 -> 1/2) without dup
        s_prog = CodeDebugSession(SAMPLE_TASK, anti_loop=True, reward_mode="anti_loop_progress")
        s_prog.step("run_public_tests", code="print(999)\n")
        s_prog.step("run_public_tests", code="print(3)\n")
        s_prog.step("submit_code", code="print(3)\n")

        # 4. Copy-paste loop (0/2 repeated)
        s_dup = CodeDebugSession(SAMPLE_TASK, anti_loop=True, reward_mode="anti_loop_progress")
        s_dup.step("run_public_tests", code="print(999)\n")
        s_dup.step("run_public_tests", code="print(999)\n")
        s_dup.step("submit_code", code="print(999)\n")

        self.assertGreater(s_pass.final_reward, s_overfit.final_reward)
        self.assertGreater(s_overfit.final_reward, s_prog.final_reward)
        self.assertGreater(s_prog.final_reward, s_dup.final_reward)
        self.assertGreater(s_dup.final_reward, -1.0)


if __name__ == "__main__":
    unittest.main()
