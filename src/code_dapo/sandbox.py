#!/usr/bin/env python3
"""Zero-Docker isolated Python code execution sandbox for multi-turn RL & evaluation.

Supports both stdin/stdout (LiveCodeBench / APPS / CodeContests) and function/assert
unit tests (BigCodeBench), with:
  - Process-group isolation (os.setsid + SIGKILL on timeout so `while True` never hangs)
  - Hard CPU/memory resource limits via `resource.setrlimit` (Linux/macOS safe fallback)
  - Deterministic 5-class failure taxonomy:
      passed | syntax_error | runtime_error | wrong_answer | timeout_or_mle
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, asdict
import os
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any


@dataclass
class CaseResult:
    case_index: int
    passed: bool
    status: str  # passed | syntax_error | runtime_error | wrong_answer | timeout_or_mle
    elapsed_ms: int
    stdout: str = ""
    stderr: str = ""
    expected: str = ""


@dataclass
class SuiteResult:
    passed: bool
    passed_count: int
    total_count: int
    pass_rate: float
    primary_status: str
    cases: list[CaseResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "passed_count": self.passed_count,
            "total_count": self.total_count,
            "pass_rate": round(self.pass_rate, 4),
            "primary_status": self.primary_status,
            "cases": [asdict(c) for c in self.cases],
        }


def _check_syntax(code: str) -> str | None:
    try:
        ast.parse(code)
        return None
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"


def _preexec_limits(cpu_seconds: int, mem_mb: int):
    def _apply() -> None:
        os.setsid()
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
            if sys.platform.startswith("linux") and mem_mb > 0:
                mem_bytes = mem_mb * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except Exception:
            pass
    return _apply


def _sandbox_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
    })
    return env


def run_stdin_case(
    code: str,
    stdin_text: str,
    expected_stdout: str | None = None,
    *,
    case_index: int = 0,
    timeout_sec: float = 3.0,
    mem_mb: int = 2048,
) -> CaseResult:
    syn_err = _check_syntax(code)
    if syn_err:
        return CaseResult(case_index=case_index, passed=False, status="syntax_error", elapsed_ms=0, stderr=syn_err)

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="code_dapo_") as td:
        script_path = os.path.join(td, "solution.py")
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(code)

        proc = subprocess.Popen(
            [sys.executable, "-I", script_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=td,
            env=_sandbox_env(),
            preexec_fn=_preexec_limits(max(1, int(timeout_sec) + 1), mem_mb),
        )
        try:
            out, err = proc.communicate(input=stdin_text, timeout=timeout_sec)
            elapsed = int((time.monotonic() - t0) * 1000)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.communicate()
            elapsed = int((time.monotonic() - t0) * 1000)
            return CaseResult(
                case_index=case_index,
                passed=False,
                status="timeout_or_mle",
                elapsed_ms=elapsed,
                stderr=f"TimeoutExpired: exceeded {timeout_sec}s limit",
            )

    if proc.returncode != 0:
        status = "timeout_or_mle" if ("MemoryError" in err or proc.returncode in (-9, 137)) else "runtime_error"
        return CaseResult(
            case_index=case_index,
            passed=False,
            status=status,
            elapsed_ms=elapsed,
            stdout=out[:600],
            stderr=err[-1200:],
        )

    if expected_stdout is None:
        return CaseResult(case_index=case_index, passed=True, status="passed", elapsed_ms=elapsed, stdout=out[:600])

    got_norm = "\n".join(line.rstrip() for line in out.strip().splitlines())
    exp_norm = "\n".join(line.rstrip() for line in expected_stdout.strip().splitlines())
    if got_norm == exp_norm:
        return CaseResult(case_index=case_index, passed=True, status="passed", elapsed_ms=elapsed, stdout=out[:400])
    return CaseResult(
        case_index=case_index,
        passed=False,
        status="wrong_answer",
        elapsed_ms=elapsed,
        stdout=out[:400],
        expected=expected_stdout[:400],
    )


def run_stdin_suite(
    code: str,
    tests: list[dict[str, str]],
    *,
    timeout_sec: float = 3.0,
    mem_mb: int = 512,
    stop_on_syntax: bool = True,
) -> SuiteResult:
    cases: list[CaseResult] = []
    for idx, tc in enumerate(tests):
        res = run_stdin_case(
            code,
            tc.get("input", ""),
            tc.get("output"),
            case_index=idx,
            timeout_sec=timeout_sec,
            mem_mb=mem_mb,
        )
        cases.append(res)
        if stop_on_syntax and res.status == "syntax_error":
            break

    total = len(tests)
    passed_cnt = sum(1 for c in cases if c.passed)
    all_passed = total > 0 and passed_cnt == total
    if all_passed:
        primary = "passed"
    else:
        first_fail = next((c for c in cases if not c.passed), None)
        primary = first_fail.status if first_fail else "wrong_answer"

    return SuiteResult(
        passed=all_passed,
        passed_count=passed_cnt,
        total_count=total,
        pass_rate=(passed_cnt / total) if total else 0.0,
        primary_status=primary,
        cases=cases,
    )


def run_functional_case(
    code: str,
    func_name: str,
    input_text: str,
    expected_output: str,
    *,
    case_index: int = 0,
    timeout_sec: float = 3.0,
    mem_mb: int = 512,
) -> CaseResult:
    """Execute LeetCode-style functional test (LiveCodeBench functional testtype)."""
    syn_err = _check_syntax(code)
    if syn_err:
        return CaseResult(case_index=case_index, passed=False, status="syntax_error", elapsed_ms=0, stderr=syn_err)

    harness = (
        "import json, sys, typing\n"
        "from typing import *\n"
        "from collections import *\n"
        "from itertools import *\n"
        "from functools import *\n"
        "from bisect import *\n"
        "from heapq import *\n"
        "import math\n\n"
        f"{code}\n\n"
        "_raw_in = sys.stdin.read()\n"
        "_args = [json.loads(line) for line in _raw_in.splitlines() if line.strip()]\n"
        f"_fn_name = {func_name!r}\n"
        "if 'Solution' in globals() and hasattr(Solution, _fn_name):\n"
        "    _res = getattr(Solution(), _fn_name)(*_args)\n"
        "elif _fn_name in globals():\n"
        "    _res = globals()[_fn_name](*_args)\n"
        "else:\n"
        "    raise AttributeError(f'Function {_fn_name} not found')\n"
        "print(json.dumps(_res))\n"
    )
    res = run_stdin_case(harness, input_text, None, case_index=case_index, timeout_sec=timeout_sec, mem_mb=mem_mb)
    if not res.passed:
        return res
    try:
        import json
        got_obj = json.loads(res.stdout.strip())
        exp_obj = json.loads(expected_output.strip())
        ok = (got_obj == exp_obj)
    except Exception:
        ok = (res.stdout.strip() == expected_output.strip())
    if ok:
        return CaseResult(case_index=case_index, passed=True, status="passed", elapsed_ms=res.elapsed_ms, stdout=res.stdout[:400])
    return CaseResult(
        case_index=case_index,
        passed=False,
        status="wrong_answer",
        elapsed_ms=res.elapsed_ms,
        stdout=res.stdout[:400],
        expected=expected_output[:400],
    )


def run_unittest_code(
    code: str,
    test_code: str,
    *,
    timeout_sec: float = 15.0,
    mem_mb: int = 0,
) -> SuiteResult:
    """Execute unittest-based test suite (BigCodeBench-Hard)."""
    syn_err = _check_syntax(code)
    if syn_err:
        c = CaseResult(case_index=0, passed=False, status="syntax_error", elapsed_ms=0, stderr=syn_err)
        return SuiteResult(passed=False, passed_count=0, total_count=1, pass_rate=0.0, primary_status="syntax_error", cases=[c])

    combined = f"{code}\n\n{test_code}\n\nif __name__ == '__main__':\n    import unittest\n    unittest.main(verbosity=1)\n"
    c = run_stdin_case(combined, "", None, case_index=0, timeout_sec=timeout_sec, mem_mb=mem_mb)
    if c.passed:
        return SuiteResult(passed=True, passed_count=1, total_count=1, pass_rate=1.0, primary_status="passed", cases=[c])
    # Distinguish AssertionError (wrong_answer) vs RuntimeError/ImportError
    status = c.status
    if status == "runtime_error" and ("AssertionError" in c.stderr or "FAIL:" in c.stderr):
        status = "wrong_answer"
    c.status = status
    return SuiteResult(passed=False, passed_count=0, total_count=1, pass_rate=0.0, primary_status=status, cases=[c])


def run_task_tests(
    code: str,
    task: dict[str, Any],
    *,
    which: str = "public",
    timeout_sec: float = 3.0,
    mem_mb: int = 2048,
) -> SuiteResult:
    """Unified dispatcher for stdin / functional / unittest tasks."""
    ttype = str(task.get("test_type") or "stdin")
    if ttype == "unittest":
        test_code = str(task.get("test_code") or "")
        return run_unittest_code(code, test_code, timeout_sec=max(timeout_sec, 15.0), mem_mb=0)

    tests = task.get("public_tests" if which == "public" else "hidden_tests") or []
    if ttype == "functional":
        func_name = str(task.get("func_name") or "")
        cases = []
        for idx, tc in enumerate(tests):
            r = run_functional_case(
                code, func_name, tc.get("input", ""), tc.get("output", ""),
                case_index=idx, timeout_sec=timeout_sec, mem_mb=mem_mb,
            )
            cases.append(r)
            if r.status == "syntax_error":
                break
        total = len(tests)
        passed_cnt = sum(1 for c in cases if c.passed)
        all_ok = total > 0 and passed_cnt == total
        primary = "passed" if all_ok else next((c.status for c in cases if not c.passed), "wrong_answer")
        return SuiteResult(all_ok, passed_cnt, total, (passed_cnt / total) if total else 0.0, primary, cases)

    return run_stdin_suite(code, tests, timeout_sec=timeout_sec, mem_mb=mem_mb)

