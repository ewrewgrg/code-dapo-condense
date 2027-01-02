#!/usr/bin/env python3
"""veRL 0.8.0 native BaseTool & AgentLoop adapter for Zero-Docker Multi-Turn Code-DAPO.

Features:
  - CodeBlockToolParser: wraps veRL's ToolParser so models can write natural ```python ... ```
    blocks (no fragile XML tool-call SFT required!) while executing real multi-turn
    public-test feedback loops inside veRL's native ToolAgentLoop.
  - Auto-submit on public-test pass (or final turn) to compute exact hidden-test rewards.
  - Supports `CODE_CONTEXT_MODE=raw|condensed` and `CODE_EARLY_STOP_PENALTY=-1.0`.
"""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from code_dapo.env_server import CodeDebugSession, extract_python_code

try:
    from verl.tools.base_tool import BaseTool
    from verl.tools.schemas import ToolResponse
    from verl.utils.rollout_trace import rollout_trace_op
    from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
    from verl.experimental.agent_loop.tool_parser import FunctionCall
except ImportError:  # pragma: no cover - local unit tests without verl
    class ToolResponse:
        def __init__(self, text=None, image=None, video=None):
            self.text, self.image, self.video = text, image, video

    class BaseTool:
        def __init__(self, config, tool_schema):
            self.config, self.tool_schema = config, tool_schema
            fn = tool_schema.get("function", {}) if isinstance(tool_schema, dict) else tool_schema.function
            self.name = fn.get("name") if isinstance(fn, dict) else fn.name

    def rollout_trace_op(fn):
        return fn

    class AgentState:
        TERMINATED = "TERMINATED"

    class ToolAgentLoop:
        def __init__(self, *args, **kwargs):
            self.tool_parser = None
            self.tokenizer = None

    class FunctionCall:
        def __init__(self, name: str, arguments: str):
            self.name = name
            self.arguments = arguments


_TASK_BANK: dict[str, dict[str, Any]] = {}
_CURRENT_SESSION: ContextVar[CodeDebugSession | None] = ContextVar("code_dapo_session", default=None)


def load_task_bank(jsonl_paths: list[str]) -> dict[str, dict[str, Any]]:
    global _TASK_BANK
    if _TASK_BANK:
        return _TASK_BANK
    bank: dict[str, dict[str, Any]] = {}
    for raw_p in jsonl_paths:
        p = Path(raw_p.strip())
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                bank[str(obj["task_id"])] = obj
    _TASK_BANK = bank
    return _TASK_BANK


class CodeBlockToolParser:
    """Falls back to extracting ```python ... ``` code blocks as native multi-turn tool calls."""

    def __init__(self, base_parser: Any, tokenizer: Any) -> None:
        self.base_parser = base_parser
        self.tokenizer = tokenizer

    @property
    def stop_token_ids(self) -> list[int]:
        return getattr(self.base_parser, "stop_token_ids", []) if self.base_parser else []

    async def extract_tool_calls(self, responses_ids: list[int], tools: Any = None):
        sess = _CURRENT_SESSION.get()
        if sess is not None and sess.done:
            return "", []

        if self.base_parser is not None:
            content, calls = await self.base_parser.extract_tool_calls(responses_ids, tools)
            if calls:
                return content, calls

        text = self.tokenizer.decode(responses_ids, skip_special_tokens=True) if self.tokenizer is not None else ""
        code = extract_python_code(text)
        if not code:
            return text, []

        # Route to submit_code on final turn, else run_public_tests (which auto-submits on pass!)
        tool_name = "run_public_tests"
        if sess is not None and len(sess.history) >= sess.max_turns - 1:
            tool_name = "submit_code"
        return "", [FunctionCall(name=tool_name, arguments=json.dumps({"code": code}, ensure_ascii=False))]


class CodeSandboxTool(BaseTool):
    """Executes run_public_tests / run_custom_test / submit_code in isolated Python subprocesses."""

    async def create(self, instance_id=None, **kwargs):
        del kwargs
        return instance_id or str(uuid4()), ToolResponse()

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs):
        del instance_id, kwargs
        sess = _CURRENT_SESSION.get()
        if sess is None:
            raise RuntimeError("CodeSandboxTool executed without bound CodeDebugSession")
        if sess.done:
            return ToolResponse(text="Episode already terminated."), 0.0, {"done": True}

        params = parameters if isinstance(parameters, dict) else {}
        res = await asyncio.to_thread(sess.step, self.name, **params)
        obs_text = str(res.get("observation") or "")

        # Auto-submit & grade hidden tests immediately when all public tests pass!
        if self.name == "run_public_tests" and sess.last_public_passed and not sess.done:
            sub_res = await asyncio.to_thread(sess.step, "submit_code", code=str(params.get("code") or ""))
            obs_text = f"{obs_text}\n{sub_res.get('observation', '')}"

        if sess.context_mode == "condensed" and len(obs_text) > 1000:
            obs_text = obs_text[:950] + "\n...[condensed]"
        return ToolResponse(text=obs_text), 0.0, {"done": bool(sess.done)}

    async def release(self, instance_id: str, **kwargs):
        del instance_id, kwargs


class CodeDebugAgentLoop(ToolAgentLoop):
    """veRL 0.8.0 ToolAgentLoop binding per-trajectory isolated Python CodeDebugSession."""

    def __init__(
        self,
        *args,
        task_files: str = "",
        max_turns: int = 5,
        context_mode: str = "condensed",
        early_stop_penalty: float = -1.0,
        timeout_sec: float = 3.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        tf = task_files or os.environ.get("CODE_DAPO_TASK_FILES", "")
        self.task_files = [x for x in tf.split(",") if x.strip()]
        self.max_turns = int(max_turns)
        self.context_mode = str(os.environ.get("CODE_CONTEXT_MODE", context_mode))
        self.early_stop_penalty = float(os.environ.get("CODE_EARLY_STOP_PENALTY", early_stop_penalty))
        self.anti_loop = str(os.environ.get("CODE_ANTI_LOOP", "0")).lower() in ("1", "true", "yes")
        self.reward_mode = str(os.environ.get("CODE_REWARD_MODE", "outcome"))
        self.overlong_soft = str(os.environ.get("CODE_OVERLONG_SOFT_PENALTY", "0")).lower() in ("1", "true", "yes")
        self.max_resp_len = int(os.environ.get("CODE_MAX_RESP_LEN", "14336"))
        self.budget_target_tokens = int(os.environ.get("CODE_BUDGET_TARGET_TOKENS", "3500"))
        self.budget_max_tokens = int(os.environ.get("CODE_BUDGET_MAX_TOKENS", "10000"))
        self.timeout_sec = float(timeout_sec)
        self.tool_parser = CodeBlockToolParser(getattr(self, "tool_parser", None), getattr(self, "tokenizer", None))

    async def run(self, sampling_params: dict[str, Any], **kwargs):
        extra = kwargs.get("extra_info")
        if hasattr(extra, "item"):
            extra = extra.item()
        task_id = str((extra or {}).get("task_id") or "")
        bank = load_task_bank(self.task_files)
        if task_id not in bank:
            raise KeyError(f"task_id={task_id!r} not found in task bank ({len(bank)} tasks)")

        sess = CodeDebugSession(
            bank[task_id],
            max_turns=self.max_turns,
            context_mode=self.context_mode,
            early_stop_penalty=self.early_stop_penalty,
            timeout_sec=self.timeout_sec,
            anti_loop=self.anti_loop,
            reward_mode=("anti_loop_progress" if self.reward_mode == "adaptive_budget" else self.reward_mode),
        )
        token = _CURRENT_SESSION.set(sess)
        try:
            output = await super().run(sampling_params, **kwargs)
            resp_ids = getattr(output, "response_ids", None)
            resp_len = len(resp_ids) if resp_ids is not None else 0
            truncated_overlong = False
            if not sess.done:
                if (self.overlong_soft or self.reward_mode == "adaptive_budget") and resp_len >= max(1024, self.max_resp_len - 64):
                    truncated_overlong = True
                    sess.done = True
                    sess.failure_category = "overlong_truncated"
                    if self.reward_mode == "adaptive_budget":
                        # Stronger budget pressure than -0.15 so model learns to finish inside budget,
                        # while still softer than -1.0 early-stop refusal.
                        sess.final_reward = round(-0.50 + 0.20 * sess.max_public_pass_rate, 4)
                    else:
                        sess.final_reward = round(-0.15 + 0.20 * sess.max_public_pass_rate, 4)
                else:
                    sess.finish_without_submit()
            elif self.reward_mode == "adaptive_budget" and sess.hidden_result and sess.hidden_result.get("passed"):
                # 2026 Adaptive Budget RL: reward concise correct reasoning within target budget
                if resp_len > self.budget_target_tokens:
                    span = max(1, self.budget_max_tokens - self.budget_target_tokens)
                    frac = min(1.0, (resp_len - self.budget_target_tokens) / span)
                    sess.final_reward = round(max(0.70, sess.final_reward - 0.30 * frac), 4)
            sm = sess.summary()
            output.reward_score = float(sm["final_reward"])
            output.extra_fields["code_dapo"] = {
                "task_id": task_id,
                "submitted": sm["submitted"],
                "hidden_passed": sm["hidden_passed"],
                "recovered_from_error": sm["recovered_from_error"],
                "public_hidden_overfit_gap": sm["public_hidden_overfit_gap"],
                "failure_category": sm["failure_category"],
                "num_turns": sm["num_turns"],
                "noop_edit_count": sm["noop_edit_count"],
                "exact_dup_count": sm["exact_dup_count"],
                "truncated_overlong": truncated_overlong,
                "chars_saved_pct": sm["context_stats"]["chars_saved_pct"],
            }
            return output
        finally:
            _CURRENT_SESSION.reset(token)
