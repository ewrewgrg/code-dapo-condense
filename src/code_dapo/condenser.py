#!/usr/bin/env python3
"""Observation Condensation for Multi-Turn Coding Agents (OpenHands / SWE-Agent inspired).

Compares:
  - mode="raw": keep full multi-turn code drafts + full tracebacks
  - mode="condensed": keep problem statement + latest full code + recent `keep_recent`
    full observations, folding older turns into 1-line structured diagnostic summaries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class TurnRecord:
    turn_index: int
    tool_name: str
    code: str
    observation: str
    status: str
    passed_count: int = 0
    total_count: int = 0


def summarize_old_turn(rec: TurnRecord) -> str:
    first_err = ""
    for line in rec.observation.splitlines():
        s = line.strip()
        if any(k in s for k in ("Error", "Exception", "Timeout", "Wrong", "Expected", "FAIL")):
            first_err = s[:120]
            break
    if not first_err:
        first_err = rec.observation.strip().replace("\n", " ")[:120]
    code_lines = len(rec.code.splitlines()) if rec.code else 0
    return (
        f"[Turn {rec.turn_index} folded] tool={rec.tool_name} status={rec.status} "
        f"({rec.passed_count}/{rec.total_count}) code_lines={code_lines} | {first_err}"
    )


def build_context_messages(
    problem_prompt: str,
    history: list[TurnRecord],
    *,
    mode: str = "condensed",
    keep_recent: int = 2,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build multi-turn chat messages and return context-size stats for A/B ablation."""
    messages: list[dict[str, str]] = [{"role": "user", "content": problem_prompt}]

    raw_chars = len(problem_prompt)
    for rec in history:
        raw_chars += len(rec.code) + len(rec.observation)

    n = len(history)
    folded_turns = 0
    for idx, rec in enumerate(history):
        is_recent = (idx >= n - keep_recent)
        if mode == "raw" or is_recent:
            messages.append({"role": "assistant", "content": f"```python\n{rec.code}\n```"})
            messages.append({"role": "tool", "content": rec.observation})
        else:
            folded_turns += 1
            messages.append({"role": "user", "content": summarize_old_turn(rec)})

    visible_chars = sum(len(m["content"]) for m in messages)
    stats = {
        "mode": mode,
        "num_turns": n,
        "folded_turns": folded_turns,
        "raw_chars": raw_chars,
        "visible_chars": visible_chars,
        "compression_ratio": round(visible_chars / max(raw_chars, 1), 4),
        "chars_saved_pct": round(100.0 * max(0, raw_chars - visible_chars) / max(raw_chars, 1), 2),
    }
    return messages, stats
