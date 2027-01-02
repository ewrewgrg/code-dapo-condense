#!/usr/bin/env python3
"""Multi-turn Code-DAPO Evaluator & Rollout Collector (OpenAI-compatible vLLM).

Runs multi-turn iterative self-debugging:
  Turn 1..K: model writes Python code -> sandbox executes public tests & returns exact
  Traceback / mismatch -> if public tests pass (or on final turn), auto-submits or model
  can refine; supports both `raw` and `condensed` (Observation Condensation) history modes.

Computes 100% deterministic execution metrics:
  - Hidden Pass@1 (overall + easy/medium/hard)
  - Turn-1 -> Turn-K Recovery Rate
  - Public-to-Hidden Overfit Gap
  - 5-Class Execution Failure Taxonomy
  - Context Character/Token Savings Ratio
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
import time
from pathlib import Path
from typing import Any
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from code_dapo.env_server import CodeDebugSession, extract_python_code


SYSTEM_PROMPT = """You are an expert Python competitive programming and software engineering agent.
You solve coding problems iteratively using execution feedback:
- Output your complete, self-contained Python 3 solution inside a single ```python ... ``` code block.
- On the first turn, write your best solution. We will run it on the public test cases and show you the exact output or Traceback.
- If any test fails, inspect the error carefully, fix the bug or edge case, and output the revised complete Python 3 solution inside ```python ... ```.
- Do NOT hardcode public test cases; handle all general inputs and edge cases within time limits."""


SYSTEM_PROMPT_BUDGET = (
    SYSTEM_PROMPT
    + "\n- Keep your reasoning concise and well-structured (target <= 3000 tokens per turn) "
    "so you always finish outputting the complete ```python ... ``` code block within budget."
)


def call_vllm(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 3072,
    timeout: int = 180,
    enable_thinking: bool = False,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    norm_msgs = [
        {"role": ("user" if m["role"] == "tool" else m["role"]), "content": m["content"]}
        for m in messages
    ]
    payload = {
        "model": model,
        "messages": norm_msgs,
        "temperature": temperature,
        "top_p": 0.95 if temperature > 0 else 1.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    return str(raw["choices"][0]["message"].get("content") or "")


def run_single_episode(
    task: dict[str, Any],
    *,
    base_url: str,
    model: str,
    max_turns: int = 5,
    context_mode: str = "condensed",
    keep_recent: int = 2,
    temperature: float = 0.0,
    attempt_idx: int = 0,
    mock: bool = False,
    anti_loop: bool = False,
    reward_mode: str = "outcome",
    enable_thinking: bool = False,
    max_tokens: int = 3072,
    adaptive_temp_on_reject: float = 0.0,
    dual_mode: bool = False,
    budget_prompt: bool = False,
) -> dict[str, Any]:
    sess = CodeDebugSession(
        task,
        max_turns=max_turns,
        context_mode=context_mode,
        keep_recent=keep_recent,
        anti_loop=anti_loop,
        reward_mode=reward_mode,
    )
    transcript: list[dict[str, str]] = []
    last_code = ""
    last_rejected = False
    cur_thinking = bool(enable_thinking or dual_mode)
    dual_mode_fallback_used = False
    sys_prompt = SYSTEM_PROMPT_BUDGET if budget_prompt else SYSTEM_PROMPT

    for turn in range(1, max_turns + 1):
        msgs, _ = sess.build_messages(sys_prompt)
        if mock:
            reply = "```python\nprint(0)\n```"
        else:
            turn_temp = adaptive_temp_on_reject if (last_rejected and adaptive_temp_on_reject > 0) else temperature
            turn_max_tok = max_tokens if cur_thinking else min(max_tokens, 3072)
            try:
                reply = call_vllm(
                    msgs,
                    base_url=base_url,
                    model=model,
                    temperature=turn_temp,
                    max_tokens=turn_max_tok,
                    enable_thinking=cur_thinking,
                )
            except Exception as exc:
                transcript.append({"role": "error", "content": str(exc)})
                break

        transcript.append({"role": "assistant", "content": reply, "thinking_mode": cur_thinking})
        code = extract_python_code(reply)
        if not code:
            if dual_mode and cur_thinking and turn < max_turns:
                # Dual-Mode Budget Fallback: Thinking hit token limit without code ->
                # switch to fast Non-Thinking execution-feedback mode on next turn!
                cur_thinking = False
                dual_mode_fallback_used = True
                transcript.append({
                    "role": "tool",
                    "content": "[Budget Fallback] Thinking exceeded budget without outputting code. Switching to direct coding mode: output your complete ```python ... ``` solution immediately.",
                })
                continue
            sess.finish_without_submit()
            break
        last_code = code

        if task.get("test_type") == "unittest":
            # BigCodeBench has single hidden unittest suite -> direct submit
            sess.step("submit_code", code=code)
            break

        # Run public tests first
        res = sess.step("run_public_tests", code=code)
        obs = str(res["observation"])
        last_rejected = "[NO-OP EDIT REJECTED]" in obs
        transcript.append({"role": "tool", "content": obs})

        if sess.last_public_passed or turn == max_turns - 1:
            # Submit on public pass or last available turn
            sess.step("submit_code", code=last_code)
            break

    if not sess.done:
        if last_code:
            sess.step("submit_code", code=last_code)
        else:
            sess.finish_without_submit()

    sm = sess.summary()
    sm["attempt_idx"] = attempt_idx
    sm["final_code"] = last_code
    sm["dual_mode_fallback_used"] = dual_mode_fallback_used
    sm["transcript"] = transcript
    return sm


def summarize_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(episodes)
    if not n:
        return {"total": 0}
    mean = lambda vals: round(sum(vals) / len(vals), 2) if vals else 0.0

    by_diff: dict[str, list[bool]] = defaultdict(list)
    for e in episodes:
        by_diff[str(e.get("difficulty") or "unknown")].append(bool(e["hidden_passed"]))

    t1_failed = [e for e in episodes if e.get("turn1_public_passed") is False]
    recovered = [e for e in t1_failed if e.get("recovered_from_error")]
    t1_fail_noop = [e for e in t1_failed if int(e.get("noop_edit_count", 0)) > 0]
    t1_fail_exact_dup = [e for e in t1_failed if int(e.get("exact_dup_count", 0)) > 0]
    pub_passed = [e for e in episodes if e.get("submitted") and (e.get("hidden_passed") or e.get("public_hidden_overfit_gap"))]
    overfit = [e for e in episodes if e.get("public_hidden_overfit_gap")]
    cats = Counter(str(e.get("failure_category") or "unknown") for e in episodes)

    return {
        "total": n,
        "hidden_pass_count": sum(1 for e in episodes if e["hidden_passed"]),
        "hidden_pass_rate_pct": mean([100.0 if e["hidden_passed"] else 0.0 for e in episodes]),
        "by_difficulty_pass_pct": {k: mean([100.0 if x else 0.0 for x in v]) for k, v in sorted(by_diff.items())},
        "turn1_fail_count": len(t1_failed),
        "recovered_count": len(recovered),
        "turn1_to_k_recovery_rate_pct": round(100.0 * len(recovered) / max(len(t1_failed), 1), 2),
        "turn1_fail_noop_edit_rate_pct": round(100.0 * len(t1_fail_noop) / max(len(t1_failed), 1), 2),
        "turn1_fail_exact_dup_rate_pct": round(100.0 * len(t1_fail_exact_dup) / max(len(t1_failed), 1), 2),
        "avg_noop_edits": round(sum(int(e.get("noop_edit_count", 0)) for e in episodes) / n, 2),
        "public_hidden_overfit_count": len(overfit),
        "public_hidden_overfit_gap_pct": round(100.0 * len(overfit) / max(len(pub_passed), 1), 2),
        "avg_turns": round(sum(e["num_turns"] for e in episodes) / n, 2),
        "dual_mode_fallback_count": sum(1 for e in episodes if e.get("dual_mode_fallback_used")),
        "dual_mode_fallback_rate_pct": round(100.0 * sum(1 for e in episodes if e.get("dual_mode_fallback_used")) / n, 2),
        "avg_context_chars_saved_pct": mean([e["context_stats"]["chars_saved_pct"] for e in episodes]),
        "failure_counts": dict(cats),
        "failure_rates_pct": {k: round(100.0 * v / n, 2) for k, v in cats.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate or collect multi-turn Code-DAPO episodes")
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path, required=True)
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="code-agent")
    ap.add_argument("--max-turns", type=int, default=5)
    ap.add_argument("--context-mode", choices=["raw", "condensed"], default="condensed")
    ap.add_argument("--keep-recent", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--pass-k", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--anti-loop", action="store_true")
    ap.add_argument("--reward-mode", choices=["outcome", "anti_loop_progress"], default="outcome")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--adaptive-temp-on-reject", type=float, default=0.0)
    ap.add_argument("--dual-mode", action="store_true")
    ap.add_argument("--budget-prompt", action="store_true")
    args = ap.parse_args()

    tasks = [json.loads(l) for l in args.tasks.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        tasks = tasks[: args.limit]

    jobs = [(t, k) for t in tasks for k in range(args.pass_k)]
    results: list[dict[str, Any]] = []
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [
            ex.submit(
                run_single_episode,
                t,
                base_url=args.llm_base_url,
                model=args.model,
                max_turns=args.max_turns,
                context_mode=args.context_mode,
                keep_recent=args.keep_recent,
                temperature=args.temperature,
                attempt_idx=k,
                mock=args.mock,
                anti_loop=args.anti_loop,
                reward_mode=args.reward_mode,
                enable_thinking=args.enable_thinking,
                max_tokens=args.max_tokens,
                adaptive_temp_on_reject=args.adaptive_temp_on_reject,
                dual_mode=args.dual_mode,
                budget_prompt=args.budget_prompt,
            )
            for t, k in jobs
        ]
        for idx, f in enumerate(as_completed(futs), 1):
            results.append(f.result())
            if idx % 20 == 0 or idx == len(jobs):
                print(f"[eval_code_dapo] {idx}/{len(jobs)} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")
    summary = summarize_episodes(results)
    summary["context_mode"] = args.context_mode
    summary["max_turns"] = args.max_turns
    summary["pass_k"] = args.pass_k
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
