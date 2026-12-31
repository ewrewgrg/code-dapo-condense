#!/usr/bin/env python3
"""Build zero-leakage offline Code-DAPO datasets from LCB-v6, BCB-Hard, and DeepCoder."""
from __future__ import annotations

import base64
from collections import Counter
import hashlib
import json
import pickle
import random
import re
import tarfile
import zlib
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def _fingerprint(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha1(norm[:240].encode("utf-8")).hexdigest()


def _decode_private_tests(raw: str) -> list[dict[str, Any]]:
    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            return obj
    except Exception:
        pass
    try:
        data = pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))))
        obj = json.loads(data) if isinstance(data, str) else data
        if isinstance(obj, list):
            return obj
    except Exception:
        pass
    return []


def _trim_tests(tests: list[dict[str, Any]], max_count: int = 16, max_field_chars: int = 12000) -> list[dict[str, str]]:
    clean: list[dict[str, str]] = []
    for tc in tests:
        if not isinstance(tc, dict):
            continue
        inp = str(tc.get("input", ""))
        out = str(tc.get("output", ""))
        if len(inp) > max_field_chars or len(out) > max_field_chars:
            continue
        clean.append({"input": inp, "output": out})
    if len(clean) <= max_count:
        return clean
    # Deterministic evenly spaced subsample to preserve edge/large cases
    step = len(clean) / max_count
    return [clean[int(i * step)] for i in range(max_count)]


def build_datasets(raw_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_fingerprints: set[str] = set()
    eval_ids: set[str] = set()

    # 1. Frozen Eval Bench 1: LiveCodeBench v6 (175 tasks)
    lcb_eval: list[dict[str, Any]] = []
    for line in (raw_dir / "lcb/test6.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pub = json.loads(row.get("public_test_cases") or "[]")
        priv = _decode_private_tests(row.get("private_test_cases") or "[]")
        ttype = (pub[0].get("testtype") if pub else None) or (priv[0].get("testtype") if priv else "stdin")
        meta = row.get("metadata") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        func_name = str(meta.get("func_name") or "")
        starter = str(row.get("starter_code") or "")
        prompt = str(row.get("question_content") or "").strip()
        if starter:
            prompt = f"{prompt}\n\nStarter code:\n```python\n{starter}\n```"

        pub_clean = _trim_tests(pub, max_count=6)
        hid_clean = _trim_tests(priv, max_count=20)
        if not hid_clean:
            hid_clean = pub_clean
        tid = f"lcb6_{row.get('question_id')}"
        eval_ids.add(str(row.get("question_id") or ""))
        eval_fingerprints.add(_fingerprint(row.get("question_content") or ""))
        lcb_eval.append({
            "task_id": tid,
            "source": "livecodebench_v6",
            "difficulty": str(row.get("difficulty") or "unknown"),
            "contest_date": str(row.get("contest_date") or ""),
            "test_type": "functional" if ttype == "functional" else "stdin",
            "func_name": func_name,
            "prompt": prompt,
            "public_tests": pub_clean,
            "hidden_tests": hid_clean,
        })

    # 2. Frozen Eval Bench 2: BigCodeBench-Hard v0.1.4 (148 tasks)
    bcb_eval: list[dict[str, Any]] = []
    t_bcb = pq.read_table(raw_dir / "bcb/data/v0.1.4-00000-of-00001.parquet")
    for row in t_bcb.to_pylist():
        tid = str(row["task_id"])
        eval_fingerprints.add(_fingerprint(row.get("instruct_prompt") or ""))
        bcb_eval.append({
            "task_id": tid,
            "source": "bigcodebench_hard_v0.1.4",
            "difficulty": "hard",
            "test_type": "unittest",
            "entry_point": str(row.get("entry_point") or ""),
            "libs": list(row.get("libs") or []),
            "prompt": str(row.get("instruct_prompt") or row.get("complete_prompt") or "").strip(),
            "test_code": str(row.get("test") or ""),
        })

    # 3. Training & Val Pool from DeepCoder (strict zero-leakage + >=10 tests filter)
    train_candidates: list[dict[str, Any]] = []
    seen_fp: set[str] = set()
    drop_stats = Counter()

    def _ingest_deepcoder_row(row: dict[str, Any], source: str, idx: int) -> None:
        prob = str(row.get("problem") or "").strip()
        if not prob or len(prob) > 8000:
            drop_stats["bad_prompt_len"] += 1
            return
        fp = _fingerprint(prob)
        if fp in eval_fingerprints:
            drop_stats["leakage_excluded"] += 1
            return
        if fp in seen_fp:
            drop_stats["duplicate"] += 1
            return

        raw_tests = row.get("tests")
        if isinstance(raw_tests, str):
            try:
                tests = json.loads(raw_tests)
            except Exception:
                drop_stats["bad_tests_json"] += 1
                return
        elif isinstance(raw_tests, list):
            tests = raw_tests
        else:
            drop_stats["no_tests"] += 1
            return

        if len(tests) < 10:
            drop_stats["weak_tests_lt10"] += 1
            return

        meta = row.get("metadata") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        first_t = tests[0] if tests and isinstance(tests[0], dict) else {}
        raw_tt = str(first_t.get("testtype") or first_t.get("type") or "stdin")
        is_func = (raw_tt == "functional")
        func_name = str(meta.get("func_name") or "")
        if is_func and not func_name:
            drop_stats["missing_func_name"] += 1
            return

        trimmed = _trim_tests(tests, max_count=18, max_field_chars=10000)
        if len(trimmed) < 8:
            drop_stats["oversized_tests_filtered"] += 1
            return

        starter = str(row.get("starter_code") or "")
        prompt = f"{prob}\n\nStarter code:\n```python\n{starter}\n```" if starter else prob

        seen_fp.add(fp)
        train_candidates.append({
            "task_id": f"{source}_{idx}",
            "source": source,
            "test_type": "functional" if is_func else "stdin",
            "func_name": func_name,
            "total_original_tests": len(tests),
            "prompt": prompt,
            "public_tests": trimmed[:3],
            "hidden_tests": trimmed[3:],
        })

    for shard_i in range(3):
        t = pq.read_table(raw_dir / f"deepcoder/lcbv5/train-0000{shard_i}-of-00011.parquet")
        for idx, r in enumerate(t.to_pylist()):
            _ingest_deepcoder_row(r, f"dc_lcbv5_s{shard_i}", idx)

    t_pi = pq.read_table(raw_dir / "deepcoder/primeintellect/train-00002-of-00005.parquet")
    for idx, r in enumerate(t_pi.to_pylist()):
        _ingest_deepcoder_row(r, "dc_pi_s2", idx)

    rng = random.Random(42)
    rng.shuffle(train_candidates)
    val_pool = train_candidates[:100]
    train_pool = train_candidates[100:]

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "lcb_v6_eval.jsonl", lcb_eval)
    _write_jsonl(out_dir / "bcb_hard_eval.jsonl", bcb_eval)
    _write_jsonl(out_dir / "train_pool.jsonl", train_pool)
    _write_jsonl(out_dir / "val_pool.jsonl", val_pool)

    manifest = {
        "lcb_v6_eval": len(lcb_eval),
        "bcb_hard_eval": len(bcb_eval),
        "train_pool": len(train_pool),
        "val_pool": len(val_pool),
        "train_test_types": dict(Counter(r["test_type"] for r in train_pool)),
        "lcb_v6_difficulties": dict(Counter(r["difficulty"] for r in lcb_eval)),
        "drop_stats": dict(drop_stats),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    tar_path = out_dir / "code_dapo_datasets.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for fn in ("lcb_v6_eval.jsonl", "bcb_hard_eval.jsonl", "train_pool.jsonl", "val_pool.jsonl", "manifest.json"):
            tf.add(out_dir / fn, arcname=fn)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Packed {tar_path} ({tar_path.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    build_datasets(Path("/tmp/code_dapo_raw"), Path("/tmp/code_dapo_data"))
