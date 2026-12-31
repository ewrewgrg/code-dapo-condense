#!/usr/bin/env python3
"""Build veRL parquet files from Code-DAPO JSONL task pools (zero external deps beyond pyarrow)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq


RL_SYS = (
    "You are an expert Python coding agent. "
    "Write your complete, self-contained Python 3 solution inside a single ```python ... ``` code block. "
    "We will automatically run it on the public test cases and return exact stdout/stderr/Traceback. "
    "If any test fails, debug the error and output your revised complete Python 3 code inside ```python ... ```."
)


def jsonl_to_verl_parquet(src_jsonl: Path, dst_parquet: Path, split: str) -> int:
    rows = [json.loads(l) for l in src_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    records = []
    for r in rows:
        records.append({
            "data_source": "code_dapo",
            "prompt": [
                {"role": "system", "content": RL_SYS},
                {"role": "user", "content": r["prompt"]},
            ],
            "ability": "code",
            "reward_model": {"style": "rule", "ground_truth": str(r["task_id"])},
            "extra_info": {"split": split, "task_id": str(r["task_id"])},
        })
    table = pa.Table.from_pylist(records)
    dst_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst_parquet)
    return len(records)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    n_tr = jsonl_to_verl_parquet(args.train_jsonl, args.out_dir / "train.parquet", "train")
    n_va = jsonl_to_verl_parquet(args.val_jsonl, args.out_dir / "val.parquet", "val")
    print(f"Built veRL parquets: train={n_tr}, val={n_va} -> {args.out_dir}")


if __name__ == "__main__":
    main()
