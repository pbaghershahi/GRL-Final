#!/usr/bin/env python3
"""Inspect graph RL parquet datasets without loading a model or trainer.

This script is intentionally independent from verl training code. It reads the
local parquet files, summarizes their schema/task distribution, and writes
human-readable prompt/answer/ground-truth samples for train and validation data.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import ipdb


DEFAULT_TRAIN = "data/train.parquet"
DEFAULT_VAL = "data/test.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write readable summaries and samples from graph parquet datasets."
    )
    parser.add_argument("--train", default=DEFAULT_TRAIN, help="Path to training parquet file.")
    parser.add_argument("--val", default=DEFAULT_VAL, help="Path to validation/test parquet file.")
    parser.add_argument("--output-dir", default="dataset_inspection", help="Directory for text outputs.")
    parser.add_argument("--num-samples", type=int, default=5, help="Samples per split to write.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for sampled rows.")
    parser.add_argument("--task", default=None, help="Optional task filter, e.g. node_number.")
    parser.add_argument(
        "--head",
        action="store_true",
        help="Use the first N rows after filtering instead of random samples.",
    )
    parser.add_argument(
        "--max-field-chars",
        type=int,
        default=6000,
        help="Maximum characters shown for long fields such as prompts.",
    )
    return parser.parse_args()


def to_builtin(value: Any) -> Any:
    """Convert parquet/pandas/numpy-ish values into printable Python objects."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    return value


def compact(value: Any, max_chars: int) -> str:
    value = to_builtin(value)
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, indent=2)
    else:
        text = "" if value is None else str(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n... [truncated]"


def extract_prompt(row: pd.Series) -> Any:
    prompt = row.get("prompt")
    prompt = to_builtin(prompt)
    if isinstance(prompt, list):
        parts = []
        for message in prompt:
            if isinstance(message, dict):
                role = message.get("role", "message")
                content = message.get("content", "")
                parts.append(f"[{role}]\n{content}")
            else:
                parts.append(str(message))
        return "\n\n".join(parts)
    return prompt


def extract_ground_truth(row: pd.Series) -> Any:
    if "ground_truth" in row and row.get("ground_truth") is not None:
        return row.get("ground_truth")
    if "answer" in row and row.get("answer") is not None:
        return row.get("answer")

    reward_model = to_builtin(row.get("reward_model")) if "reward_model" in row else None
    if isinstance(reward_model, dict):
        return reward_model.get("ground_truth")
    return None


def extract_answer(row: pd.Series) -> Any:
    if "answer" in row:
        return row.get("answer")
    return extract_ground_truth(row)


def extract_extra(row: pd.Series) -> dict[str, Any]:
    extra = {}
    if "extra_info" in row:
        extra_info = to_builtin(row.get("extra_info"))
        if isinstance(extra_info, dict):
            extra.update(extra_info)

    for key in (
        "task",
        "answer_type",
        "direction",
        "nodes",
        "edges",
        "samples",
        "sample",
        "source_file",
        "data_source",
        "ability",
    ):
        if key in row and row.get(key) is not None:
            extra[key] = to_builtin(row.get(key))
    return extra


def maybe_task(row: pd.Series) -> str:
    if "task" in row and row.get("task") is not None:
        return str(row.get("task"))
    extra = to_builtin(row.get("extra_info")) if "extra_info" in row else None
    if isinstance(extra, dict) and extra.get("task") is not None:
        return str(extra["task"])
    return "unknown"


def read_split(path: str, split_name: str, task: str | None) -> pd.DataFrame:
    parquet_path = Path(path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"{split_name} parquet not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    if task is not None:
        task_values = df.apply(maybe_task, axis=1)
        df = df[task_values == task].reset_index(drop=True)
    return df


def write_summary(handle, split_name: str, path: str, df: pd.DataFrame) -> None:
    handle.write(f"## {split_name}\n")
    handle.write(f"path: {path}\n")
    handle.write(f"rows: {len(df)}\n")
    handle.write(f"columns: {', '.join(df.columns)}\n\n")

    if len(df) == 0:
        handle.write("No rows after filtering.\n\n")
        return

    task_counts = df.apply(maybe_task, axis=1).value_counts()
    handle.write("task counts:\n")
    for task, count in task_counts.items():
        handle.write(f"  {task}: {count}\n")

    for column in ("answer_type", "direction"):
        if column in df.columns:
            handle.write(f"\n{column} counts:\n")
            for value, count in df[column].value_counts(dropna=False).items():
                handle.write(f"  {value}: {count}\n")
    handle.write("\n")


def select_samples(df: pd.DataFrame, num_samples: int, seed: int, head: bool) -> pd.DataFrame:
    if len(df) <= num_samples:
        return df.copy()
    if head:
        return df.head(num_samples).copy()
    return df.sample(n=num_samples, random_state=seed).sort_index().copy()


def write_samples(
    output_path: Path,
    split_name: str,
    source_path: str,
    df: pd.DataFrame,
    num_samples: int,
    seed: int,
    head: bool,
    max_field_chars: int,
) -> None:
    samples = select_samples(df, num_samples=num_samples, seed=seed, head=head)
    # ipdb.set_trace()
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {split_name} Samples\n")
        handle.write(f"source: {source_path}\n")
        handle.write(f"rows in split after filters: {len(df)}\n")
        handle.write(f"rows written: {len(samples)}\n\n")

        for ordinal, (row_index, row) in enumerate(samples.iterrows(), start=1):
            extra = extract_extra(row)
            handle.write("=" * 100 + "\n")
            handle.write(f"sample {ordinal}\n")
            handle.write(f"row_index: {row_index}\n")
            handle.write(f"task: {extra.get('task', maybe_task(row))}\n")
            if "answer_type" in extra:
                handle.write(f"answer_type: {extra['answer_type']}\n")
            if "direction" in extra:
                handle.write(f"direction: {extra['direction']}\n")
            if "source_file" in extra:
                handle.write(f"source_file: {extra['source_file']}\n")

            handle.write("\nPROMPT\n")
            handle.write(compact(extract_prompt(row), max_field_chars))
            handle.write("\n\nANSWER\n")
            handle.write(compact(extract_answer(row), max_field_chars))
            handle.write("\n\nGROUND_TRUTH\n")
            handle.write(compact(extract_ground_truth(row), max_field_chars))
            handle.write("\n\nGRAPH / METADATA\n")
            for key in ("nodes", "edges", "samples", "sample"):
                if key in extra:
                    handle.write(f"{key}: {compact(extra[key], max_field_chars)}\n")
            handle.write("\n")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = read_split(args.train, "train", args.task)
    val_df = read_split(args.val, "validation", args.task)
    # ipdb.set_trace()
    summary_path = output_dir / "summary.txt"
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write("# Graph Dataset Inspection\n\n")
        handle.write("Dataset creation context:\n")
        handle.write(
            "  The README describes downloading PKU-ML/Erdos and running preprocess_graph.py "
            "to create RL parquet files. In this local checkout, data/train.parquet and "
            "data/test.parquet use a raw graph-row schema with prompt, answer, task, graph "
            "metadata, and answer_type. The training reward path treats answer as the rule-based "
            "ground truth when reward_model.ground_truth is absent.\n\n"
        )
        if args.task:
            handle.write(f"task filter: {args.task}\n\n")
        write_summary(handle, "train", args.train, train_df)
        write_summary(handle, "validation", args.val, val_df)

    write_samples(
        output_dir / "train_samples.txt",
        "Train",
        args.train,
        train_df,
        args.num_samples,
        args.seed,
        args.head,
        args.max_field_chars,
    )
    write_samples(
        output_dir / "validation_samples.txt",
        "Validation",
        args.val,
        val_df,
        args.num_samples,
        args.seed,
        args.head,
        args.max_field_chars,
    )

    print(f"Wrote {summary_path}")
    print(f"Wrote {output_dir / 'train_samples.txt'}")
    print(f"Wrote {output_dir / 'validation_samples.txt'}")


if __name__ == "__main__":
    main()
