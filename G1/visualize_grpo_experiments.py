#!/usr/bin/env python3
"""Visualize GRPO experiment metrics from TensorBoard and validation JSONL files.

The script scans experiment directories whose names start with `grpo` under
`/pvcdata/grl_experiments`, exports metrics to CSV, and writes line plots.
It is read-only with respect to the experiment directories.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


DEFAULT_ROOT = "/pvcdata/grl_experiments"
DEFAULT_OUTPUT = "experiment_metric_plots"


DEFAULT_PLOT_TAGS = [
    "val-core/unknown/reward/mean@2",
    "val-core/unknown/reward/best@2/mean",
    "critic/score/mean",
    "critic/rewards/mean",
    "critic/advantages/mean",
    "actor/pg_loss",
    "actor/ppo_kl",
    "actor/grad_norm",
    "actor/entropy_loss",
    "response_length/mean",
    "prompt_length/mean",
    "perf/max_memory_allocated_gb",
    "perf/throughput",
    "timing_s/step",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot GRPO experiment TensorBoard and validation metrics.")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="Experiment root directory.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT, help="Directory for CSVs and plots.")
    parser.add_argument(
        "--pattern",
        default="grpo*",
        help="Experiment directory glob under root. Default includes grpo and grpo_*.",
    )
    parser.add_argument(
        "--plot-tags",
        nargs="*",
        default=DEFAULT_PLOT_TAGS,
        help="TensorBoard scalar tags to plot. Missing tags are skipped.",
    )
    parser.add_argument(
        "--include-validation-samples",
        action="store_true",
        help="Also export every validation JSONL row. This can create a large CSV.",
    )
    return parser.parse_args()


def experiment_dirs(root: Path, pattern: str) -> list[Path]:
    dirs = [path for path in sorted(root.glob(pattern)) if path.is_dir()]
    return [path for path in dirs if path.name.startswith("grpo")]


def step_from_filename(path: Path) -> int | None:
    match = re.search(r"(\d+)", path.stem)
    return int(match.group(1)) if match else None


def scalar_rows(exp_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for event_file in sorted((exp_dir / "tensorboard").glob("events.out.tfevents.*")):
        accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        try:
            accumulator.Reload()
        except Exception as exc:
            rows.append(
                {
                    "experiment": exp_dir.name,
                    "tag": "__event_read_error__",
                    "step": None,
                    "value": None,
                    "wall_time": None,
                    "event_file": str(event_file),
                    "error": repr(exc),
                }
            )
            continue

        for tag in accumulator.Tags().get("scalars", []):
            for event in accumulator.Scalars(tag):
                rows.append(
                    {
                        "experiment": exp_dir.name,
                        "tag": tag,
                        "step": int(event.step),
                        "value": float(event.value),
                        "wall_time": float(event.wall_time),
                        "event_file": str(event_file),
                        "error": "",
                    }
                )
    return rows


def validation_rows(exp_dir: Path, include_samples: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows = []
    sample_rows = []
    for jsonl_file in sorted((exp_dir / "validation").glob("*.jsonl"), key=lambda path: step_from_filename(path) or -1):
        step = step_from_filename(jsonl_file)
        numeric_values: dict[str, list[float]] = {}
        count = 0
        with jsonl_file.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                count += 1
                for key, value in record.items():
                    if isinstance(value, (int, float)):
                        numeric_values.setdefault(key, []).append(float(value))
                if include_samples:
                    sample = {
                        "experiment": exp_dir.name,
                        "step": step,
                        "line_no": line_no,
                        "input": record.get("input", ""),
                        "output": record.get("output", ""),
                        "file": str(jsonl_file),
                    }
                    for key, value in record.items():
                        if isinstance(value, (int, float, str)) and key not in sample:
                            sample[key] = value
                    sample_rows.append(
                        sample
                    )

        summary = {
            "experiment": exp_dir.name,
            "step": step,
            "num_samples": count,
            "file": str(jsonl_file),
        }
        # GRPOLambda: aggregate all numeric validation fields dynamically. This keeps
        # old raw `score`/`reward` comparable and adds new fields such as `mixed_reward`.
        for key, values in sorted(numeric_values.items()):
            summary[f"{key}_mean"] = sum(values) / len(values) if values else None
            summary[f"{key}_sum"] = sum(values) if values else None
        summary_rows.append(summary)
    return summary_rows, sample_rows


def file_code_rows(exp_dirs: list[Path]) -> list[dict[str, Any]]:
    """Create compact artifact IDs for files used by this analysis."""
    rows = []
    for exp_dir in exp_dirs:
        patterns = [
            ("tensorboard", exp_dir / "tensorboard", "events.out.tfevents.*"),
            ("validation", exp_dir / "validation", "*.jsonl"),
            ("log", exp_dir / "logs", "*.log"),
        ]
        for kind, directory, glob_pattern in patterns:
            for idx, path in enumerate(sorted(directory.glob(glob_pattern)), start=1):
                step = step_from_filename(path) if kind == "validation" else None
                rows.append(
                    {
                        "experiment": exp_dir.name,
                        "file_code": f"{exp_dir.name}:{kind}:{idx:04d}",
                        "kind": kind,
                        "step": step,
                        "path": str(path),
                    }
                )
    return rows


def safe_plot_name(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", tag).strip("_")


def plot_tensorboard_tag(df: pd.DataFrame, tag: str, output_dir: Path) -> None:
    tag_df = df[(df["tag"] == tag) & df["value"].notna()].copy()
    if tag_df.empty:
        return

    plt.figure(figsize=(11, 6))
    for experiment, exp_df in tag_df.groupby("experiment"):
        exp_df = exp_df.sort_values("step")
        plt.plot(exp_df["step"], exp_df["value"], marker="o", linewidth=1.8, markersize=3, label=experiment)
    plt.title(tag)
    plt.xlabel("Step")
    plt.ylabel("Value")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / f"{safe_plot_name(tag)}.png", dpi=180)
    plt.close()


def plot_validation_summary(df: pd.DataFrame, output_dir: Path) -> None:
    if df.empty:
        return
    preferred = [
        "score_mean",
        "reward_mean",
        "mixed_reward_mean",
        "graph_metric_reward_mean",
        "graph_metric_mentions_mean",
    ]
    mean_columns = [column for column in preferred if column in df.columns]
    mean_columns.extend(
        column
        for column in sorted(df.columns)
        if column.endswith("_mean") and column not in mean_columns and column not in {"step_mean"}
    )
    for column in mean_columns:
        column_df = df[df[column].notna()].copy()
        if column_df.empty:
            continue
        plt.figure(figsize=(11, 6))
        for experiment, exp_df in column_df.groupby("experiment"):
            exp_df = exp_df.sort_values("step")
            plt.plot(exp_df["step"], exp_df[column], marker="o", linewidth=1.8, markersize=3, label=experiment)
        plt.title(f"validation/{column}")
        plt.xlabel("Step")
        plt.ylabel(column)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(output_dir / f"validation_{column}.png", dpi=180)
        plt.close()


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir)
    csv_dir = output_dir / "csv"
    plot_dir = output_dir / "plots"
    csv_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    exp_dirs = experiment_dirs(root, args.pattern)
    if not exp_dirs:
        raise SystemExit(f"No experiment directories matching {args.pattern!r} under {root}")

    pd.DataFrame(file_code_rows(exp_dirs)).to_csv(csv_dir / "file_codes.csv", index=False)

    scalars = []
    validation_summaries = []
    validation_samples = []
    for exp_dir in exp_dirs:
        scalars.extend(scalar_rows(exp_dir))
        summaries, samples = validation_rows(exp_dir, include_samples=args.include_validation_samples)
        validation_summaries.extend(summaries)
        validation_samples.extend(samples)

    scalar_df = pd.DataFrame(scalars)
    validation_df = pd.DataFrame(validation_summaries)
    scalar_df.to_csv(csv_dir / "tensorboard_scalars_long.csv", index=False)
    validation_df.to_csv(csv_dir / "validation_summary.csv", index=False)
    if args.include_validation_samples:
        pd.DataFrame(validation_samples).to_csv(csv_dir / "validation_samples.csv", index=False)

    if not scalar_df.empty:
        available_tags = sorted(tag for tag in scalar_df["tag"].dropna().unique() if not str(tag).startswith("__"))
        pd.DataFrame({"tag": available_tags}).to_csv(csv_dir / "tensorboard_tags.csv", index=False)
        for tag in args.plot_tags:
            plot_tensorboard_tag(scalar_df, tag, plot_dir)
    plot_validation_summary(validation_df, plot_dir)

    print(f"Experiments: {', '.join(path.name for path in exp_dirs)}")
    print(f"Wrote CSV files to {csv_dir}")
    print(f"Wrote plots to {plot_dir}")


if __name__ == "__main__":
    main()
