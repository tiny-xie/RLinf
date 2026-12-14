# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0

"""Summarize recorded LIBERO episodes without inspecting videos."""

import csv
import io
import json
from pathlib import Path
from typing import Any


def _counts(records: list[dict]) -> dict:
    successes = sum(bool(record["success_once"]) for record in records)
    total = len(records)
    return {
        "successes": successes,
        "failures": total - successes,
        "episodes": total,
        "success_rate": successes / total if total else None,
    }


def _replace(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def summarize_libero_episodes(
    log_path: str,
    task_manifest: str | None = None,
    checkpoint: str | None = None,
) -> dict[str, Any] | None:
    """Save per-task, per-round and overall success_once rates from worker records.

    An interrupted final JSONL line is ignored; completed episodes remain usable.
    Repeated writes of the same round/batch/worker/slot are counted once.
    """
    directory = Path(log_path) / "episode_results"
    files = sorted(directory.glob("env_rank_*_stage_*.jsonl"))
    if not files:
        return None
    unique = {}
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines) - 1 and not line.endswith("\n"):
                    continue
                raise
            key = tuple(
                record[k]
                for k in ("eval_round", "batch_index", "env_rank", "stage_id", "env_id")
            )
            unique[key] = record
    records = [unique[key] for key in sorted(unique)]
    if not records:
        return None

    tasks = (
        json.loads(Path(task_manifest).read_text())["tasks"] if task_manifest else []
    )
    task_ids = sorted(set(range(len(tasks))) | {r["task_id"] for r in records})

    def task_rows(subset):
        rows = []
        for task_id in task_ids:
            task = tasks[task_id] if 0 <= task_id < len(tasks) else {}
            rows.append(
                {
                    "task_id": task_id,
                    "task_key": task.get("key", str(task_id)),
                    "prompt": task.get("prompt", ""),
                    **_counts([r for r in subset if r["task_id"] == task_id]),
                }
            )
        return rows

    rounds = []
    for round_id in sorted({r["eval_round"] for r in records}):
        subset = [r for r in records if r["eval_round"] == round_id]
        rounds.append(
            {
                "eval_round": round_id,
                "overall": _counts(subset),
                "tasks": task_rows(subset),
            }
        )
    summary = {
        "metric": "success_once",
        "checkpoint": checkpoint,
        "task_manifest": task_manifest,
        "overall": _counts(records),
        "tasks": task_rows(records),
        "rounds": rounds,
    }
    if any(
        "pro_reset_retried" in record or "goal_generation_failed" in record
        for record in records
    ):
        summary["diagnostics"] = {
            key: sum(bool(r.get(key, False)) for r in records)
            for key in ("pro_reset_retried", "goal_generation_failed")
        }
    if any(record.get("order_required", False) for record in records):
        summary["success_definition"] = "strict_released_placement_order"
        summary["order_diagnostics"] = {
            "native_successes": sum(
                bool(r.get("native_success_once", False)) for r in records
            ),
            "order_violations": sum(
                bool(r.get("order_violation", False)) for r in records
            ),
        }
    _replace(
        directory / "summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    )

    table = io.StringIO(newline="")
    writer = csv.DictWriter(
        table,
        fieldnames=[
            "eval_round",
            "task_id",
            "task_key",
            "prompt",
            "successes",
            "failures",
            "episodes",
            "success_rate",
        ],
    )
    writer.writeheader()
    for group in [*rounds, {"eval_round": "all", "tasks": summary["tasks"]}]:
        for row in group["tasks"]:
            writer.writerow({"eval_round": group["eval_round"], **row})
    _replace(directory / "task_success_rates.csv", table.getvalue())

    table = io.StringIO(newline="")
    fields = [
        "eval_round",
        "eval_seed",
        "env_seed",
        "batch_index",
        "env_rank",
        "stage_id",
        "env_id",
        "task_id",
        "task_key",
        "trial_id",
        "success_once",
        "episode_len",
        "video_path",
        "video_tile_row",
        "video_tile_column",
        "order_required",
        "order_violation",
        "native_success_once",
        "ordered_completed_count",
        "order_violation_step",
        "order_violation_goal",
        "first_placement_step",
        "second_placement_step",
    ]
    for key in ("pro_reset_retried", "goal_generation_failed", "goal_generation_stage"):
        if any(key in record for record in records):
            fields.append(key)
    writer = csv.DictWriter(table, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    task_names = {row["task_id"]: row["task_key"] for row in summary["tasks"]}
    for record in records:
        writer.writerow({**record, "task_key": task_names[record["task_id"]]})
    _replace(directory / "episodes.csv", table.getvalue())

    text = ["LIBERO success_once (completed episodes)"]
    for group in [*rounds, {"eval_round": "all", **summary}]:
        count = group["overall"]
        text.append(
            f"\nRound {group['eval_round']}: {count['successes']}/{count['episodes']} = {count['success_rate']:.2%}"
        )
        for row in group["tasks"]:
            rate = "-" if row["success_rate"] is None else f"{row['success_rate']:.2%}"
            text.append(
                f"task {row['task_id']:02d} | {row['task_key']} | {row['successes']}/{row['episodes']} | {rate}"
            )
    _replace(directory / "summary.txt", "\n".join(text) + "\n")
    return summary
