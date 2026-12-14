"""Paired task-level bootstrap confidence intervals for LEXam runs.

Every run answers the same tasks once, so one resample of tasks is applied to all
runs at the same time. The interval of each run's mean then covers the spread from
which tasks were drawn, and because there is a single trial per task, it also
covers the run-to-run and judge noise folded into each task's one reward. What
it cannot do is split those sources apart. Differences between runs are computed
per resample, which keeps the pairing: task difficulty shared by both runs cancels,
so a difference is often better determined than either mean.

    .venv/bin/python scripts/bootstrap_lexam_ci.py \
        --runs data/dated.parquet \
        --out intervals.md
"""

from __future__ import annotations

import argparse
import itertools
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.logs import configure_logging

logger = logging.getLogger("bootstrap_lexam_ci")


class TaskSetMismatchError(ValueError):
    """Raised when the runs did not answer the same tasks exactly once."""


def reward_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Return rewards as a task-by-run matrix.

    Args:
        frame: One row per run and attempt, with ``run``, ``task`` and ``reward``.

    Returns:
        A frame indexed by task with one column per run.

    Raises:
        TaskSetMismatchError: If a task is repeated within a run or missing from one.
    """
    duplicated = frame.duplicated(["run", "task"])
    if duplicated.any():
        raise TaskSetMismatchError(f"{duplicated.sum()} repeated run/task rows")
    matrix = frame.pivot(index="task", columns="run", values="reward")
    missing = matrix.isna().sum()
    if missing.any():
        raise TaskSetMismatchError(f"tasks missing per run: {missing[missing > 0].to_dict()}")
    return matrix


def bootstrap_means(rewards: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    """Return the mean of every run under each paired task resample.

    Args:
        rewards: Task-by-run reward matrix.
        n_resamples: Number of bootstrap resamples.
        seed: Seed of the resampling generator.

    Returns:
        An ``(n_resamples, n_runs)`` array of resampled means.
    """
    n_tasks = rewards.shape[0]
    rng = np.random.default_rng(seed)
    # How often each task is drawn in each resample; one draw serves every run.
    counts = rng.multinomial(n_tasks, np.full(n_tasks, 1 / n_tasks), size=n_resamples)
    return counts @ rewards / n_tasks


def interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    """Return the percentile interval of *samples* at confidence *level*."""
    low, high = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def summarize(
    matrix: pd.DataFrame, n_resamples: int, seed: int, level: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-run and pairwise-difference intervals.

    Args:
        matrix: Task-by-run reward matrix.
        n_resamples: Number of bootstrap resamples.
        seed: Seed of the resampling generator.
        level: Confidence level, for example 0.95.

    Returns:
        Per-run means with intervals, sorted best first, and one row per ordered pair
        ``a - b`` (``a`` the higher mean) with its interval and the share of resamples
        in which ``a`` does not beat ``b``.
    """
    means = bootstrap_means(matrix.to_numpy(dtype=float), n_resamples, seed)
    observed = matrix.mean()
    runs = pd.DataFrame(
        [(run, observed[run], *interval(means[:, i], level)) for i, run in enumerate(matrix)],
        columns=["run", "mean", "low", "high"],
    ).sort_values("mean", ascending=False, ignore_index=True)

    column = {run: i for i, run in enumerate(matrix)}
    pairs = []
    for a, b in itertools.combinations(runs["run"], 2):
        diff = means[:, column[a]] - means[:, column[b]]
        pairs.append((a, b, observed[a] - observed[b], *interval(diff, level), (diff <= 0).mean()))
    differences = pd.DataFrame(pairs, columns=["a", "b", "diff", "low", "high", "p_not_better"])
    return runs, differences


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    """Return a markdown table with padded columns, so it reads well unrendered."""
    widths = [max(len(cell) for cell in column) for column in zip(header, *rows, strict=True)]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True)) + " |"

    return "\n".join([line(header), line(["-" * w for w in widths]), *map(line, rows)])


def to_markdown(runs: pd.DataFrame, differences: pd.DataFrame, n_tasks: int, level: float) -> str:
    """Render the per-run and pairwise-difference tables as markdown."""
    ci = f"{level:.0%} CI"
    run_table = markdown_table(
        ["Run", "Mean reward", ci],
        [[r.run, f"{r.mean:.3f}", f"[{r.low:.3f}, {r.high:.3f}]"] for r in runs.itertuples()],
    )
    diff_table = markdown_table(
        ["Comparison", "Difference", ci, "Share of resamples not better"],
        [
            [
                f"{d.a} - {d.b}",
                f"{d.diff:+.3f}",
                f"[{d.low:+.3f}, {d.high:+.3f}]",
                f"{d.p_not_better:.4f}",
            ]
            for d in differences.itertuples()
        ],
    )
    return f"Paired task bootstrap over {n_tasks} tasks.\n\n{run_table}\n\n{diff_table}\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Score parquet")
    parser.add_argument("--out", type=Path, required=True, help="Markdown report to write")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--level", type=float, default=0.95)
    args = parser.parse_args()
    configure_logging()

    matrix = reward_matrix(pd.read_parquet(args.runs))
    runs, differences = summarize(matrix, args.resamples, args.seed, args.level)
    report = to_markdown(runs, differences, len(matrix), args.level)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    logger.info("Wrote %s\n%s", args.out, report)


if __name__ == "__main__":
    main()
