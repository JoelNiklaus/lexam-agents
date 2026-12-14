"""Paired task bootstrap for LEXam runs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.bootstrap_lexam_ci import (
    TaskSetMismatchError,
    bootstrap_means,
    reward_matrix,
    summarize,
    to_markdown,
)


def frame(rewards: dict[str, list[float]]) -> pd.DataFrame:
    """Build collector-shaped rows from per-run reward lists over shared tasks."""
    return pd.DataFrame(
        [
            {"run": run, "task": f"t{i}", "reward": reward}
            for run, values in rewards.items()
            for i, reward in enumerate(values)
        ]
    )


def test_a_constant_run_has_a_zero_width_interval() -> None:
    runs, _ = summarize(reward_matrix(frame({"a": [0.5] * 40})), 2000, 0, 0.95)
    assert runs.loc[0, ["mean", "low", "high"]].tolist() == pytest.approx([0.5, 0.5, 0.5])


def test_pairing_cancels_shared_task_difficulty() -> None:
    """A uniform per-task lead is certain even though both means are uncertain."""
    base = np.random.default_rng(1).uniform(0, 0.8, 200)
    runs, differences = summarize(
        reward_matrix(frame({"a": list(base + 0.1), "b": list(base)})), 2000, 0, 0.95
    )
    assert (runs["high"] - runs["low"]).min() > 0.05
    assert differences.loc[0, ["diff", "low", "high"]].tolist() == pytest.approx([0.1] * 3)
    assert differences.loc[0, "p_not_better"] == 0


def test_the_interval_matches_the_standard_error() -> None:
    rewards = np.random.default_rng(2).integers(0, 2, (400, 1)).astype(float)
    means = bootstrap_means(rewards, 20_000, 0)[:, 0]
    assert means.std() == pytest.approx(rewards.std() / np.sqrt(400), rel=0.05)


def test_pairs_are_ordered_best_first() -> None:
    _, differences = summarize(
        reward_matrix(frame({"low": [0, 0, 1, 0], "high": [1, 1, 1, 0]})), 500, 0, 0.95
    )
    assert differences.loc[0, ["a", "b"]].tolist() == ["high", "low"]
    assert differences.loc[0, "diff"] == pytest.approx(0.5)


def test_a_task_missing_from_one_run_is_refused() -> None:
    rows = frame({"a": [1, 0, 1], "b": [1, 0, 1]}).iloc[:-1]
    with pytest.raises(TaskSetMismatchError, match="missing"):
        reward_matrix(rows)


def test_a_repeated_task_is_refused() -> None:
    rows = frame({"a": [1, 0]})
    with pytest.raises(TaskSetMismatchError, match="repeated"):
        reward_matrix(pd.concat([rows, rows.iloc[:1]]))


def test_the_report_names_every_run_and_pair() -> None:
    matrix = reward_matrix(frame({"a": [1, 0, 1], "b": [0, 0, 1], "c": [1, 1, 1]}))
    report = to_markdown(*summarize(matrix, 200, 0, 0.95), n_tasks=3, level=0.95)
    assert "over 3 tasks" in report
    assert report.count(" - ") == 3
