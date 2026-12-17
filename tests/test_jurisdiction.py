"""CLI: paired gains by label and course, then reject an incomplete ID join."""

import subprocess
import sys
from pathlib import Path

import pandas as pd


def run_report(tmp_path, ids, *, generic="Generic"):
    labels = pd.DataFrame(
        {
            "id": ids,
            "jurisdiction": [
                "Swiss",
                "Swiss",
                "International",
                "International",
                generic,
            ],
            "course": ["X", "X", "US Business Law", "Internationales Privatrecht", "Y"],
        }
    )
    labels.to_parquet(tmp_path / "hard.parquet")
    hashes = [
        "ca978112ca1b",
        "3e23e8160039",
        "2e7d2c03a950",
        "18ac3e7343f0",
        "3f79bb7b435b",
    ]
    rows = [
        (run, "lexam-openquestion-" + task, score)
        for agent in ("opencode", "mini", "hermes", "deerflow", "mike")
        for run, scores in [
            (agent, [0.2, 0.6, 0.4, 0.1, 0.8]),
            (agent + "-ocl", [0.4, 1, 0.3, 0.6, 0.8]),
            (agent + "-ocl@oct", [0] * 5),
        ]
        for task, score in zip(hashes, scores, strict=True)
    ]
    pd.DataFrame(rows[::-1], columns=["run", "task", "reward"]).to_parquet(
        tmp_path / "dated.parquet"
    )
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.jurisdiction",
            "--dated",
            str(tmp_path / "dated.parquet"),
            "--benchmark",
            str(tmp_path / "hard.parquet"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_paired_gains_use_main_runs_and_hash_join(tmp_path):
    result = run_report(tmp_path, list("abcde"))
    assert result.returncode == 0, result.stderr
    assert "Swiss (2)" in result.stdout
    assert (
        "mini-swe-agent | +30.0 [20.0, 40.0] | +20.0 [-10.0, 50.0] | +0.0 [0.0, 0.0]"
        in result.stdout
    )
    assert "OpenCode | +50.0 [50.0, 50.0] | -10.0 [-10.0, -10.0]" in result.stdout


def test_refuse_missing_task(tmp_path):
    result = run_report(tmp_path, list("abcdx"))
    assert result.returncode != 0
    assert "task IDs" in result.stderr


def test_refuse_unknown_jurisdiction(tmp_path):
    result = run_report(tmp_path, list("abcde"), generic="Other")
    assert result.returncode != 0
    assert "jurisdiction" in result.stderr and "expected" in result.stderr
    assert result.stdout == ""


def test_refuse_duplicate_benchmark_id(tmp_path):
    result = run_report(tmp_path, list("abcdc"))
    assert result.returncode != 0
    assert "task IDs" in result.stderr
