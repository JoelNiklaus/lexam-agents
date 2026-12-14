"""Run names and paired date comparisons. @oct denotes the October window."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.bootstrap_lexam_ci import reward_matrix, summarize
from scripts.grading import UNGRADED_ZERO_EXCEPTION

RESAMPLES, SEED, LEVEL = 10_000, 0, 0.95

HARNESS_NAMES = {
    "direct": "Direct call",
    "opencode": "OpenCode",
    "hermes": "Hermes",
    "mini": "mini-swe-agent",
    "deerflow": "DeerFlow",
    "mike": "Mike",
}
#: Okabe-Ito colours, colour-blind safe; each harness keeps its colour in every figure.
#: Mike's vermillion sits next to mini-swe-agent's orange, so the two never share a
#: marker shape.
HARNESS_COLORS = {
    "opencode": "#0072B2",
    "hermes": "#CC79A7",
    "mini": "#E69F00",
    "deerflow": "#009E73",
    "mike": "#D55E00",
    "direct": "#595959",
}
HARNESS_MARKERS = {
    "opencode": "s",
    "hermes": "D",
    "mini": "o",
    "deerflow": "^",
    "mike": "P",
    "direct": "X",
}
AGENTS = ("opencode", "hermes", "mini", "deerflow", "mike")
#: The four harnesses of the first draft; Mike joined with the November reruns.
FIRST_FOUR = ("opencode", "hermes", "mini", "deerflow")
SETUP_NAMES = {
    "none": "no legal server",
    "es": "entscheidsuche",
    "fedlex": "Fedlex",
    "es-fedlex": "entscheidsuche + Fedlex",
    "ocl-statutes": "OpenCaseLaw statute tools",
    "ocl": "OpenCaseLaw",
}
TABLE_ARMS = ("none", "es", "ocl")
OCTOBER = "oct"
WINDOWS = (OCTOBER,)
#: The window of each harness's legal-server ablation runs: OpenCode's November
#: reruns, mini-swe-agent's October runs.
ABLATION_WINDOW = {"opencode": "", "mini": OCTOBER}
#: The setups that ran with and without the exam-date sentence, as (dated run, undated run).
#: Each pair shares one run window: OpenCode both at medium effort in November, the
#: direct call and mini-swe-agent both from October.
DATE_PAIRS = {
    "direct": ("direct", "direct"),
    "opencode": ("opencode", "opencode"),
    "opencode-es": ("opencode-es", "opencode-es"),
    "opencode-ocl": ("opencode-ocl", "opencode-ocl"),
    "mini": ("mini@oct", "mini"),
    "mini-es": ("mini-es@oct", "mini-es"),
    "mini-ocl": ("mini-ocl@oct", "mini-ocl"),
}
#: OpenCode's first runs (October, at the model's default effort ``xhigh``) with and
#: without the exam-date sentence, as (dated run, undated run in the October undated
#: parquet). The post quotes them only as the effect that the reruns did not repeat.
OCTOBER_DATE_PAIRS = {
    "opencode@oct": ("opencode@oct", "opencode"),
    "opencode-es@oct": ("opencode-es@oct", "opencode-es"),
    "opencode-ocl@oct": ("opencode-ocl@oct", "opencode-ocl"),
}


def split_run(run: str) -> tuple[str, str]:
    """Return the harness and setup of a run name such as ``opencode-ocl`` or ``mini@oct``.

    Raises:
        ValueError: If the harness, setup or window is unknown.
    """
    name, _, window = run.partition("@")
    harness, _, setup = name.partition("-")
    setup = setup or "none"
    if (
        harness not in HARNESS_NAMES
        or setup not in SETUP_NAMES
        or (window and window not in WINDOWS)
    ):
        raise ValueError(f"unknown run {run!r}")
    return harness, setup


def run_name(harness: str, setup: str, window: str = "") -> str:
    """Return the run name of *harness* with *setup*, in *window* when given."""
    name = harness if setup == "none" else f"{harness}-{setup}"
    return f"{name}@{window}" if window else name


def load_runs(*paths: Path) -> pd.DataFrame:
    """Concatenate collected runs and check that every run answered the same tasks once.

    Raises:
        ValueError: If a run name appears in two files.
    """
    frames = [pd.read_parquet(path) for path in paths]
    names = [set(frame.run) for frame in frames]
    shared = set.intersection(*names) if len(names) > 1 else set()
    if shared:
        raise ValueError(f"runs in more than one file: {sorted(shared)}")
    attempts = pd.concat(frames, ignore_index=True)
    reward_matrix(attempts)  # raises if a run misses a task or repeats one
    return attempts


def tokens_per_task(attempts: pd.DataFrame) -> pd.Series:
    """Return mean tokens per task by run: input plus output over every model request.

    Input (prompt) tokens include the ones the provider read from its cache, output
    (completion) tokens include reasoning tokens; :func:`token_parts` gives each part.
    """
    total = attempts.gateway_prompt_tokens + attempts.gateway_completion_tokens
    return total.groupby(attempts.run).mean()


def token_parts(attempts: pd.DataFrame) -> pd.DataFrame:
    """Return per run the mean tokens per task and what they are made of.

    ``input`` and ``output`` are the provider-reported prompt and completion tokens
    summed over every model request of an attempt, and ``total`` their sum (the count
    the post plots). ``cached`` is the part of the input read from the provider's
    cache and ``reasoning`` the part of the output spent on reasoning.
    """
    parts = pd.DataFrame(
        {
            "input": attempts.gateway_prompt_tokens,
            "cached": attempts.gateway_cached_tokens,
            "output": attempts.gateway_completion_tokens,
            "reasoning": attempts.gateway_reasoning_tokens,
        }
    )
    means = parts.groupby(attempts.run).mean()
    means["total"] = means.input + means.output
    return means


def date_effect(
    undated: pd.DataFrame, dated: pd.DataFrame, run: str, tasks: set[str]
) -> dict[str, object]:
    """Return the paired dated-minus-undated reward difference of *run* on *tasks*.

    Tasks where either attempt lost its model stream are dropped: a cut scores
    zero whatever the prompt said, and the undated cuts can no longer be rerun.
    """
    both = pd.concat([undated.assign(run="undated"), dated.assign(run="dated")])
    both = both[both.task.isin(tasks)]
    cut = set(both.loc[both.exception == UNGRADED_ZERO_EXCEPTION, "task"])
    matrix = reward_matrix(both[~both.task.isin(cut)])
    _, differences = summarize(matrix, RESAMPLES, SEED, LEVEL)
    row = differences.iloc[0]
    sign = 1 if row.a == "dated" else -1
    low, high = sorted((sign * row.low, sign * row.high))
    return {"run": run, "diff": sign * row["diff"], "low": low, "high": high, "n": len(matrix)}
