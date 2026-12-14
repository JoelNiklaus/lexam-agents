"""Recompute scores, token counts and paired intervals. See README.md for inputs."""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.logs import configure_logging
from scripts.bootstrap_lexam_ci import bootstrap_means, interval, reward_matrix
from scripts.grading import UNGRADED_ZERO_EXCEPTION, reparse_summary
from scripts.lexam_blog_data import (
    ABLATION_WINDOW,
    AGENTS,
    DATE_PAIRS,
    FIRST_FOUR,
    LEVEL,
    OCTOBER,
    OCTOBER_DATE_PAIRS,
    RESAMPLES,
    SEED,
    TABLE_ARMS,
    date_effect,
    load_runs,
    run_name,
    token_parts,
    tokens_per_task,
)

logger = logging.getLogger("blog_numbers")

#: The legal-server ablation, run on OpenCode and on mini-swe-agent (October window).
ABLATION = (
    ("ocl-statutes", "fedlex"),
    ("ocl", "ocl-statutes"),
    ("es-fedlex", "fedlex"),
    ("es-fedlex", "es"),
    ("ocl", "es-fedlex"),
    ("es", "fedlex"),
    ("fedlex", "none"),
    ("ocl-statutes", "none"),
    ("ocl", "none"),
    ("es", "none"),
)

#: Harnesses whose main-table OpenCaseLaw and entscheidsuche cells come from different
#: run windows, with the window that holds both setups. Their gain from OpenCaseLaw over
#: entscheidsuche is quoted inside that window (mini-swe-agent's entscheidsuche cell is
#: an October run, its OpenCaseLaw cell a November rerun).
OCL_OVER_ES_WINDOW = {"mini": OCTOBER}


def ocl_over_es_pair(harness: str) -> tuple[str, str]:
    """Return *harness*'s OpenCaseLaw and entscheidsuche runs from one run window."""
    window = OCL_OVER_ES_WINDOW.get(harness, "")
    return run_name(harness, "ocl", window), run_name(harness, "es", window)


def changed_runs(attempts: pd.DataFrame) -> list[str]:
    """Return the runs whose first-draft twin (``<run>@oct``) holds other attempts.

    These are the cells rerun since the first draft; a twin with the same attempts
    (``mini-es@oct``) only keeps a run inside its window.
    """
    trials = attempts.groupby("run").trial_id.agg(frozenset)
    suffix = f"@{OCTOBER}"
    return [
        run
        for run in trials.index
        if not run.endswith(suffix)
        and run + suffix in trials
        and trials[run] != trials[run + suffix]
    ]


def comparisons(changed: Iterable[str] = ()) -> dict[str, tuple[str, str]]:
    """Return every paired difference the post quotes, as ``name: (a, b)`` for ``a - b``.

    *changed* names the rerun cells, each compared with its first-draft run.
    """
    pairs: dict[str, tuple[str, str]] = {}

    def add(a: str, b: str) -> None:
        pairs[f"{a} - {b}"] = (a, b)

    for harness in AGENTS:
        add(harness, "direct")
        add(run_name(harness, "es"), harness)
        add(run_name(harness, "ocl"), harness)
        add(run_name(harness, "ocl"), run_name(harness, "es"))
        add(*ocl_over_es_pair(harness))
    for arm in TABLE_ARMS:
        for a, b in itertools.combinations(AGENTS, 2):
            add(run_name(a, arm), run_name(b, arm))
    for harness, window in ABLATION_WINDOW.items():
        for a, b in ABLATION:
            add(run_name(harness, a, window), run_name(harness, b, window))
    for run in changed:
        add(run, f"{run}@{OCTOBER}")
    return pairs


def distinct_runs(attempts: pd.DataFrame) -> pd.DataFrame:
    """Return *attempts* with every attempt once, keeping only runs left whole.

    A run kept under two names (``mini-es`` and ``mini-es@oct``) or a first-draft run
    whose attempts were partly swapped into a corrected run (``deerflow@oct``) would
    otherwise count its gradings twice.
    """
    unique = attempts.drop_duplicates("trial_id")
    whole = unique.groupby("run").task.transform("size") == attempts.task.nunique()
    return unique[whole]


def judge_noise(attempts: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return per run how much the three judge gradings disagree.

    ``varied`` is the share of graded answers with at least two different grades,
    ``pass_means`` the run mean in points when each of the three gradings is used
    alone, ``pass_spread`` the gap between the highest and lowest of them, and
    ``judge_se`` the standard error
    in points that grading noise leaves on the run mean after averaging the
    gradings. A grading without a score (None) is left out, as in the reward; a
    single-grading mean uses the answer's reward in its place.
    """
    noise = {}
    for run, group in attempts.groupby("run"):
        graded = [g is not None and len(g) > 0 for g in group.judge_gradings]
        if not any(graded):
            continue
        stacked = np.stack(
            [
                np.asarray(g, dtype=float)
                for g, ok in zip(group.judge_gradings, graded, strict=True)
                if ok
            ]
        )
        scored = ~np.isnan(stacked)
        filled = np.where(scored, stacked, np.nanmean(stacked, axis=1, keepdims=True))
        ungraded = group.reward[[not ok for ok in graded]]
        passes = [
            (filled[:, i].sum() + ungraded.sum()) / len(group) for i in range(stacked.shape[1])
        ]
        variance = np.nanvar(stacked, axis=1, ddof=1) / scored.sum(axis=1)
        noise[run] = {
            "varied": float((np.nanmax(stacked, axis=1) > np.nanmin(stacked, axis=1)).mean()),
            "pass_means": [100 * float(p) for p in passes],
            "pass_spread": 100 * float(max(passes) - min(passes)),
            "judge_se": 100 * float(np.sqrt(variance.sum()) / len(group)),
        }
    return noise


def score_rereads(attempts: pd.DataFrame) -> dict[str, object]:
    """Return per run, and in total, how re-reading the stored judgments moved the scores.

    ``rescored`` counts gradings whose score now reads differently (mostly
    two-decimal scores the verifier's parser scored 0), ``unscored`` gradings
    without any score, now left out of the mean, and ``change`` the run mean minus
    the mean of the stored rewards, in points.
    """
    summary = reparse_summary(attempts)
    columns = ["gradings", "rescored", "unscored", "change"]
    return {
        "runs": {
            run: {k: float(v) if k == "change" else int(v) for k, v in row.items()}
            for run, row in summary[columns].iterrows()
        },
        "gradings": int(summary.gradings.sum()),
        "rescored": int(summary.rescored.sum()),
        "unscored": int(summary.unscored.sum()),
        "smallest_change": float(summary.change.min()),
        "largest_change": float(summary.change.max()),
    }


def statute_shares(differences: dict[str, dict[str, float]]) -> dict[str, float]:
    """Return the share of OpenCaseLaw's gain over no server that its statute tools alone reach."""
    shares = {}
    for harness, window in ABLATION_WINDOW.items():
        base = run_name(harness, "none", window)
        statutes = differences[f"{run_name(harness, 'ocl-statutes', window)} - {base}"]["diff"]
        full = differences[f"{run_name(harness, 'ocl', window)} - {base}"]["diff"]
        shares[base] = statutes / full
    return shares


def failures(attempts: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Return per run the attempts that ended in an error and those that wrote no answer.

    An attempt that failed counts as an error only, so the two never overlap.
    """
    errors = attempts.exception.notna()
    quiet = ~attempts.has_answer.astype(bool) & ~errors
    return {
        run: {"errors": int(errors[group.index].sum()), "no_answer": int(quiet[group.index].sum())}
        for run, group in attempts.groupby("run")
    }


def spread(means: Mapping[str, float], harnesses: Iterable[str]) -> float:
    """Return the best minus the worst mean among *harnesses*."""
    values = [means[h] for h in harnesses]
    return max(values) - min(values)


def october_date_effects(
    dated: pd.DataFrame, undated: pd.DataFrame, reform: set[str]
) -> dict[str, dict[str, object]]:
    """Return the exam-date effect in OpenCode's first runs, on all and on reform tasks.

    *undated* holds the October runs without the exam date, re-read by the same
    collector as every other run. Tasks cut in either run are dropped, as for the
    effects of :data:`DATE_PAIRS`; the ``cuts as zeros`` rows keep them with the zero
    they scored.
    """
    effects: dict[str, dict[str, object]] = {}
    for label, (dated_run, undated_run) in OCTOBER_DATE_PAIRS.items():
        old, new = undated[undated.run == undated_run], dated[dated.run == dated_run]
        for name, tasks in (("all", set(old.task)), ("reform", reform)):
            for suffix, a, b in (
                ("", old, new),
                (", cuts as zeros", old.assign(exception=None), new.assign(exception=None)),
            ):
                effect = date_effect(a, b, label, tasks)
                effects[f"{label} {name}{suffix}"] = {
                    k: 100 * float(v) if k in ("diff", "low", "high") else v
                    for k, v in effect.items()
                }
    return effects


def token_reward_relation(runs: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Describe, per column of the main table, how reward goes with tokens across harnesses.

    Five harnesses give five points per column, so this is a description (rank
    agreement and ranges), not a test: ``spearman`` is the rank correlation of mean
    tokens per task with mean reward, ``token_ratio`` the most over the fewest tokens
    and ``reward_spread`` the best minus the worst reward in points.
    """
    out: dict[str, dict[str, object]] = {}
    for arm in TABLE_ARMS:
        names = [run_name(h, arm) for h in AGENTS]
        tokens = runs.tokens[names].set_axis(list(AGENTS))
        reward = runs["mean"][names].set_axis(list(AGENTS))
        most = str(tokens.idxmax())
        out[arm] = {
            "spearman": float(tokens.rank().corr(reward.rank())),
            "tokens_min": float(tokens.min()),
            "tokens_max": float(tokens.max()),
            "token_ratio": float(tokens.max() / tokens.min()),
            "reward_spread": float(reward.max() - reward.min()),
            "by_tokens": list(tokens.sort_values(ascending=False).index),
            "by_reward": list(reward.sort_values(ascending=False).index),
            "most_tokens": most,
            "most_tokens_reward_rank": int(reward.rank(ascending=False)[most]),
        }
    return out


def failed_range(runs: pd.DataFrame) -> dict[str, object]:
    """Return the fewest and most failed attempts among the main table's cells.

    An attempt counts when it ended in an error or finished without an answer file.
    Only an attempt without an answer scores zero; one that ended in an error is
    graded on the answer it left, if any.
    """
    names = ["direct"] + [run_name(h, arm) for h in AGENTS for arm in TABLE_ARMS]
    lost = (runs.failed + runs.no_answer)[names]
    return {
        "min": int(lost.min()),
        "max": int(lost.max()),
        "max_run": str(lost.idxmax()),
        "cells": {name: int(value) for name, value in lost.items()},
    }


def usage_lines(usage: dict) -> list[str]:
    """Render the tool-mix counts of ``usage.json`` as a table.
    """
    lines = [
        "## OpenCaseLaw tool use (`usage.json`)",
        "",
        "Shares are of all OpenCaseLaw calls in the run; other tools are everything that is "
        "neither a statute nor a decision tool (doctrine, citation checks). Calls per task "
        "by tool type are calls per task times the share, as the tool-use figure stacks them. "
        "`as_of` is the share of attempts that called OpenCaseLaw and passed a date at least "
        "once (unknown where the harness logs no arguments).",
        "",
        "| Run and prompt | Calls per task | Statute tools | Decision tools | Other tools "
        "| Statute / decision / other calls per task | `as_of` | Attempts without a call |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run, u in usage["ocl"].items():
        as_of = u["as_of_share_of_calling_attempts"]
        calls = u["calls_per_attempt"]
        statutes, decisions = u["share"]["legislation"], u["share"]["decisions"]
        rest = 1 - statutes - decisions
        lines.append(
            f"| {run} | {calls:.1f} | {statutes:.0%} | {decisions:.0%} | {rest:.0%} | "
            f"{calls * statutes:.1f} / {calls * decisions:.1f} / {calls * rest:.1f} | "
            f"{'unknown' if as_of is None else f'{as_of:.0%}'} | "
            f"{u['attempts_without_calls']} |"
        )
    return lines


def error_rerun_lines(entries: Iterable[Mapping], *, tasks: int) -> list[str]:
    """Render the replaced attempts as a table.

    Each of *entries* (``reruns.json``) lists the attempts of one
    original run that ended on an infrastructure error, each with its reward before and
    after its rerun and whether the rerun replaced it. The shift is what the replaced
    attempts move the mean of a run of *tasks* tasks, in points.
    """
    entries = list(entries)
    listed = sum(len(e["attempts"]) for e in entries)
    replaced = sum(a["replaced"] for e in entries for a in e["attempts"])
    lines = [
        "## Attempts replaced after an infrastructure error",
        "",
        "One rule for every harness: an attempt that ended on an infrastructure error "
        "(provider, router, gateway, legal server) is rerun once and replaced, whether or "
        "not it left an answer; an attempt that ended by the harness's own behaviour or the "
        "time limit keeps its result, and so does one whose rerun failed on infrastructure "
        f"again. {listed} attempts were rerun, {replaced} replaced. Before and after are the "
        "mean rewards of the replaced attempts; the shift is what they move the run's mean.",
        "",
        "| Run | Prompt | Rerun | Replaced | Kept | Before | After | Shift of the run |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        swapped = [a for a in entry["attempts"] if a["replaced"]]
        before = sum(a["original_reward"] for a in swapped)
        after = sum(a["rerun_reward"] for a in swapped)
        n = max(len(swapped), 1)
        prompt = "with the date" if entry["split"] == "dated" else "without the date"
        lines.append(
            f"| {', '.join(entry['runs'])} | {prompt} | {len(entry['attempts'])} | "
            f"{len(swapped)} | {len(entry['attempts']) - len(swapped)} | "
            f"{100 * before / n:.1f} | {100 * after / n:.1f} | "
            f"{100 * (after - before) / tasks:+.2f} |"
        )
    return lines


def run_table(attempts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Return per-run means, intervals, tokens and failures, plus the bootstrap draws."""
    matrix = reward_matrix(attempts)
    draws = bootstrap_means(matrix.to_numpy(dtype=float), RESAMPLES, SEED)
    tokens = tokens_per_task(attempts)
    fails = failures(attempts)
    rows = []
    for i, run in enumerate(matrix):
        low, high = interval(draws[:, i], LEVEL)
        group = attempts[attempts.run == run]
        rows.append(
            {
                "run": run,
                "mean": 100 * matrix[run].mean(),
                "low": 100 * low,
                "high": 100 * high,
                "tokens": float(tokens[run]),
                "cut": int((group.exception == UNGRADED_ZERO_EXCEPTION).sum()),
                "failed": fails[run]["errors"],
                "no_answer": fails[run]["no_answer"],
            }
        )
    return pd.DataFrame(rows).set_index("run"), matrix, draws


def summary(runs: pd.DataFrame, differences: dict[str, dict[str, float]]) -> dict[str, object]:
    """Return the headline ranges, spreads and rankings of the main table."""
    out: dict[str, object] = {"columns": {}}
    for arm in TABLE_ARMS:
        means = {h: float(runs["mean"][run_name(h, arm)]) for h in AGENTS}
        out["columns"][arm] = {
            "ranking": sorted(AGENTS, key=lambda h: -means[h]),
            "spread_first_four": spread(means, FIRST_FOUR),
            "spread_all": spread(means, AGENTS),
        }
    gains = {h: differences[f"{run_name(h, 'ocl')} - {h}"]["diff"] for h in AGENTS}
    over_es = {h: differences[" - ".join(ocl_over_es_pair(h))]["diff"] for h in AGENTS}
    loops = {h: differences[f"{h} - direct"]["diff"] for h in AGENTS}
    out["ocl_gain"] = gains
    out["ocl_gain_first_four"] = [
        min(gains[h] for h in FIRST_FOUR),
        max(gains[h] for h in FIRST_FOUR),
    ]
    out["ocl_over_es"] = over_es
    out["best_loop_over_direct"] = max(loops, key=loops.get)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dated", type=Path, required=True)
    parser.add_argument("--undated", type=Path, required=True)
    parser.add_argument("--reform-tasks", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument(
        "--usage", type=Path, help="tool counts from usage.json"
    )
    parser.add_argument(
        "--error-reruns",
        type=Path,
        help="November replacement scores from reruns.json",
    )
    parser.add_argument(
        "--october-undated",
        type=Path,
        help="OpenCode's October runs without the exam date",
    )
    args = parser.parse_args()
    configure_logging()

    dated = load_runs(args.dated)
    undated = load_runs(args.undated)
    reform = set(args.reform_tasks.read_text().split())

    runs, matrix, draws = run_table(dated)
    column = {run: i for i, run in enumerate(matrix)}
    differences = {}
    for name, (a, b) in comparisons(changed_runs(dated)).items():
        samples = draws[:, column[a]] - draws[:, column[b]]
        low, high = interval(samples, LEVEL)
        differences[name] = {
            "diff": 100 * float(matrix[a].mean() - matrix[b].mean()),
            "low": 100 * low,
            "high": 100 * high,
            "token_ratio": float(runs.tokens[a] / runs.tokens[b]),
        }
    undated_runs, _, _ = run_table(undated)

    date = {}
    for label, (dated_run, undated_run) in DATE_PAIRS.items():
        old, new = undated[undated.run == undated_run], dated[dated.run == dated_run]
        for name, tasks in (("all", set(undated.task)), ("reform", reform)):
            effect = date_effect(old, new, label, tasks)
            date[f"{label} {name}"] = {
                k: 100 * float(v) if k in ("diff", "low", "high") else v for k, v in effect.items()
            }
        # Cut attempts kept, as the zeros they score.
        both = pd.concat([old.assign(run="undated"), new.assign(run="dated")])
        both_matrix = reward_matrix(both)
        samples = bootstrap_means(both_matrix.to_numpy(dtype=float), RESAMPLES, SEED)
        i, j = list(both_matrix).index("dated"), list(both_matrix).index("undated")
        low, high = interval(samples[:, i] - samples[:, j], LEVEL)
        diff = both_matrix["dated"].mean() - both_matrix["undated"].mean()
        date[f"{label} all, cuts as zeros"] = {
            "diff": 100 * float(diff),
            "low": 100 * low,
            "high": 100 * high,
            "n": len(both_matrix),
        }

    october = {}
    if args.october_undated:
        october = october_date_effects(dated, pd.read_parquet(args.october_undated), reform)

    every_run = distinct_runs(pd.concat([dated, undated.assign(run=undated.run + " undated")]))
    report = {
        "tasks": len(matrix),
        "dated_runs": runs.round(4).reset_index().to_dict("records"),
        "undated_runs": undated_runs.round(4).reset_index().to_dict("records"),
        "differences": differences,
        "summary": summary(runs, differences),
        "date_effects": date,
        "october_date_effects": october,
        "judge_noise": judge_noise(every_run),
        "score_rereads": score_rereads(every_run),
        "statute_shares": statute_shares(differences),
        "token_parts": token_parts(dated).round(1).to_dict("index"),
        "token_reward": token_reward_relation(runs),
        "failed_range": failed_range(runs),
        "reform_tasks": len(reform),
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2))
    sections = [markdown(report, runs, undated_runs)]
    if args.error_reruns:
        entries = json.loads(args.error_reruns.read_text())
        sections.append("\n".join(error_rerun_lines(entries, tasks=len(matrix))))
    if args.usage:
        sections.append("\n".join(usage_lines(json.loads(args.usage.read_text()))))
    args.markdown.write_text("\n\n".join(sections) + "\n")
    logger.info("Wrote %s and %s", args.json, args.markdown)


def markdown(report: dict, runs: pd.DataFrame, undated_runs: pd.DataFrame) -> str:
    """Render ``numbers.md`` from the report."""
    lines = [
        "# Numbers behind the LEXam-hard agents post",
        "",
        f"Written by `scripts/blog_numbers.py` from {report['tasks']} tasks per run, using the "
        "released comparison tables. Rewards and differences are in points "
        "(mean judge reward x 100); intervals are 95% paired bootstrap intervals over tasks "
        "(10,000 resamples, seed 0, one resample for every run). Tokens per task are the "
        "provider-reported input (prompt) plus output (completion) tokens, summed over every "
        "model request of an attempt and averaged over tasks; input includes tokens read from "
        "the provider's cache and output includes reasoning tokens (section Token composition).",
        "",
        "Run sources: OpenCode = the November reruns at `medium` effort (Nov 4 to 8); "
        "mini-swe-agent's `mini` and `mini-ocl` = the November reruns with the gateway fix, "
        "its other runs from October; DeerFlow = October runs with the November reruns of "
        "the attempts the provider errors hit swapped in; Mike = November; Hermes and the "
        "direct call = October. `@oct` marks a first-draft run from the earlier window "
        "(Sep 29 to Oct 14): mini-swe-agent's for comparisons inside that window (ablation, "
        "exam date), OpenCode's (`xhigh`, the model default, because OpenCode sent no "
        "effort) and DeerFlow's only to measure what the reruns changed.",
        "",
        "## Runs with the exam date in the prompt",
        "",
        "| Run | Reward | 95% CI | Tokens per task | Cut | Errors | No answer |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run, row in runs.sort_values("mean", ascending=False).iterrows():
        lines.append(
            f"| {run} | {row['mean']:.1f} | [{row.low:.1f}, {row.high:.1f}] | "
            f"{row.tokens:,.0f} | {row.cut:.0f} | {row.failed:.0f} | {row.no_answer:.0f} |"
        )
    lines += [
        "",
        "## Runs without the exam date",
        "",
        "| Run | Reward | 95% CI | Tokens per task |",
    ]
    lines.append("| --- | --- | --- | --- |")
    for run, row in undated_runs.sort_values("mean", ascending=False).iterrows():
        lines.append(
            f"| {run} | {row['mean']:.1f} | [{row.low:.1f}, {row.high:.1f}] | {row.tokens:,.0f} |"
        )
    lines += token_lines(report)
    s = report["summary"]
    lines += ["", "## Summary of the main table", ""]
    for arm, col in s["columns"].items():
        lines.append(
            f"- **{arm}:** ranking {' > '.join(col['ranking'])}; spread of the first four "
            f"harnesses {col['spread_first_four']:.1f}, of all five {col['spread_all']:.1f}."
        )
    first_four = s["ocl_gain_first_four"]
    lines += [
        f"- **OpenCaseLaw over no server:** {first_four[0]:+.1f} to {first_four[1]:+.1f} for "
        f"OpenCode, Hermes, mini-swe-agent and DeerFlow; Mike {s['ocl_gain']['mike']:+.1f}.",
        "- **OpenCaseLaw over entscheidsuche, both runs from one window "
        "(mini-swe-agent: its October pair):** "
        + ", ".join(f"{h} {v:+.1f}" for h, v in s["ocl_over_es"].items())
        + ".",
        f"- **Best agent loop over the direct call, no server:** {s['best_loop_over_direct']}.",
    ]
    lines += ["", "## Paired differences", "", "| a - b | Difference | 95% CI | Token ratio a/b |"]
    lines.append("| --- | --- | --- | --- |")
    for name, d in report["differences"].items():
        lines.append(
            f"| {name} | {d['diff']:+.1f} | [{d['low']:+.1f}, {d['high']:+.1f}] | "
            f"{d['token_ratio']:.2f} |"
        )
    shares = report["statute_shares"]
    lines += [
        "",
        "Share of OpenCaseLaw's gain over no server that its statute tools alone reach: "
        + ", ".join(f"{h} {share:.0%}" for h, share in shares.items())
        + ".",
        "",
        "## Exam-date effects (dated minus undated)",
        "",
        "OpenCode: both runs at `medium` in November; direct call and mini-swe-agent: both "
        "runs from October (`mini@oct` against the undated `mini`).",
        "",
        "| Run and tasks | Difference | 95% CI | Tasks |",
        "| --- | --- | --- | --- |",
    ]
    for name, d in report["date_effects"].items():
        lines.append(
            f"| {name} | {d['diff']:+.1f} | [{d['low']:+.1f}, {d['high']:+.1f}] | {d['n']} |"
        )
    if report.get("october_date_effects"):
        lines += [
            "",
            "## Exam-date effects in OpenCode's first runs (October, `xhigh`)",
            "",
            "Dated `@oct` run minus the October run without the exam date, both at the "
            "model's default effort. The November reruns at `medium` (table above) did not "
            "repeat them; the post quotes them only in its footnote on the run windows. Rows "
            "without a suffix drop the tasks whose model stream was cut in either run, the "
            "rule of every exam-date effect in the post; `cuts as zeros` keeps them.",
            "",
            "| Run and tasks | Difference | 95% CI | Tasks |",
            "| --- | --- | --- | --- |",
        ]
        for name, d in report["october_date_effects"].items():
            lines.append(
                f"| {name} | {d['diff']:+.1f} | [{d['low']:+.1f}, {d['high']:+.1f}] | {d['n']} |"
            )
    lines += [
        "",
        "## Judge noise",
        "",
        "Every distinct run counted once (a run kept under two names, or a first-draft run "
        "partly swapped into a corrected one, is left out).",
        "",
        "| Run | Answers with differing grades | Single-grading means | Spread "
        "| Judge SE of the mean |",
        "| --- | --- | --- | --- | --- |",
    ]
    for run, n in report["judge_noise"].items():
        means = ", ".join(f"{m:.1f}" for m in n["pass_means"])
        lines.append(
            f"| {run} | {n['varied']:.0%} | {means} | {n['pass_spread']:.1f} | "
            f"{n['judge_se']:.2f} |"
        )
    rereads = report["score_rereads"]
    lines += [
        "",
        "## Judge scores re-read from the stored judgments",
        "",
        f"The original collector read each grading's score again from the judge's "
        f"text: the last `[[x]]` with x in [0, 1]. Of {rereads['gradings']:,} gradings, "
        f"{rereads['rescored']} now read a different score (the verifier's parser scored "
        f"two-decimal scores such as `[[0.65]]` as 0 and took the first `[[...]]`), and "
        f"{rereads['unscored']} carry no score and are left out of their answer's mean "
        f"instead of counting as 0. Run means change by {rereads['smallest_change']:+.2f} "
        f"to {rereads['largest_change']:+.2f} points.",
        "",
        "| Run | Gradings | Re-read to another score | Without a score | Change in mean |",
        "| --- | --- | --- | --- | --- |",
    ]
    for run, r in sorted(rereads["runs"].items()):
        lines.append(
            f"| {run} | {r['gradings']:,} | {r['rescored']} | {r['unscored']} | "
            f"{r['change']:+.2f} |"
        )
    return "\n".join(lines)


def token_lines(report: dict) -> list[str]:
    """Render what the token counts are made of, how reward goes with them, and failures."""
    parts = report["token_parts"]
    lines = [
        "",
        "## Token composition (mean per task, runs with the exam date)",
        "",
        "Total = input + output, the count every table and figure uses. Cached is the part of "
        "the input the provider read from its cache; reasoning is the part of the output.",
        "",
        "| Run | Total | Input | of which cached | Output | of which reasoning | Input share "
        "| Cached share of input |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run, p in sorted(parts.items(), key=lambda item: -item[1]["total"]):
        lines.append(
            f"| {run} | {p['total']:,.0f} | {p['input']:,.0f} | {p['cached']:,.0f} | "
            f"{p['output']:,.0f} | {p['reasoning']:,.0f} | {p['input'] / p['total']:.0%} | "
            f"{p['cached'] / p['input']:.0%} |"
        )
    for label, arms in (("with a legal server", ("es", "ocl")), ("without a server", ("none",))):
        cells = [parts[run_name(h, arm)] for h in AGENTS for arm in arms]
        shares = [c["input"] / c["total"] for c in cells]
        cached = [c["cached"] / c["input"] for c in cells]
        reasoning = [c["reasoning"] / c["output"] for c in cells]
        lines += [
            "",
            f"Main-table agent cells {label}: input is {min(shares):.0%} to {max(shares):.0%} of "
            f"all tokens, {min(cached):.0%} to {max(cached):.0%} of the input is cached, and "
            f"{min(reasoning):.0%} to {max(reasoning):.0%} of the output is reasoning.",
        ]
    direct = parts["direct"]
    lines += [
        "",
        f"Direct call: {direct['input']:,.0f} input and {direct['output']:,.0f} output tokens "
        f"({direct['reasoning']:,.0f} reasoning).",
        "",
        "## Reward against tokens across the five harnesses",
        "",
        "Five points per column, so the rank correlation describes the figure and tests nothing.",
        "",
        "| Column | Spearman rank correlation | Tokens, fewest to most | Ratio | Reward spread "
        "| Order by tokens | Order by reward |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm, r in report["token_reward"].items():
        lines.append(
            f"| {arm} | {r['spearman']:+.1f} | {r['tokens_min']:,.0f} to {r['tokens_max']:,.0f} | "
            f"{r['token_ratio']:.1f}x | {r['reward_spread']:.1f} | "
            f"{' > '.join(r['by_tokens'])} | {' > '.join(r['by_reward'])} |"
        )
    failed = report["failed_range"]
    lines += [
        "",
        "## Failed attempts in the main table's cells",
        "",
        "Attempts that ended in an error plus attempts that finished without an answer file "
        "(columns Errors and No answer of the first table). An attempt without an answer "
        "scores zero; one that ended in an error is graded on the answer it left. Of 518 per "
        f"cell: "
        f"{failed['min']} to {failed['max']} (most: {failed['max_run']}). Per cell: "
        + ", ".join(f"{name} {value}" for name, value in failed["cells"].items())
        + ".",
    ]
    return lines


if __name__ == "__main__":
    main()
