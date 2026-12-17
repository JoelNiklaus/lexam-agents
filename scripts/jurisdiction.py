"""OpenCaseLaw minus no server, paired within LEXam-hard labels (Appendix D)."""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from scripts.bootstrap_lexam_ci import reward_matrix, summarize
from scripts.lexam_blog_data import (
    AGENTS,
    HARNESS_NAMES,
    LEVEL,
    RESAMPLES,
    SEED,
    run_name,
)


def gains(scores):
    """Keep the sign of OpenCaseLaw minus baseline even when baseline wins."""
    _, pairs = summarize(scores, RESAMPLES, SEED, LEVEL)
    by_pair = pairs.set_index(["a", "b"])
    result = {}
    for agent in AGENTS:
        ocl = run_name(agent, "ocl")
        if (ocl, agent) in by_pair.index:
            row = by_pair.loc[(ocl, agent), :]
            diff, low, high = row["diff"], row.low, row.high
        else:
            row = by_pair.loc[(agent, ocl), :]
            diff, low, high = -row["diff"], -row.high, -row.low
        result[agent] = f"{100 * diff:+z.1f} [{100 * low:z.1f}, {100 * high:z.1f}]"
    return result


def table(scores, groups):
    header = [f"{name} ({len(ids)})" for name, ids in groups.items()]
    values = [gains(scores.loc[ids]) for ids in groups.values()]
    print("| Harness | " + " | ".join(header) + " |")
    print("| --- |" + " ---: |" * len(groups))
    for agent in AGENTS:
        cells = " | ".join(column[agent] for column in values)
        print(f"| {HARNESS_NAMES[agent]} | {cells} |")
    print()


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dated", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    opts = parser.parse_args(args)
    labels = pd.read_parquet(opts.benchmark, columns=["id", "course", "jurisdiction"])
    labels.index = labels.id.map(
        lambda x: (
            "lexam-openquestion-" + hashlib.sha256(x.encode("utf-8")).hexdigest()[:12]
        )
    )
    runs = [run_name(a, arm) for a in AGENTS for arm in ("none", "ocl")]
    scores = reward_matrix(pd.read_parquet(opts.dated))[runs]
    if not labels.index.is_unique or set(labels.index) != set(scores.index):
        raise ValueError("Benchmark task IDs must match dated scores one to one")
    labels = labels.reindex(scores.index)
    jurisdictions = ("Swiss", "International", "Generic")
    courses = ("Internationales Privatrecht", "US Business Law")
    intl = labels[labels.jurisdiction == "International"]
    if set(labels.jurisdiction) != set(jurisdictions) or not set(courses) <= set(
        intl.course
    ):
        raise ValueError("Benchmark lacks expected jurisdiction or course labels")
    table(
        scores,
        {name: labels.index[labels.jurisdiction == name] for name in jurisdictions},
    )
    table(scores, {name: intl.index[intl.course == name] for name in courses})


if __name__ == "__main__":
    main()
