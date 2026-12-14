"""Draw five figures from the released scores and aggregate usage counts."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerLine2D, HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.figure_check import save_checked
from harness.logs import configure_logging
from scripts.bootstrap_lexam_ci import bootstrap_means, interval, reward_matrix
from scripts.lexam_blog_data import (
    ABLATION_WINDOW,
    AGENTS,
    DATE_PAIRS,
    HARNESS_COLORS,
    HARNESS_MARKERS,
    HARNESS_NAMES,
    LEVEL,
    RESAMPLES,
    SEED,
    date_effect,
    load_runs,
    run_name,
    split_run,
    tokens_per_task,
)

logger = logging.getLogger("plot_lexam_blog")

WIDTH = 8.0
GREY = "#595959"
#: What every whisker in these figures is; each figure's note ends with it.
WHISKERS = "Capped whiskers: 95% bootstrap intervals over tasks."
NOTE = f"518 LEXam-hard tasks, Qwen3.8-27B at medium effort. {WHISKERS}"
WHISKER_LABEL = "95% bootstrap interval over tasks"
SERVER_ROWS = {
    "none": "no legal server",
    "es": "entscheidsuche (court decisions)",
    "fedlex": "Fedlex (federal statutes)",
    "ocl-statutes": "OpenCaseLaw, statute tools only",
    "es-fedlex": "entscheidsuche + Fedlex",
    "ocl": "OpenCaseLaw, all tools",
}
#: Vertical offset of each harness in the server figure. Its runs come from the
#: harness's ablation window (``ABLATION_WINDOW``), which the post states in a footnote.
SERVER_SHIFTS = {"opencode": -0.19, "mini": 0.19}
#: Tool types of the tool-use figure: column of :func:`tool_use_rows`, legend label, colour.
#: The colours are none of the harness colours, which stay reserved for harnesses.
TOOL_TYPES = (
    ("statutes", "statute tools", "#3b4a5a"),
    ("decisions", "decision tools", "#56B4E9"),
    ("other", "other tools (doctrine, citation checks)", "#c8ced3"),
)

#: The style of every figure; :func:`apply_style` sets it, so importing this module
#: leaves matplotlib's defaults alone.
STYLE = {
    "font.size": 12,
    "axes.labelsize": 12.5,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#8a9299",
    "axes.grid": True,
    "axes.grid.axis": "x",
    "grid.color": "#eceff2",
    "axes.axisbelow": True,
}


def apply_style() -> None:
    """Set the figure style of the post in matplotlib's rcParams."""
    plt.rcParams.update(STYLE)


class Stats:
    """Run means and paired-difference intervals from one bootstrap over tasks."""

    def __init__(self, attempts: pd.DataFrame) -> None:
        self.matrix = reward_matrix(attempts)
        self.draws = bootstrap_means(self.matrix.to_numpy(dtype=float), RESAMPLES, SEED)
        self.column = {run: i for i, run in enumerate(self.matrix)}
        self.tokens = tokens_per_task(attempts)

    def mean(self, run: str) -> tuple[float, float, float]:
        """Return the mean and interval of *run* in points."""
        low, high = interval(self.draws[:, self.column[run]], LEVEL)
        return 100 * self.matrix[run].mean(), 100 * low, 100 * high

    def diff(self, a: str, b: str) -> tuple[float, float, float]:
        """Return ``a - b`` and its paired interval in points."""
        samples = self.draws[:, self.column[a]] - self.draws[:, self.column[b]]
        low, high = interval(samples, LEVEL)
        return 100 * (self.matrix[a].mean() - self.matrix[b].mean()), 100 * low, 100 * high


def new_figure(height: float, title: str, *, note: str = NOTE, panels: int = 1, width_ratios=None):
    """Return a figure and axes with a left-aligned title and setup note above the axes.

    The layout engine keeps the top band free for the two lines of text; the
    legend, when there is one, goes under the axes.
    """
    figure = plt.figure(figsize=(WIDTH, height), layout="constrained")
    band = 0.72 / height
    figure.get_layout_engine().set(rect=(0, 0, 1, 1 - band))
    axes = (
        figure.subplots(1, panels, sharey=True, width_ratios=width_ratios)
        if panels > 1
        else figure.add_subplot()
    )
    figure.text(0.015, 1 - 0.24 / height, title, fontsize=15, fontweight="bold", va="center")
    figure.text(0.015, 1 - 0.53 / height, note, fontsize=10, color=GREY, va="center")
    return figure, axes


class ArrowHandler(HandlerPatch):
    """Draw a legend entry as the arrow that marks a gain in the headline figure."""

    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        arrow = FancyArrowPatch(
            (-xdescent, height / 2 - ydescent),
            (width - xdescent, height / 2 - ydescent),
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.8,
            color=orig_handle.get_edgecolor(),
            shrinkA=0,
            shrinkB=0,
        )
        arrow.set_transform(trans)
        return [arrow]


def legend_below(figure: plt.Figure, handles: list, ncol: int) -> None:
    """Place a frameless legend under the axes, outside the data."""
    handler_map: dict = {FancyArrowPatch: ArrowHandler()}
    for handle in handles:
        if handle.get_label() == WHISKER_LABEL:
            handler_map[handle] = HandlerLine2D(numpoints=2)  # a cap at each end
    figure.legend(
        handles=handles,
        loc="outside lower center",
        ncol=ncol,
        frameon=False,
        handler_map=handler_map,
    )


def whisker_handle() -> Line2D:
    """Return a legend handle that shows a capped interval whisker."""
    return Line2D(
        [],
        [],
        color=GREY,
        linewidth=1.8,
        marker="|",
        markersize=9,
        markeredgewidth=1.8,
        label=WHISKER_LABEL,
    )


def point(color: str, marker: str, *, hollow: bool = False, label: str = "") -> Line2D:
    """Return a legend handle for one marker style."""
    return Line2D(
        [],
        [],
        linestyle="none",
        marker=marker,
        markersize=10,
        markeredgewidth=2,
        markerfacecolor="white" if hollow else color,
        markeredgecolor=color,
        label=label,
    )


def dot(axes, x, y, color, marker, *, xerr=None, yerr=None, hollow=False, size=130) -> None:
    """Draw one point with its interval whisker, capped at both ends."""
    axes.errorbar(
        [x],
        [y],
        xerr=xerr,
        yerr=yerr,
        fmt="none",
        ecolor=color,
        elinewidth=1.8,
        capsize=4.5,
        capthick=1.8,
        zorder=2,
    )
    axes.scatter(
        [x],
        [y],
        s=size,
        marker=marker,
        facecolors="white" if hollow else color,
        edgecolors=color,
        linewidths=2.2,
        zorder=3,
    )


def whisker(mean: float, low: float, high: float) -> np.ndarray:
    return np.array([[mean - low], [high - mean]])


def tokens_label(value: float, _: object) -> str:
    """Format a token count as 0, 5k or 1.5M."""
    if value == 0:
        return "0"
    return f"{value / 1e6:g}M" if value >= 1e6 else f"{value / 1e3:g}k"


def headline_figure(stats: Stats) -> plt.Figure:
    """Each harness without and with OpenCaseLaw, its gain as an arrow and a number.

    The arrow runs between the two interval whiskers, so it never hides them; the
    gain in points sits on the right of each row.
    """
    order = sorted(AGENTS, key=lambda h: -stats.mean(f"{h}-ocl")[0])
    gains = {h: stats.diff(f"{h}-ocl", h)[0] for h in AGENTS}
    figure, axes = new_figure(
        5.3,
        f"OpenCaseLaw adds {min(gains.values()):.0f} to {max(gains.values()):.0f} points "
        "to every harness",
    )
    for y, harness in enumerate(order):
        color = HARNESS_COLORS[harness]
        none, ocl = stats.mean(harness), stats.mean(f"{harness}-ocl")
        axes.add_patch(
            FancyArrowPatch(
                (none[2] + 0.6, y),
                (ocl[1] - 0.6, y),
                arrowstyle="-|>",
                mutation_scale=14,
                linewidth=1.8,
                color=color,
                alpha=0.55,
                shrinkA=0,
                shrinkB=0,
                zorder=1,
            )
        )
        dot(axes, none[0], y, color, "o", xerr=whisker(*none), hollow=True)
        dot(axes, ocl[0], y, color, "o", xerr=whisker(*ocl))
    direct = stats.mean("direct")[0]
    axes.axvline(direct, color=GREY, linestyle=(0, (4, 3)), linewidth=1.4, zorder=0)
    axes.set_yticks(range(len(order)), [HARNESS_NAMES[h] for h in order])
    axes.set_ylim(len(order) - 0.5, -0.6)
    axes.set_xlim(20, 55)
    axes.set_xlabel("mean judge reward (%)")
    axes.grid(False, axis="y")
    axes.tick_params(axis="y", length=0)
    right = axes.secondary_yaxis("right")
    right.set_yticks(range(len(order)), [f"{gains[h]:+.1f} points" for h in order])
    right.tick_params(axis="y", length=0)
    right.spines["right"].set_visible(False)
    legend_below(
        figure,
        [
            point(GREY, "o", hollow=True, label="no legal server"),
            point(GREY, "o", label="with OpenCaseLaw"),
            whisker_handle(),
            FancyArrowPatch(
                (0, 0), (1, 0), color=GREY, label="gain from OpenCaseLaw (points, at right)"
            ),
            Line2D(
                [],
                [],
                color=GREY,
                linestyle=(0, (4, 3)),
                label=f"direct call, no tools ({direct:.1f})",
            ),
        ],
        ncol=2,
    )
    return figure


#: The three panels of the tokens figure: run suffix and panel title.
TOKEN_PANELS = (
    ("", "no legal server (log scale)"),
    ("-es", "entscheidsuche"),
    ("-ocl", "OpenCaseLaw"),
)


def tokens_figure(stats: Stats) -> plt.Figure:
    """Reward against tokens per task: no server, entscheidsuche and OpenCaseLaw.

    Without a server the harnesses spend 5k to 435k tokens per task, so that panel
    uses a log scale; the two server panels share one linear scale up to 2.5M.
    """
    figure, panels = new_figure(
        5.3,
        "With a legal server, harnesses that use more tokens score higher",
        note=(
            "Tokens: input (cached included) + output (reasoning included). "
            "Whiskers: 95% bootstrap intervals."
        ),
        panels=3,
        width_ratios=(1.35, 1, 1),
    )
    bare = panels[0]
    for axes, (suffix, title) in zip(panels, TOKEN_PANELS, strict=True):
        for harness in AGENTS:
            run = harness + suffix
            mean = stats.mean(run)
            dot(
                axes,
                stats.tokens[run],
                mean[0],
                HARNESS_COLORS[harness],
                HARNESS_MARKERS[harness],
                yerr=whisker(*mean),
                size=58,
            )
        axes.set_title(title, loc="left", fontsize=12.5)
        axes.grid(True, axis="both")
        axes.xaxis.set_major_formatter(FuncFormatter(tokens_label))
    direct = stats.mean("direct")
    dot(bare, stats.tokens["direct"], direct[0], GREY, "X", yerr=whisker(*direct), size=58)
    bare.set_xscale("log")
    bare.set_xlim(3.5e3, 6e5)
    bare.xaxis.set_major_locator(FixedLocator([1e4, 1e5]))
    bare.xaxis.set_minor_locator(NullLocator())
    for axes in panels[1:]:
        axes.set_xlim(0, 2.6e6)
        axes.set_xticks([0, 1e6, 2e6])
    bare.set_ylim(20, 55)
    bare.set_ylabel("mean judge reward (%)")
    panels[1].set_xlabel("mean tokens per task (input plus output, over all model calls)")
    handles = [point(HARNESS_COLORS[h], HARNESS_MARKERS[h], label=HARNESS_NAMES[h]) for h in AGENTS]
    handles.append(point(GREY, "X", label="direct call, no tools"))
    legend_below(figure, handles, ncol=3)
    return figure


def tool_use_rows(usage: dict) -> pd.DataFrame:
    """Return per harness its OpenCaseLaw calls per task by tool type and its ``as_of`` share.

    *usage* is the report of ``usage.json``; the rows are the main table's
    OpenCaseLaw runs with the exam date. ``as_of`` is the percentage of attempts that
    called OpenCaseLaw and passed a date at least once, NaN where the harness logs
    no call arguments.
    """
    rows = {}
    for harness in AGENTS:
        run = usage["ocl"][f"{harness}-ocl dated"]
        calls = run["calls_per_attempt"]
        statutes, decisions = run["share"]["legislation"], run["share"]["decisions"]
        as_of = run["as_of_share_of_calling_attempts"]
        rows[harness] = {
            "calls": calls,
            "statutes": calls * statutes,
            "decisions": calls * decisions,
            "other": calls * (1 - statutes - decisions),
            "as_of": float("nan") if as_of is None else 100 * as_of,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def tooluse_figure(rows: pd.DataFrame) -> plt.Figure:
    """OpenCaseLaw calls per task stacked by tool type, and past-version lookups.

    A harness without a logged ``as_of`` share gets a hatched bar and a legend
    entry instead of a bar, so a missing value never reads as zero.
    """
    rows = rows.sort_values("calls", ascending=False)
    height = 4.6
    figure = plt.figure(figsize=(WIDTH, height), layout="constrained")
    figure.get_layout_engine().set(rect=(0, 0, 1, 1 - 0.72 / height))
    calls, as_of = figure.subplots(1, 2, sharey=True, width_ratios=(1.7, 1))
    figure.text(
        0.015,
        1 - 0.24 / height,
        "Most OpenCaseLaw calls fetch statute text",
        fontsize=15,
        fontweight="bold",
        va="center",
    )
    figure.text(
        0.015,
        1 - 0.53 / height,
        "Runs with OpenCaseLaw and the exam date in the prompt, 518 tasks each.",
        fontsize=10,
        color=GREY,
        va="center",
    )
    ys = np.arange(len(rows))
    left = np.zeros(len(rows))
    handles = []
    for column, label, color in TOOL_TYPES:
        calls.barh(ys, rows[column], left=left, height=0.62, color=color, label=label)
        handles.append(Patch(facecolor=color, label=label))
        left += rows[column].to_numpy()
    calls.set_title("calls per task, by tool type", loc="left", fontsize=12.5)
    calls.set_xlabel("mean OpenCaseLaw calls per task")
    calls.set_xlim(0, 70)
    calls.set_yticks(ys, [HARNESS_NAMES[h] for h in rows.index])
    calls.set_ylim(len(rows) - 0.45, -0.55)
    logged = rows.as_of.notna().to_numpy()
    as_of.barh(ys[logged], rows.as_of[logged], height=0.62, color=GREY)
    for y in ys[~logged]:
        as_of.fill_betweenx(
            [y - 0.31, y + 0.31],
            0,
            100,
            facecolor="white",
            edgecolor="#b5bcc2",
            hatch="///",
            linewidth=0,
        )
    handles.append(Patch(facecolor=GREY, label="attempts that asked for a past version"))
    missing = ", ".join(HARNESS_NAMES[h] for h in rows.index[~logged])
    if missing:
        handles.append(
            Patch(
                facecolor="white",
                edgecolor="#b5bcc2",
                hatch="///",
                label=f"not logged ({missing} records no call arguments)",
            )
        )
    as_of.set_title("past-version lookups (as_of)", loc="left", fontsize=12.5)
    as_of.set_xlabel("% of attempts with a call")
    as_of.set_xlim(0, 100)
    as_of.set_xticks([0, 25, 50, 75, 100])
    for axes in (calls, as_of):
        axes.grid(False, axis="y")
        axes.tick_params(axis="y", length=0)
    legend_below(figure, handles, ncol=2)
    return figure


def servers_figure(stats: Stats) -> plt.Figure:
    """OpenCode and mini-swe-agent with each legal-server setup, each inside one window."""
    figure, axes = new_figure(4.9, "Statutes carry most of the gain, court decisions add the rest")
    for y, setup in enumerate(SERVER_ROWS):
        for harness, shift in SERVER_SHIFTS.items():
            mean = stats.mean(run_name(harness, setup, ABLATION_WINDOW[harness]))
            dot(
                axes,
                mean[0],
                y + shift,
                HARNESS_COLORS[harness],
                HARNESS_MARKERS[harness],
                xerr=whisker(*mean),
                size=95,
            )
    axes.set_yticks(range(len(SERVER_ROWS)), list(SERVER_ROWS.values()))
    axes.set_ylim(len(SERVER_ROWS) - 0.45, -0.55)
    axes.set_xlim(20, 55)
    axes.set_xlabel("mean judge reward (%)")
    axes.grid(False, axis="y")
    axes.tick_params(axis="y", length=0)
    legend_below(
        figure,
        [
            point(HARNESS_COLORS[h], HARNESS_MARKERS[h], label=HARNESS_NAMES[h])
            for h in SERVER_SHIFTS
        ],
        ncol=2,
    )
    return figure


def date_figure(
    undated: pd.DataFrame, dated: pd.DataFrame, reform: set[str]
) -> tuple[plt.Figure, pd.DataFrame]:
    """Paired dated-minus-undated effect per setup, on all tasks and on reform tasks."""
    rows = []
    for label, (dated_run, undated_run) in DATE_PAIRS.items():
        old, new = undated[undated.run == undated_run], dated[dated.run == dated_run]
        rows.append(date_effect(old, new, label, set(undated.task)) | {"tasks": "all"})
        rows.append(date_effect(old, new, label, reform) | {"tasks": "reform"})
    effects = pd.DataFrame(rows)
    gains = effects[(effects.tasks == "all") & (effects.low > 0)]
    title = (
        "No setup gains clearly from the exam date"
        if gains.empty
        else f"The exam date helps {len(gains)} of {len(DATE_PAIRS)} setups clearly"
    )
    figure, axes = new_figure(
        5.2,
        title,
        note=f"Paired per task. {WHISKERS}",
    )
    styles = {"all": ("o", -0.2), "reform": ("s", 0.2)}
    for y, label in enumerate(DATE_PAIRS):
        color = HARNESS_COLORS[split_run(label)[0]]
        for tasks, (marker, shift) in styles.items():
            row = effects[(effects.run == label) & (effects.tasks == tasks)].iloc[0]
            diff, low, high = 100 * row["diff"], 100 * row.low, 100 * row.high
            dot(axes, diff, y + shift, color, marker, xerr=whisker(diff, low, high), size=80)
    axes.axvline(0, color=GREY, linewidth=1.2, zorder=0)
    labels = []
    for label in DATE_PAIRS:
        harness, setup = split_run(label)
        server = {"none": "", "es": " + entscheidsuche", "ocl": " + OpenCaseLaw"}[setup]
        labels.append(HARNESS_NAMES[harness] + server)
    axes.set_yticks(range(len(DATE_PAIRS)), labels)
    axes.set_ylim(len(DATE_PAIRS) - 0.45, -0.55)
    axes.set_xlim(-10, 10)
    axes.set_xticks(range(-9, 10, 3))
    axes.set_xlabel("reward with the exam date minus without (points)")
    axes.grid(False, axis="y")
    axes.tick_params(axis="y", length=0)
    legend_below(
        figure,
        [
            point(GREY, "o", label="all 518 tasks"),
            point(GREY, "s", label=f"the {len(reform)} tasks whose law changed after the exam"),
        ],
        ncol=2,
    )
    return figure, effects


def save(figure: plt.Figure, path: Path) -> None:
    """Save *figure* through the legibility check and close it."""
    save_checked(figure, path)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dated", type=Path, required=True)
    parser.add_argument("--undated", type=Path, required=True)
    parser.add_argument("--reform-tasks", type=Path, required=True)
    parser.add_argument(
        "--usage", type=Path, required=True, help="tool counts from usage.json"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure_logging()
    apply_style()

    dated = load_runs(args.dated)
    undated = load_runs(args.undated)
    reform = set(args.reform_tasks.read_text().split())
    stats = Stats(dated)
    save(headline_figure(stats), args.out / "headline.png")
    save(tokens_figure(stats), args.out / "tokens.png")
    save(
        tooluse_figure(tool_use_rows(json.loads(args.usage.read_text()))), args.out / "tooluse.png"
    )
    save(servers_figure(stats), args.out / "servers.png")
    figure, effects = date_figure(undated, dated, reform)
    save(figure, args.out / "date.png")
    logger.info("Date effects:\n%s", effects.round(3).to_string(index=False))
    logger.info("Wrote 5 figures to %s", args.out)


if __name__ == "__main__":
    main()
