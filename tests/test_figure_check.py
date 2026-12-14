"""Tests for the draw-time legibility check that every saved figure goes through."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from harness.figure_check import FigureLegibilityError, check_legibility, save_checked


def base_figure():
    figure, axes = plt.subplots(figsize=(8, 4.5))
    axes.scatter([1, 2, 3], [1, 2, 3], s=80)
    axes.set_xlim(0.5, 4)
    axes.set_ylim(0, 4)
    # Tick labels at the corner where both axes start would touch each other.
    axes.set_xticks([1, 2, 3])
    axes.set_yticks([1, 2, 3])
    axes.set_xlabel("x label")
    axes.set_ylabel("y label")
    return figure, axes


def test_a_clean_figure_passes_and_is_saved(tmp_path: Path) -> None:
    figure, axes = base_figure()
    axes.text(3.3, 0.5, "clear of every point")
    path = save_checked(figure, tmp_path / "clean.png")
    assert path.exists()


def test_overlapping_texts_are_named() -> None:
    figure, axes = base_figure()
    axes.text(0.6, 3.5, "first label")
    axes.text(0.7, 3.5, "second label")
    with pytest.raises(FigureLegibilityError, match="'first label' overlaps 'second label'"):
        check_legibility(figure)


def test_text_on_a_point_fails() -> None:
    figure, axes = base_figure()
    axes.text(2, 2, "on the dot")
    with pytest.raises(FigureLegibilityError, match="'on the dot' overlaps scatter"):
        check_legibility(figure)


def test_text_on_a_line_or_error_bar_fails() -> None:
    figure, axes = base_figure()
    axes.axvline(0.7, color="grey")
    axes.errorbar([3.5], [3.5], yerr=[0.4], fmt="none")
    axes.text(0.65, 1.0, "on the line")
    axes.text(3.45, 3.4, "on the bar")
    with pytest.raises(FigureLegibilityError) as error:
        check_legibility(figure)
    assert "'on the line' overlaps line" in str(error.value)
    assert "'on the bar' overlaps lines" in str(error.value)


def test_a_legend_over_data_fails() -> None:
    figure, axes = base_figure()
    axes.scatter([0.7], [3.7], s=80, label="a point under the legend")
    axes.legend(loc="upper left")
    with pytest.raises(FigureLegibilityError, match="the legend overlaps scatter"):
        check_legibility(figure)


def test_fonts_are_measured_at_display_width() -> None:
    figure, _axes = base_figure()
    figure.set_size_inches(16, 9)  # shown at 8 in, so every font renders at half size
    with pytest.raises(FigureLegibilityError, match=r"renders at 5\.0 pt"):
        check_legibility(figure)


def test_text_off_the_canvas_fails() -> None:
    figure, _axes = base_figure()
    figure.text(0.98, 0.5, "cut off at the right edge")
    with pytest.raises(FigureLegibilityError, match="runs off the canvas"):
        check_legibility(figure)


def test_tick_labels_outside_the_view_are_ignored() -> None:
    figure, axes = base_figure()
    axes.set_xticks([-10, 1, 2, 3, 40])
    axes.set_xlim(0.5, 4)
    check_legibility(figure)


def test_a_crowded_legend_fails() -> None:
    figure, axes = base_figure()
    for i in range(9):
        axes.plot([], [], label=f"series {i}")
    figure.legend(loc="outside right upper")
    with pytest.raises(FigureLegibilityError, match="9 entries"):
        check_legibility(figure)


def test_overlapping_points_fail() -> None:
    figure, axes = base_figure()
    axes.scatter([1.02], [1.0], s=80, marker="^")
    with pytest.raises(FigureLegibilityError, match="two points overlap"):
        check_legibility(figure)
