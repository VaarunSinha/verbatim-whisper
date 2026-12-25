"""Draw the README chart from the saved scores, once for light pages and once for dark ones.

Run it with

    python -m experiments.chart
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import matplotlib

matplotlib.use("svg")
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from verbatim_whisper.metrics import Limits

from .workbench import RESULTS

CHOSEN = "mlp9 + cross1.5"


@dataclass(frozen=True)
class Theme:
    surface: str
    ink: str
    quiet_ink: str
    grid: str
    surgery: str
    second_pass: str


THEMES = {
    "light": Theme("#ffffff", "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"),
    "dark": Theme("#0d1117", "#efefef", "#9c9c9c", "#2b3138", "#338ced", "#e76624"),
}


def learner_practice_scores() -> dict[str, dict[str, float]]:
    """Every design that was run on the 600 learner practice clips, in percent."""
    designs = json.loads((RESULTS / "learner_round.json").read_text())
    for experiment in json.loads((RESULTS / "rounds.json").read_text()).values():
        designs |= experiment["practice_sets"].get("learner_practice", {})
    return {
        name: {key: 100 * rates[key] for key in ("fixed", "word_errors")}
        for name, rates in designs.items()
    }


def needs_second_pass(design: str) -> bool:
    """Habit removal ("a0.25") and gates also run Whisper without the surgery or without audio."""
    return " a0" in design or "gate" in design


def draw(axes: Axes, theme: Theme) -> None:
    scores = learner_practice_scores()
    plain, chosen = scores.pop("untouched"), scores.pop(CHOSEN)
    limits = Limits()
    most_wrong_words = plain["word_errors"] + 100 * limits.extra_word_errors

    x_range, y_range = (4.6, 7.0), (0, 8.6)
    corner = (x_range[0], y_range[0])
    size = (most_wrong_words - x_range[0], 100 * limits.fixed)
    axes.add_patch(Rectangle(corner, *size, facecolor=theme.surgery, alpha=0.10, linewidth=0))
    axes.text(x_range[0] + 0.04, 0.22, "Within both limits", color=theme.quiet_ink, fontsize=10)

    def dots(points: list[dict[str, float]], color: str, label: str, size: int = 70) -> None:
        axes.scatter(
            [p["word_errors"] for p in points],
            [p["fixed"] for p in points],
            s=size, color=color, edgecolor=theme.surface, linewidth=1.5, label=label, zorder=3,
        )  # fmt: skip

    one_pass = [rates for name, rates in scores.items() if not needs_second_pass(name)]
    two_passes = [rates for name, rates in scores.items() if needs_second_pass(name)]
    dots([*one_pass, chosen], theme.surgery, "Surgery only")
    dots(two_passes, theme.second_pass, "Surgery + a second pass")
    dots([plain], theme.quiet_ink, "Plain Whisper")
    dots([chosen], theme.surgery, "_chosen", size=190)

    for name, point, offset in (
        ("Plain Whisper", plain, (12, -4)),
        ("Chosen design", chosen, (-12, -20)),
    ):
        axes.annotate(
            name, (point["word_errors"], point["fixed"]), offset, textcoords="offset points",
            color=theme.ink, fontsize=11, fontweight="bold",
            ha="left" if offset[0] > 0 else "right",
        )  # fmt: skip

    axes.set(xlim=x_range, ylim=y_range)
    axes.set_xlabel("Words transcribed wrong (%)", color=theme.quiet_ink, fontsize=11)
    axes.set_ylabel("Mistakes silently fixed (%)", color=theme.quiet_ink, fontsize=11)
    axes.grid(color=theme.grid, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=theme.quiet_ink, length=0, labelsize=10)
    axes.spines[:].set_visible(False)
    legend = axes.legend(loc="upper right", frameon=False, fontsize=10, handletextpad=0.3)
    plt.setp(legend.get_texts(), color=theme.ink)


def main() -> None:
    plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "svg.hashsalt": "1"})
    for name, theme in THEMES.items():
        figure, axes = plt.subplots(figsize=(8, 4.6), facecolor=theme.surface, layout="constrained")
        axes.set_facecolor(theme.surface)
        draw(axes, theme)
        figure.savefig(RESULTS / f"tradeoff-{name}.svg", metadata={"Date": None})
        plt.close(figure)


if __name__ == "__main__":
    main()
