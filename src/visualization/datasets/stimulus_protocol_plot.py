# src/visualization/datasets/stimulus_protocol_plot.py

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.axes import Axes
import numpy as np

from src.visualization.core import BasePlot
from src.visualization.core.style import apply_style


# ── Public data contract ───────────────────────────────────────────────────


@dataclass
class ProtocolPhase:
    """One phase block on the timeline.

    Args:
        name:     Label drawn inside the box.
        start:    Start time in seconds.
        end:      End time in seconds.  Set equal to ``start`` for an
                  instantaneous event (rendered as a vertical arrow + label).
        dashed:   Whether to draw the box with a dashed border (e.g.
                  variable-duration or optional phases).
        category: Colour bucket.  Matched against the ``colors`` dict passed
                  to ``StimulusProtocolPlot``; falls back to ``'default'``.
    """
    name: str
    start: float
    end: float
    dashed: bool = False
    category: str = "default"

    @property
    def is_instant(self) -> bool:
        return self.start == self.end


@dataclass
class ProtocolRow:
    """One complete trial timeline.

    Args:
        label:  Dataset / condition name (used as the figure title).
        phases: Ordered list of phases.
    """
    label: str
    phases: list[ProtocolPhase] = field(default_factory=list)


# ── Lane assignment ────────────────────────────────────────────────────────

def _assign_lanes(
    phases: list[ProtocolPhase],
) -> tuple[list[tuple[ProtocolPhase, int]], int]:
    """Assign each non-instant phase to the lowest lane where it fits.

    Returns:
        (phase_lane_pairs, n_lanes)
    """
    # lane_end[i] = rightmost end-time used in lane i
    lane_end: list[float] = []
    assignments: list[tuple[ProtocolPhase, int]] = []

    for phase in phases:
        if phase.is_instant:
            assignments.append((phase, -1))   # instants handled separately
            continue

        placed = False
        for i, end in enumerate(lane_end):
            if phase.start >= end:            # fits in this lane
                lane_end[i] = phase.end
                assignments.append((phase, i))
                placed = True
                break
        if not placed:
            lane_end.append(phase.end)
            assignments.append((phase, len(lane_end) - 1))

    n_lanes = len(lane_end) if lane_end else 1
    return assignments, n_lanes


# ── Plot ───────────────────────────────────────────────────────────────────


class StimulusProtocolPlot(BasePlot):
    """Single-trial timeline diagram in the style of BCI paper figures.

    Overlapping phases are automatically stacked into separate horizontal
    lanes so that every phase remains legible.  Instantaneous events (beep,
    warning) are drawn as vertical arrows above the top lane.

    Args:
        row:            The single protocol row to draw.
        colors:         Map from category name → hex colour.  Must include a
                        ``'default'`` key used as the fallback.
        lane_height:    Height of one lane in data units (seconds on y).
        lane_gap:       Gap between lanes in data units.
        label_fontsize: Font size for the phase labels inside boxes.
        tick_fontsize:  Font size for the x-axis tick labels.
        show_title:     Whether to draw ``row.label`` as the axes title.
        figsize:        Figure size in standalone mode.
        dpi:            Figure DPI in standalone mode.
    """

    _DEFAULT_COLORS: dict[str, str] = {"default": "#dddddd"}

    def __init__(
        self,
        row: ProtocolRow,
        colors: Optional[dict[str, str]] = None,
        lane_height: float = 0.55,
        lane_gap: float = 0.08,
        label_fontsize: int = 9,
        tick_fontsize: int = 8,
        show_title: bool = True,
        figsize: tuple[float, float] = (10.0, 2.2),
        dpi: int = 120,
    ) -> None:
        super().__init__(figsize=figsize, dpi=dpi)
        self.row = row
        self.colors = {**self._DEFAULT_COLORS, **(colors or {})}
        self.lane_height = lane_height
        self.lane_gap = lane_gap
        self.label_fontsize = label_fontsize
        self.tick_fontsize = tick_fontsize
        self.show_title = show_title

    # ── helpers ────────────────────────────────────────────────────────────

    def _lane_y(self, lane: int) -> float:
        """Bottom y of the given lane (lane 0 = bottom)."""
        return lane * (self.lane_height + self.lane_gap)

    # ── drawing ────────────────────────────────────────────────────────────

    def _draw(self, ax: Axes) -> None:
        apply_style()

        phases = self.row.phases
        if not phases:
            return

        assignments, n_lanes = _assign_lanes(phases)

        lh = self.lane_height
        # total box stack height
        stack_top = self._lane_y(n_lanes - 1) + lh
        spine_y   = self._lane_y(0) + lh / 2   # baseline through lane-0 mid

        non_instant = [p for p in phases if not p.is_instant]
        t_min  = min(p.start for p in non_instant) if non_instant else 0.0
        t_max  = max(p.end   for p in non_instant) if non_instant else 1.0
        t_span = t_max - t_min or 1.0
        pad    = t_span * 0.04

        # ── horizontal spine ─────────────────────────────────────────────
        ax.plot(
            [t_min - pad * 0.5, t_max + pad * 0.5],
            [spine_y, spine_y],
            color="black", lw=0.9, zorder=1,
        )

        # ── right-hand arrow ─────────────────────────────────────────────
        ax.annotate(
            "",
            xy=(t_max + pad * 1.8, spine_y),
            xytext=(t_max + pad * 0.4, spine_y),
            arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9),
            zorder=5,
        )

        # ── phase boxes ──────────────────────────────────────────────────
        for phase, lane in assignments:
            col = self.colors.get(phase.category, self.colors["default"])

            if phase.is_instant:
                # vertical arrow pointing down into the top of the stack
                x = phase.start
                arrow_base = stack_top + lh * 0.15
                arrow_tip  = stack_top + lh * 0.05
                ax.annotate(
                    "",
                    xy=(x, arrow_tip),
                    xytext=(x, arrow_base + lh * 0.5),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8),
                    zorder=6,
                )
                ax.text(
                    x, arrow_base + lh * 0.62,
                    phase.name,
                    ha="center", va="bottom",
                    fontsize=self.label_fontsize,
                    color="black",
                    zorder=6,
                )
                continue

            by = self._lane_y(lane)
            w  = phase.end - phase.start
            ls = (0, (4, 3)) if phase.dashed else "-"

            rect = mpatches.Rectangle(
                (phase.start, by), w, lh,
                linewidth=1.1,
                edgecolor="black",
                facecolor=col,
                linestyle=ls,
                zorder=2 + lane,
            )
            ax.add_patch(rect)

            """
            # Dit not work
            fig = ax.get_figure()
            renderer = fig.canvas.get_renderer()
            test_text = ax.text(0, 0, phase.name, fontsize=self.label_fontsize, visible=False)
            bbox = test_text.get_window_extent(renderer=renderer)
            test_text.remove()

            px_per_unit = ax.get_window_extent(renderer).width / (ax.get_xlim()[1] - ax.get_xlim()[0])
            text_width_units = bbox.width / px_per_unit
            label_fits = text_width_units < w * 0.85
            """

            label_fits = w > t_span * 0.08
            if label_fits:
                ax.text(
                    phase.start + w / 2,
                    by + lh / 2,
                    phase.name,
                    ha='center', va='center',
                    fontsize=self.label_fontsize,
                    color='black',
                    zorder=3 + lane,
                )
            else:
                ax.text(
                    phase.start + w / 2,
                    by + lh + 0.05,
                    phase.name,
                    ha='center', va='bottom',
                    fontsize=self.label_fontsize - 1,
                    color='black',
                    zorder=3 + lane,
                    rotation=45,
                )

        # ── x-axis ticks ─────────────────────────────────────────────────
        # Always include integer ticks; add non-integer phase boundaries only
        # when they don't collide with an existing tick (min_gap threshold).
        #int_ticks  = list(range(int(t_min), int(t_max) + 2))
        t_range = int(t_max) - int(t_min) + 2
        step = max(1, int(np.ceil(t_range / 12)))
        int_ticks = list(range(int(t_min), int(t_max) + 2, step))

        extra: list[float] = []
        for p in non_instant:
            for t in (p.start, p.end):
                if t != int(t):
                    extra.append(t)

        # minimum gap (in seconds) below which a fractional tick is suppressed
        min_gap = t_span * 0.06
        kept_extra: list[float] = []
        all_base = sorted(set(int_ticks))
        for t in extra:
            if all(abs(t - b) >= min_gap for b in all_base + kept_extra):
                kept_extra.append(t)

        ticks = sorted(set(int_ticks) | set(kept_extra))

        def _fmt(t: float) -> str:
            return str(int(t)) if t == int(t) else f"{t:g}"

        ax.set_xticks(ticks)
        ax.set_xticklabels([_fmt(t) for t in ticks], fontsize=self.tick_fontsize)
        ax.xaxis.set_tick_params(length=4, width=0.7)

        # rotate only the labels that still sit close to a neighbour
        labels = ax.get_xticklabels()
        for i, (t, lbl) in enumerate(zip(ticks, labels)):
            neighbours = [ticks[i - 1]] if i > 0 else []
            if i < len(ticks) - 1:
                neighbours.append(ticks[i + 1])
            if any(abs(t - nb) < min_gap * 1.2 for nb in neighbours):
                lbl.set_rotation(45)
                lbl.set_ha("right")

        # ── axis limits and cosmetics ─────────────────────────────────────
        x_right = t_max + pad * 2.5
        y_bottom = self._lane_y(0) - lh * 0.6
        y_top    = stack_top + lh * 1.5   # room for instant-event arrows

        ax.set_xlim(t_min - pad, x_right)
        ax.set_ylim(y_bottom, y_top)
        ax.set_yticks([])

        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_position(("data", y_bottom + lh * 0.1))
        ax.spines["bottom"].set_linewidth(0.7)

        ax.set_xlabel("time in s", fontsize=self.tick_fontsize, labelpad=3)

        if self.show_title:
            ax.set_title(
                self.row.label,
                fontsize=self.label_fontsize + 1,
                fontweight="medium",
                pad=6,
            )