"""Figures of ipsilateral versus contralateral response groups, one value per fish.

Every figure takes result tables from ``lateralization_analysis`` and
``fish_level_statistics`` (schemas T1-T8 of the lateralization spec) plus
display settings chosen by the caller: ``fish_order``, ``fish_colors``
(fish -> colour), ``figsize`` in inches and ``font_size`` in points. Fish are
the unit of inference, so each fish is drawn as small dots (joined by a thin
line across contra/ipsi) and the equal-fish mean in black. Laterality is always
drawn on x in the order ``('contra', 'ipsi')``.

Functions draw and return ``{"figure": Figure, "axes": ndarray of Axes}`` (plus
listed extras); they never save, show or print. A fish in ``fish_order`` that is
absent from a table raises ``ValueError`` (fish are never skipped silently);
NaN values leave a gap.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.plotting_common import _horizontal_reference_line, _vertical_reference_line

LATERALITY_ORDER = ("contra", "ipsi")
MEAN_COLOR = "black"
NULL_COLOR = "0.55"
REFERENCE_STYLE = {"color": "0.6", "linestyle": ":", "linewidth": 0.8, "zorder": 0}
FISH_LINE_WIDTH = 0.8
FISH_MARKER_SIZE = 3.5


# ---------------------------------------------------------------- validation
def _require_columns(table, columns, name):
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{name} is missing columns {missing}.")


def _require_members(table, column, expected, name):
    present = set(table[column].astype(str))
    missing = [value for value in expected if str(value) not in present]
    if missing:
        raise ValueError(f"{name} has no rows for {column} {missing}.")


def _require_fish_colors(fish_order, fish_colors):
    if len(fish_order) == 0:
        raise ValueError("fish_order is empty.")
    missing = [fish for fish in fish_order if fish not in fish_colors]
    if missing:
        raise ValueError(f"fish_colors has no colour for fish {missing}.")


def _laterality_values(table, fish, stim_set, column):
    """Values of one fish and set at (contra, ipsi); NaN where the row is absent."""
    rows = table[(table["fish_id"].astype(str) == str(fish)) & (table["stim_set"].astype(str) == str(stim_set))]
    values = []
    for laterality in LATERALITY_ORDER:
        match = rows.loc[rows["laterality"].astype(str) == laterality, column]
        if len(match) > 1:
            raise ValueError(f"Duplicate rows for fish {fish}, set {stim_set}, {laterality}.")
        values.append(float(match.iloc[0]) if len(match) else np.nan)
    return np.array(values, dtype=float)


def _equal_fish_mean(values, axis=0):
    """Mean over fish ignoring NaN; NaN (without a warning) where no fish is finite."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(np.asarray(values, dtype=float), axis=axis)


# ---------------------------------------------------------------- shared drawing
def _fish_offsets(n_fish, width=0.16):
    """Small x (or y) offsets so fish markers at one position do not overlap."""
    if n_fish == 1:
        return np.zeros(1)
    return np.linspace(-width / 2, width / 2, n_fish)


def _draw_fish_pair(axis, x, values, color, linestyle="-", filled=True):
    """One fish: two dots joined by a thin line."""
    return axis.plot(x, values, color=color, linestyle=linestyle, linewidth=FISH_LINE_WIDTH, marker="o",
                     markersize=FISH_MARKER_SIZE, markerfacecolor=color if filled else "white",
                     markeredgecolor=color, markeredgewidth=0.8, zorder=2)[0]


def _draw_mean_pair(axis, values):
    """Equal-fish mean at contra and ipsi: thick black horizontal ticks joined by a line."""
    return axis.plot([0, 1], values, color=MEAN_COLOR, linewidth=1.6, marker="_", markersize=16,
                     markeredgewidth=2.2, zorder=1.5)[0]


def _format_laterality_axis(axis, font_size):
    axis.set_xticks([0, 1])
    axis.set_xticklabels(list(LATERALITY_ORDER), fontsize=font_size)
    axis.set_xlim(-0.45, 1.45)
    axis.tick_params(labelsize=font_size)
    axis.spines[["top", "right"]].set_visible(False)


def _fish_handles(fish_order, fish_colors, joined=True):
    """Legend entries of the fish: dots joined by a line, or dots alone (forest plots)."""
    return [Line2D([], [], color=fish_colors[fish], marker="o", markersize=FISH_MARKER_SIZE,
                   linewidth=FISH_LINE_WIDTH, linestyle="-" if joined else "none", label=str(fish))
            for fish in fish_order]


def _mean_pair_handle():
    return Line2D([], [], color=MEAN_COLOR, marker="_", markersize=12, markeredgewidth=2, linewidth=1.6,
                  label="equal-fish mean")


def _legend_columns(labels, font_size, width_pt):
    """Largest column count whose estimated row width fits ``width_pt`` (row-major filling)."""
    entry_pt = [(len(label) * 0.6 + 1.8 + 0.4 + 1.0) * font_size for label in labels]
    for n_columns in range(len(labels), 1, -1):
        widths = [max(entry_pt[index::n_columns]) for index in range(n_columns)]
        if sum(widths) <= width_pt:
            return n_columns
    return 1


def _wrapped_legend(figure, handles, location, font_size):
    """Figure legend outside the panels, read left to right and wrapped to the figure width.

    Matplotlib fills legend columns top to bottom, so entries are padded with blank
    handles and transposed to keep the reading order across rows.
    """
    labels = [handle.get_label() for handle in handles]
    n_columns = _legend_columns(labels, font_size, figure.get_figwidth() * 72 * 0.95)
    n_rows = -(-len(handles) // n_columns)
    padded = handles + [Line2D([], [], linestyle="none", label=" ")] * (n_rows * n_columns - len(handles))
    ordered = [padded[row * n_columns + column] for column in range(n_columns) for row in range(n_rows)]
    return figure.legend(handles=ordered, loc=location, ncol=n_columns, frameon=False, fontsize=font_size,
                         handlelength=1.8, columnspacing=1.0, handletextpad=0.4)


def _add_figure_legends(figure, fish_handles, style_handles, font_size):
    """Fish key below the panels, the key of marks (mean, null, references) above them."""
    legend_size = font_size * 0.9
    _wrapped_legend(figure, fish_handles, "outside lower center", legend_size)
    if style_handles:
        _wrapped_legend(figure, style_handles, "outside upper center", legend_size)


# ---------------------------------------------------------------- figures
def plot_laterality_pairs(table, value_columns, set_order, fish_order, fish_colors, figsize, font_size=7,
                          column_titles=None, ylabel=None, ylim=None):
    """Contra versus ipsi value of each fish, one panel per set and value column.

    Used for the group composition (``frac_{shared,selective,partial}_of_responsive``,
    ``frac_responsive_of_kept``) and for P2 by laterality (``cv_contrast``, ``cv_excess``).

    Args:
        table (DataFrame): One row per fish x set x laterality with ``fish_id``,
            ``stim_set``, ``laterality`` ('ipsi'/'contra') and every value column
            (T1 fractions or T4 means); NaN leaves a gap.
        value_columns (sequence of str): Panel columns.
        set_order (sequence of str): Panel rows (``stim_set`` values).
        fish_order (sequence): Fish drawn, in legend order.
        fish_colors (dict): Fish -> colour.
        figsize (tuple): Figure size in inches.
        font_size (float): Font size in points.
        column_titles (dict or None): Value column -> panel title (default: the column name).
        ylabel (str or None): y label of the first panel of each row (prefixed by the set).
        ylim (tuple or None): Common y limits; None lets Matplotlib choose.

    Returns:
        dict: ``figure``, ``axes`` (ndarray, sets x value columns) and ``means``
        (DataFrame: stim_set, value_column, laterality, equal-fish mean).

    Raises:
        ValueError: Missing columns, fish, sets or fish colours.
    """
    value_columns = list(value_columns)
    _require_columns(table, ["fish_id", "stim_set", "laterality", *value_columns], "table")
    _require_fish_colors(fish_order, fish_colors)
    _require_members(table, "fish_id", fish_order, "table")
    _require_members(table, "stim_set", set_order, "table")
    column_titles = column_titles or {}
    mean_rows = []
    with plt.rc_context({"font.size": font_size}):
        figure, axes = plt.subplots(len(set_order), len(value_columns), figsize=figsize, squeeze=False,
                                    sharey=ylim is not None, layout="constrained")
        for row, stim_set in enumerate(set_order):
            for column, value_column in enumerate(value_columns):
                axis = axes[row, column]
                values = np.vstack([_laterality_values(table, fish, stim_set, value_column) for fish in fish_order])
                for fish, fish_values in zip(fish_order, values):
                    _draw_fish_pair(axis, [0, 1], fish_values, fish_colors[fish])
                means = _equal_fish_mean(values)
                _draw_mean_pair(axis, means)
                mean_rows += [{"stim_set": stim_set, "value_column": value_column, "laterality": laterality,
                               "mean": mean} for laterality, mean in zip(LATERALITY_ORDER, means)]
                _format_laterality_axis(axis, font_size)
                if ylim is not None:
                    axis.set_ylim(ylim)
                if row == 0:
                    axis.set_title(column_titles.get(value_column, value_column), fontsize=font_size)
            axes[row, 0].set_ylabel(f"set {stim_set}" + (f"\n{ylabel}" if ylabel else ""), fontsize=font_size)
        _add_figure_legends(figure, _fish_handles(fish_order, fish_colors), [_mean_pair_handle()], font_size)
    return {"figure": figure, "axes": axes, "means": pd.DataFrame(mean_rows)}


def plot_observed_vs_null(excess_table, set_order, fish_order, fish_colors, figsize, font_size=7):
    """P1 headline: observed versus no-tuning null selective fraction, and the excess.

    One panel per set shows each fish's observed selective fraction of responsive
    neurons (filled dots, solid line) and its shuffle-null expectation (open dots,
    dashed line) at contra and ipsi. The last panel shows each fish's
    ``excess_fraction`` (observed - null) averaged over sets, the equal-fish mean
    in black and a reference line at 0.

    Args:
        excess_table (DataFrame): T2 rows with ``fish_id, stim_set, laterality,
            observed_fraction, null_fraction, excess_fraction`` (fractions 0-1).
        set_order (sequence of str): Sets drawn, one panel each, and averaged in the last panel.
        fish_order, fish_colors, figsize, font_size: As ``plot_laterality_pairs``.

    Returns:
        dict: ``figure``, ``axes`` (ndarray, n_sets + 1) and ``set_mean_excess``
        (DataFrame: fish_id, laterality, excess_fraction averaged over the sets, NaN
        sets skipped).

    Raises:
        ValueError: Missing columns, fish, sets or fish colours.
    """
    columns = ["fish_id", "stim_set", "laterality", "observed_fraction", "null_fraction", "excess_fraction"]
    _require_columns(excess_table, columns, "excess_table")
    _require_fish_colors(fish_order, fish_colors)
    _require_members(excess_table, "fish_id", fish_order, "excess_table")
    _require_members(excess_table, "stim_set", set_order, "excess_table")
    with plt.rc_context({"font.size": font_size}):
        figure, axes = plt.subplots(1, len(set_order) + 1, figsize=figsize, squeeze=False, layout="constrained")
        axes = axes[0]
        for axis, stim_set in zip(axes, set_order):
            for fish in fish_order:
                color = fish_colors[fish]
                _draw_fish_pair(axis, [0, 1], _laterality_values(excess_table, fish, stim_set, "observed_fraction"),
                                color)
                _draw_fish_pair(axis, [0, 1], _laterality_values(excess_table, fish, stim_set, "null_fraction"),
                                color, linestyle="--", filled=False)
            _format_laterality_axis(axis, font_size)
            axis.set_title(f"set {stim_set}", fontsize=font_size)
        axes[0].set_ylabel("selective fraction of responsive", fontsize=font_size)
        top = max(axis.get_ylim()[1] for axis in axes[:-1])
        for axis in axes[:-1]:
            axis.set_ylim(0, top)
        excess = np.stack([np.vstack([_laterality_values(excess_table, fish, stim_set, "excess_fraction")
                                      for stim_set in set_order]) for fish in fish_order])  # fish x set x lat
        set_mean = _equal_fish_mean(excess, axis=1)  # fish x laterality
        summary_axis = axes[-1]
        for fish, values in zip(fish_order, set_mean):
            _draw_fish_pair(summary_axis, [0, 1], values, fish_colors[fish])
        _draw_mean_pair(summary_axis, _equal_fish_mean(set_mean))
        _format_laterality_axis(summary_axis, font_size)
        _horizontal_reference_line(summary_axis, 0.0, **REFERENCE_STYLE)
        summary_axis.set_title("mean over sets", fontsize=font_size)
        summary_axis.set_ylabel("excess selective fraction\n(observed - null)", fontsize=font_size)
        style = [Line2D([], [], color="0.3", marker="o", markersize=FISH_MARKER_SIZE, linewidth=FISH_LINE_WIDTH,
                        label="observed"),
                 Line2D([], [], color="0.3", marker="o", markersize=FISH_MARKER_SIZE, markerfacecolor="white",
                        linewidth=FISH_LINE_WIDTH, linestyle="--", label="no-tuning shuffle null"),
                 _mean_pair_handle()]
        _add_figure_legends(figure, _fish_handles(fish_order, fish_colors), style, font_size)
    set_mean_table = pd.DataFrame([{"fish_id": fish, "laterality": laterality, "excess_fraction": value}
                                   for fish, values in zip(fish_order, set_mean)
                                   for laterality, value in zip(LATERALITY_ORDER, values)])
    return {"figure": figure, "axes": axes, "set_mean_excess": set_mean_table}


def plot_preferred_position_breakdown(position_table, set_order, fish_order, position_labels, position_colors,
                                      figsize, font_size=7):
    """Selective neurons by preferred position: stacked contra and ipsi bars per fish.

    Args:
        position_table (DataFrame): T3 rows with ``fish_id, stim_set, laterality,
            b_position, frac_of_responsive`` (fraction of the fish's responsive
            neurons in that set and laterality that are selective for the position).
        set_order (sequence of str): One panel per set.
        fish_order (sequence): Bar groups, left to right.
        position_labels (sequence of str): Legend text per b_position (index = position,
            0 = most frontal); its length is the number of positions drawn.
        position_colors (sequence): Colour per b_position.
        figsize (tuple): Figure size in inches.
        font_size (float): Font size in points.

    Returns:
        dict: ``figure`` and ``axes`` (ndarray, n_sets). Bars of NaN fractions have
        no height (a gap).

    Raises:
        ValueError: Missing columns, fish or sets, or fewer colours than positions.
    """
    columns = ["fish_id", "stim_set", "laterality", "b_position", "frac_of_responsive"]
    _require_columns(position_table, columns, "position_table")
    _require_members(position_table, "fish_id", fish_order, "position_table")
    _require_members(position_table, "stim_set", set_order, "position_table")
    position_labels = list(position_labels)
    if len(position_colors) < len(position_labels):
        raise ValueError("position_colors needs one colour per position label.")
    fish_order = list(fish_order)
    group_width = len(LATERALITY_ORDER) + 0.8
    with plt.rc_context({"font.size": font_size}):
        figure, axes = plt.subplots(1, len(set_order), figsize=figsize, squeeze=False, sharey=True,
                                    layout="constrained")
        axes = axes[0]
        for axis, stim_set in zip(axes, set_order):
            rows = position_table[position_table["stim_set"].astype(str) == str(stim_set)]
            tick_positions, tick_labels = [], []
            for fish_index, fish in enumerate(fish_order):
                fish_rows = rows[rows["fish_id"].astype(str) == str(fish)]
                for lat_index, laterality in enumerate(LATERALITY_ORDER):
                    x = fish_index * group_width + lat_index
                    tick_positions.append(x)
                    tick_labels.append(laterality)
                    cell = fish_rows[fish_rows["laterality"].astype(str) == laterality]
                    bottom = 0.0
                    for position in range(len(position_labels)):
                        match = cell.loc[cell["b_position"] == position, "frac_of_responsive"]
                        height = float(match.iloc[0]) if len(match) else np.nan
                        axis.bar(x, height, bottom=bottom, width=0.85, color=position_colors[position],
                                 edgecolor="white", linewidth=0.5)
                        bottom += 0.0 if np.isnan(height) else height
            axis.set_xticks(tick_positions)
            axis.set_xticklabels(tick_labels, rotation=90, fontsize=font_size * 0.85)
            fish_axis = axis.secondary_xaxis("bottom")
            fish_axis.set_xticks([index * group_width + 0.5 for index in range(len(fish_order))])
            fish_axis.set_xticklabels([str(fish) for fish in fish_order], fontsize=font_size)
            fish_axis.tick_params(length=0, pad=font_size * 4.2)
            fish_axis.spines["bottom"].set_visible(False)
            axis.set_title(f"set {stim_set}", fontsize=font_size)
            axis.tick_params(labelsize=font_size)
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("selective fraction of responsive", fontsize=font_size)
        handles = [Patch(color=position_colors[index], label=label) for index, label in enumerate(position_labels)]
        figure.legend(handles=handles, loc="outside right upper", frameon=False, fontsize=font_size * 0.9,
                      title="preferred position", title_fontsize=font_size * 0.9)
    return {"figure": figure, "axes": axes}


def plot_fish_effects(per_fish, summary, outcome_order, fish_order, fish_colors, figsize, font_size=7, reference=0.0,
                      outcome_labels=None, xlabel="ipsi - contra", log_scale=False):
    """Per-fish forest plot: one row per outcome, a dot per fish, equal-fish mean with CI.

    Generic for every per-fish contrast: P1 and P2, robustness variants
    (methods, B1 exclusion, midline bands), stratified excess and A5 Spearman rho.
    The ``k/n`` text right of each row is the number of fish in the expected
    direction over the number of fish with a finite value.

    Args:
        per_fish (DataFrame): ``outcome, fish_id, value`` with one row for every
            outcome in ``outcome_order`` and fish in ``fish_order`` (NaN value = gap);
            optional ``null_low, null_high`` (per-fish null interval, grey line).
        summary (DataFrame): ``outcome, mean, ci_low, ci_high, n_expected_direction,
            n_fish`` (T7 summary), one row per outcome.
        outcome_order (sequence of str): Rows, top to bottom.
        fish_order, fish_colors, figsize, font_size: As ``plot_laterality_pairs``.
        reference (float or None): x of the vertical reference line (None: no line).
        outcome_labels (dict or None): Outcome -> y tick label.
        xlabel (str): x-axis label (value units).
        log_scale (bool): Logarithmic x axis (values and reference must be > 0).

    Returns:
        dict: ``figure`` and ``axes`` (ndarray with the single axis).

    Raises:
        ValueError: Missing columns, outcomes, fish or (outcome, fish) rows; duplicate
        rows; non-positive values or reference on a log axis.
    """
    _require_columns(per_fish, ["outcome", "fish_id", "value"], "per_fish")
    _require_columns(summary, ["outcome", "mean", "ci_low", "ci_high", "n_expected_direction", "n_fish"], "summary")
    _require_fish_colors(fish_order, fish_colors)
    _require_members(summary, "outcome", outcome_order, "summary")
    keys = per_fish["outcome"].astype(str) + "\x00" + per_fish["fish_id"].astype(str)
    lookup = per_fish.assign(_key=keys.to_numpy())
    if lookup["_key"].duplicated().any():
        raise ValueError("per_fish has duplicate (outcome, fish_id) rows.")
    lookup = lookup.set_index("_key")
    missing = [(outcome, fish) for outcome in outcome_order for fish in fish_order
               if f"{outcome}\x00{fish}" not in lookup.index]
    if missing:
        raise ValueError(f"per_fish has no rows for (outcome, fish_id) {missing}.")
    has_null = {"null_low", "null_high"}.issubset(per_fish.columns)
    summary_rows = summary.assign(outcome=summary["outcome"].astype(str)).drop_duplicates("outcome").set_index(
        "outcome")
    if log_scale:
        values = pd.to_numeric(per_fish["value"], errors="coerce")
        if (values <= 0).any() or (reference is not None and reference <= 0):
            raise ValueError("log_scale needs positive values and a positive reference.")
    outcome_labels = outcome_labels or {}
    n_rows = len(outcome_order)
    offsets = -_fish_offsets(len(fish_order), width=0.36)  # first fish on top
    with plt.rc_context({"font.size": font_size}):
        figure, axis = plt.subplots(1, 1, figsize=figsize, layout="constrained")
        if log_scale:
            axis.set_xscale("log")
        rows_y = n_rows - 1 - np.arange(n_rows)
        for fish, offset in zip(fish_order, offsets):
            fish_values = np.array([float(lookup.loc[f"{outcome}\x00{fish}", "value"]) for outcome in outcome_order])
            if has_null:
                for y, outcome in zip(rows_y, outcome_order):
                    low, high = lookup.loc[f"{outcome}\x00{fish}", ["null_low", "null_high"]].astype(float)
                    axis.plot([low, high], [y + offset, y + offset], color=NULL_COLOR, linewidth=0.8, alpha=0.7,
                              solid_capstyle="butt", zorder=1)
            axis.scatter(fish_values, rows_y + offset, s=FISH_MARKER_SIZE ** 2 * 1.4, color=fish_colors[fish],
                         edgecolors="white", linewidths=0.4, zorder=3)
        for y, outcome in zip(rows_y, outcome_order):
            row = summary_rows.loc[str(outcome)]
            axis.plot([row["ci_low"], row["ci_high"]], [y - 0.32, y - 0.32], color=MEAN_COLOR, linewidth=1.4,
                      zorder=2)
            axis.plot([row["mean"]], [y - 0.32], color=MEAN_COLOR, marker="D", markersize=4.5, linestyle="none",
                      zorder=4)
            axis.text(1.02, y, f"{int(row['n_expected_direction'])}/{int(row['n_fish'])}",
                      transform=axis.get_yaxis_transform(), va="center", ha="left", fontsize=font_size)
        axis.text(1.02, 1.0, "k/n", transform=axis.transAxes, va="bottom", ha="left", fontsize=font_size,
                  fontweight="bold")
        axis.set_ylim(-0.7, n_rows - 0.4)
        axis.set_yticks(rows_y)
        axis.set_yticklabels([outcome_labels.get(outcome, outcome) for outcome in outcome_order], fontsize=font_size)
        axis.tick_params(labelsize=font_size)
        axis.set_xlabel(xlabel, fontsize=font_size)
        axis.spines[["top", "right"]].set_visible(False)
        if reference is not None:
            low, high = axis.get_xlim()
            axis.set_xlim(min(low, reference), max(high, reference))
            _vertical_reference_line(axis, reference, **REFERENCE_STYLE)
        if log_scale:
            _set_plain_log_ticks(axis, *axis.get_xlim())
        style = [Line2D([], [], color=MEAN_COLOR, marker="D", markersize=4.5, linewidth=1.4,
                        label="equal-fish mean (CI)")]
        if has_null:
            style.append(Line2D([], [], color=NULL_COLOR, linewidth=0.8, alpha=0.7, label="per-fish null interval"))
        _add_figure_legends(figure, _fish_handles(fish_order, fish_colors, joined=False), style, font_size)
    return {"figure": figure, "axes": np.array([axis])}


def plot_split_half_consistency(comparison, set_order, fish_order, fish_colors, figsize, font_size=7,
                                unselected_chance=None):
    """Split-half preferred-position consistency against its selection-matched null.

    Per set panel, each fish's observed consistency of selective neurons (dots
    joined across contra/ipsi), next to it the fish's selection-matched null mean
    with its [q025, q975] interval (grey, open), and the equal-fish mean of the
    observed values in black. ``unselected_chance`` (e.g. 1 / n_positions) is drawn
    only when given and labelled ``'unselected chance'``: it is not the null for
    neurons selected as selective.

    Args:
        comparison (DataFrame): T5 rows with ``fish_id, stim_set, laterality,
            consistency, null_mean_consistency, null_q025, null_q975`` (fractions 0-1).
        set_order (sequence of str): One panel per set.
        fish_order, fish_colors, figsize, font_size: As ``plot_laterality_pairs``.
        unselected_chance (float or None): Optional dashed reference level.

    Returns:
        dict: ``figure`` and ``axes`` (ndarray, n_sets).

    Raises:
        ValueError: Missing columns, fish, sets or fish colours.
    """
    columns = ["fish_id", "stim_set", "laterality", "consistency", "null_mean_consistency", "null_q025",
               "null_q975"]
    _require_columns(comparison, columns, "comparison")
    _require_fish_colors(fish_order, fish_colors)
    _require_members(comparison, "fish_id", fish_order, "comparison")
    _require_members(comparison, "stim_set", set_order, "comparison")
    offsets = _fish_offsets(len(fish_order), width=0.36)
    null_shift = 0.05
    x = np.arange(len(LATERALITY_ORDER), dtype=float)
    with plt.rc_context({"font.size": font_size}):
        figure, axes = plt.subplots(1, len(set_order), figsize=figsize, squeeze=False, sharey=True,
                                    layout="constrained")
        axes = axes[0]
        for axis, stim_set in zip(axes, set_order):
            observed = []
            for fish, offset in zip(fish_order, offsets):
                values = _laterality_values(comparison, fish, stim_set, "consistency")
                observed.append(values)
                null_mean = _laterality_values(comparison, fish, stim_set, "null_mean_consistency")
                low = _laterality_values(comparison, fish, stim_set, "null_q025")
                high = _laterality_values(comparison, fish, stim_set, "null_q975")
                axis.errorbar(x + offset + null_shift, null_mean, yerr=[null_mean - low, high - null_mean],
                              fmt="o", color=NULL_COLOR, markerfacecolor="white", markersize=2.8, elinewidth=0.8,
                              capsize=0, zorder=1)
                _draw_fish_pair(axis, x + offset, values, fish_colors[fish])
            _draw_mean_pair(axis, _equal_fish_mean(np.vstack(observed)))
            _format_laterality_axis(axis, font_size)
            axis.set_xlim(-0.5, 1.5)
            axis.set_ylim(0, 1.05)
            if unselected_chance is not None:
                _horizontal_reference_line(axis, unselected_chance, color="0.4", linestyle="--", linewidth=0.8,
                                           label="unselected chance", zorder=0)
            axis.set_title(f"set {stim_set}", fontsize=font_size)
        axes[0].set_ylabel("split-half preferred-position\nconsistency", fontsize=font_size)
        style = [_mean_pair_handle(),
                 Line2D([], [], color=NULL_COLOR, marker="o", markerfacecolor="white", markersize=2.8, linewidth=0.8,
                        label="selection-matched null (95%)")]
        if unselected_chance is not None:
            style.append(Line2D([], [], color="0.4", linestyle="--", linewidth=0.8, label="unselected chance"))
        _add_figure_legends(figure, _fish_handles(fish_order, fish_colors), style, font_size)
    return {"figure": figure, "axes": axes}


def _odds_ratio_limits(associations, hemisphere_order, margin=1.6):
    """Log-axis limits covering every finite positive OR, CI and LOFO value (and 1)."""
    values = [1.0]
    for hemisphere in hemisphere_order:
        result = associations[hemisphere]
        values += list(pd.to_numeric(result["per_fish"]["odds_ratio"], errors="coerce"))
        values += [result["pooled"].get(key, np.nan) for key in ("odds_ratio", "ci_low", "ci_high")]
        values += list(pd.to_numeric(result["leave_one_fish_out"]["odds_ratio"], errors="coerce"))
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    return values.min() / margin, values.max() * margin


def _set_plain_log_ticks(axis, low, high):
    """Log x ticks at 1-2-3-5 steps written as plain numbers (0.5, 1, 2), no minor labels."""
    decades = np.arange(np.floor(np.log10(low)), np.ceil(np.log10(high)) + 1)
    ticks = [step * 10.0 ** decade for decade in decades for step in (1, 2, 3, 5)]
    ticks = [tick for tick in ticks if low <= tick <= high]
    axis.set_xticks(ticks)
    axis.set_xticklabels([f"{tick:g}" for tick in ticks])
    axis.xaxis.set_minor_formatter(plt.NullFormatter())


def plot_odds_ratios(associations, hemisphere_order, fish_order, fish_colors, figsize, font_size=7):
    """A4: per-fish and pooled odds ratios of selective-for-ipsi with shared-for-contra.

    One row per hemisphere on a log x axis: per-fish ORs as dots (OR = 0 drawn as
    ``'<'`` at the left limit, OR = inf as ``'>'`` at the right limit, NaN not
    drawn), the Mantel-Haenszel pooled OR as a black diamond with its CI, and the
    leave-one-fish-out range of the pooled OR as a thin grey line below. A
    reference line marks OR = 1; the text right of each row counts fish with a
    finite OR above 1.

    Args:
        associations (dict): Hemisphere -> T8 result with ``per_fish`` (DataFrame:
            ``fish_id, odds_ratio``), ``pooled`` (dict: ``odds_ratio, ci_low, ci_high``)
            and ``leave_one_fish_out`` (DataFrame: ``odds_ratio``).
        hemisphere_order (sequence of str): Rows, top to bottom (y tick labels).
        fish_order, fish_colors, figsize, font_size: As ``plot_laterality_pairs``.

    Returns:
        dict: ``figure`` and ``axes`` (ndarray with the single axis).

    Raises:
        ValueError: Missing hemispheres, keys, columns, fish or fish colours.
    """
    _require_fish_colors(fish_order, fish_colors)
    for hemisphere in hemisphere_order:
        if hemisphere not in associations:
            raise ValueError(f"associations has no result for hemisphere {hemisphere!r}.")
        result = associations[hemisphere]
        for key in ("per_fish", "pooled", "leave_one_fish_out"):
            if key not in result:
                raise ValueError(f"associations[{hemisphere!r}] is missing {key!r}.")
        _require_columns(result["per_fish"], ["fish_id", "odds_ratio"], f"per_fish of {hemisphere}")
        _require_members(result["per_fish"], "fish_id", fish_order, f"per_fish of {hemisphere}")
        _require_columns(result["leave_one_fish_out"], ["odds_ratio"], f"leave_one_fish_out of {hemisphere}")
    low_limit, high_limit = _odds_ratio_limits(associations, hemisphere_order)
    offsets = -_fish_offsets(len(fish_order), width=0.3)  # first fish on top
    n_rows = len(hemisphere_order)
    rows_y = n_rows - 1 - np.arange(n_rows)
    with plt.rc_context({"font.size": font_size}):
        figure, axis = plt.subplots(1, 1, figsize=figsize, layout="constrained")
        axis.set_xscale("log")
        axis.set_xlim(low_limit, high_limit)
        _set_plain_log_ticks(axis, low_limit, high_limit)
        for y, hemisphere in zip(rows_y, hemisphere_order):
            result = associations[hemisphere]
            per_fish = result["per_fish"].assign(fish_id=result["per_fish"]["fish_id"].astype(str))
            per_fish = per_fish.drop_duplicates("fish_id").set_index("fish_id")
            n_above = n_finite = 0
            for fish, offset in zip(fish_order, offsets):
                value = float(per_fish.loc[str(fish), "odds_ratio"])
                if np.isnan(value):
                    continue
                if value == 0:
                    x, marker = low_limit, "<"
                elif np.isinf(value):
                    x, marker = high_limit, ">"
                else:
                    x, marker = value, "o"
                    n_finite += 1
                    n_above += value > 1
                axis.plot([x], [y + offset], marker=marker, color=fish_colors[fish], markersize=FISH_MARKER_SIZE + 1,
                          markeredgecolor="white", markeredgewidth=0.4, linestyle="none", clip_on=False, zorder=3)
            lofo = pd.to_numeric(result["leave_one_fish_out"]["odds_ratio"], errors="coerce").to_numpy(dtype=float)
            lofo = lofo[np.isfinite(lofo) & (lofo > 0)]
            if lofo.size:
                axis.plot([lofo.min(), lofo.max()], [y - 0.38, y - 0.38], color=NULL_COLOR, linewidth=0.8,
                          solid_capstyle="butt", zorder=1)
            pooled = result["pooled"]
            axis.plot([pooled.get("ci_low", np.nan), pooled.get("ci_high", np.nan)], [y - 0.28, y - 0.28],
                      color=MEAN_COLOR, linewidth=1.4, zorder=2)
            axis.plot([pooled.get("odds_ratio", np.nan)], [y - 0.28], marker="D", color=MEAN_COLOR, markersize=5,
                      linestyle="none", zorder=4)
            axis.text(1.05, y, f"{n_above}/{n_finite} > 1", transform=axis.get_yaxis_transform(), va="center",
                      ha="left", fontsize=font_size)
        axis.set_ylim(-0.7, n_rows - 0.4)
        axis.set_yticks(rows_y)
        axis.set_yticklabels(list(hemisphere_order), fontsize=font_size)
        axis.tick_params(labelsize=font_size)
        axis.set_xlabel("odds ratio (selective for ipsi set, shared for contra set)", fontsize=font_size)
        axis.set_ylabel("hemisphere", fontsize=font_size)
        axis.spines[["top", "right"]].set_visible(False)
        _vertical_reference_line(axis, 1.0, **REFERENCE_STYLE)
        style = [Line2D([], [], color=MEAN_COLOR, marker="D", markersize=5, linewidth=1.4,
                        label="Mantel-Haenszel OR (CI)"),
                 Line2D([], [], color=NULL_COLOR, linewidth=0.8, label="leave-one-fish-out range")]
        _add_figure_legends(figure, _fish_handles(fish_order, fish_colors, joined=False), style, font_size)
    return {"figure": figure, "axes": np.array([axis])}
